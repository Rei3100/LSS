"""Narrow, fail-closed publication entry point. No generic gh passthrough."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys


def sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


guard = sibling("public_guard")


COMMAND_TIMEOUT = 120
# The pre-push hook scans every commit the remote lacks (about 14 s each on this machine), so a new branch
# with ten commits outlasts the ordinary limit; a push still ends within this bound.
PUSH_TIMEOUT = 900


def gh_environment(tools):
    git = Path(tools["git"])
    windows = os.name == "nt"
    name = git.name.lower() if windows else git.name
    directory = str(git.parent)
    if name != ("git.exe" if windows else "git") or os.pathsep in directory:
        raise guard.ToolVerificationError("The recorded Git path cannot be used by gh. Reinstall the gates.")
    env = os.environ.copy()
    env["PATH"] = directory
    env["GH_PATH"] = tools["gh"]
    env.pop("GIT_EXEC_PATH", None)  # Use the installed Git's own helpers.
    if windows:
        env["NODEFAULTCURRENTDIRECTORYINEXEPATH"] = "1"
        env["PATHEXT"] = ".EXE"
    return env


def run(argv, *, cwd, input=None, env=None):
    push = argv[3:4] == ["push"] and Path(argv[0]).name.lower() in {"git", "git.exe"}
    return run_bounded(argv, cwd=cwd, input=input, env=env, timeout=PUSH_TIMEOUT if push else COMMAND_TIMEOUT)


def run_bounded(argv, *, cwd, input=None, env=None, timeout):
    """subprocess.run(check=True) whose timeout also ends the command's children.

    A hook started by git can keep the output pipes open after git itself is killed, and reading them would then
    wait without limit; the whole process tree is ended first.
    """
    # UTF-8 explicitly: the Windows default code page cannot carry every character of a body.
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(argv, cwd=cwd, env=env,
                               stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                               **options)
    try:
        stdout, stderr = process.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "nt":
                ended = subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True,
                                       timeout=30).returncode == 0
            else:
                os.killpg(process.pid, signal.SIGKILL)
                ended = True
        except (OSError, subprocess.TimeoutExpired):
            ended = False
        if not ended:
            process.kill()   # at least the command itself; children the tree kill could not reach may remain
        try:
            process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            pass   # the timeout is reported either way; the operation's outcome is checked afterwards
        raise
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, argv, stdout, stderr)
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def numeric_id(value):
    if not re.fullmatch(r"[0-9]+", value) or not value.strip("0"):
        raise argparse.ArgumentTypeError("Expected a positive numeric ID")
    return value


def positive_number(value):
    # The rejected value is never echoed: argparse would otherwise print it before any check runs.
    if not re.fullmatch(r"[0-9]{1,20}", value) or not int(value):
        raise argparse.ArgumentTypeError("Expected a positive number")
    return int(value)


def format_review_record(record, head):
    """Validate design 7.3 identity/completion fields and emit the collector format."""
    if not isinstance(record, dict):
        raise ValueError("Invalid review record")
    for key, size in (("base_sha", 40), ("review_head_sha", 40), ("diff_digest", 64)):
        if not isinstance(record.get(key), str) or not re.fullmatch(r"[0-9a-f]{" + str(size) + r"}", record[key]):
            raise ValueError("Invalid review identity")
    if (record["review_head_sha"] != head or record.get("engine") not in ("claude", "codex")
            or record.get("complete") is not True or not isinstance(record.get("summary"), str)
            or not record["summary"].strip()):
        raise ValueError("Incomplete or stale independent review")
    if (type(record.get("findings_p0p1")) is not int or record["findings_p0p1"] < 0
            or type(record.get("unresolved_p0p1")) is not int):
        raise ValueError("Invalid independent review finding counts")
    return "```dev-review-record\n" + json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n```"


def main(argv=None, *, runner=run):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--installed", action="store_true", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="operation", required=True)
    pr = sub.add_parser("pr-create", allow_abbrev=False)
    pr.add_argument("--title", required=True)
    pr.add_argument("--body-file", type=Path, required=True)
    pr.add_argument("--draft", action="store_true")
    p = sub.add_parser("issue-create", allow_abbrev=False)
    p.add_argument("--title", required=True)
    p.add_argument("--body-file", type=Path, required=True)
    p.add_argument("--label", action="append", default=[])
    for name in ("issue-comment", "issue-close", "issue-edit", "pr-comment",
                 "pr-ready", "pr-draft", "pr-close"):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument("--issue" if name.startswith("issue-") else "--pr",
                       type=numeric_id, required=True)
        if name in ("issue-comment", "pr-comment"):
            p.add_argument("--body-file", type=Path, required=True)
        if name == "issue-comment":
            p.add_argument("--allow-canary-test", action="store_true")
        if name in ("issue-close", "pr-close"):
            p.add_argument("--reason-file", type=Path, required=True)
        if name == "issue-edit":
            p.add_argument("--add-label", action="append", default=[])
            p.add_argument("--remove-label", action="append", default=[])
    p = sub.add_parser("comment-delete", allow_abbrev=False)
    p.add_argument("--comment-id", type=numeric_id, required=True)
    for name in ("thread-reply", "thread-resolve", "review-record"):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument("--reason-file", type=Path, required=True)
        if name == "review-record":
            p.add_argument("--pr", type=positive_number, required=True)
        else:
            p.add_argument("--thread", required=True)
    p = sub.add_parser("thread-list", allow_abbrev=False)
    p.add_argument("--pr", type=positive_number, required=True)
    sub.add_parser("push", allow_abbrev=False)
    p = sub.add_parser("ci-rerun", allow_abbrev=False)
    p.add_argument("--run-id", type=positive_number, required=True)
    args = parser.parse_args(argv)
    git_token = None
    try:
        guard.check_publication_environment()
        home = Path(__file__).absolute().parent
        tools = {}
        # The CMD entry points pass --installed. Only a checkout may use PATH directly.
        if args.installed or not (home.parent / ".git").exists():
            try:
                installation = json.loads((home / "gates-manifest.json").read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                raise guard.ToolVerificationError("Cannot read gates-manifest.json. Reinstall the gates.") from None
            tools = guard.verified_tools(installation)
            git_token = guard.GIT_EXECUTABLE.set(tools["git"])

        def command_argv(parts):
            return [tools.get(parts[0], parts[0]), *parts[1:]]

        def invoke(parts, *, cwd, input=None):
            options = {"env": gh_environment(tools)} if tools and parts[0] == "gh" else {}
            return runner(command_argv(parts), cwd=cwd, input=input, **options)

        # owner/name comes from the machine, not the public tree (no account names in it).
        REPOSITORY = guard.required_environment("GITHUB_REPOSITORY")
        if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+", REPOSITORY):
            raise ValueError("Invalid repository name")
        repo = Path(guard.required_environment("REPO_ROOT")).resolve(strict=True)
        def git(*parts):
            return invoke(["git", "-C", str(repo), *parts], cwd=repo).stdout.strip()
        origin = git("remote", "get-url", "origin")
        allowed = ("https://github.com/" + REPOSITORY + ".git", "git@github.com:" + REPOSITORY + ".git")
        push_urls = git("remote", "get-url", "--push", "--all", "origin").splitlines()
        if origin not in allowed or not push_urls or any(url not in allowed for url in push_urls):
            raise ValueError("Wrong repository")
        if args.operation not in ("issue-create", "issue-comment", "issue-close", "issue-edit",
                                  "pr-comment", "comment-delete"):
            branch = git("symbolic-ref", "--short", "HEAD")
            if (branch != guard.required_environment("AGENT_BRANCH") or
                    not re.fullmatch(r"(?:codex|claude)/[A-Za-z0-9][A-Za-z0-9._/-]*", branch)):
                raise ValueError("Not the assigned agent branch")
            head = git("rev-parse", "HEAD")
            if not re.fullmatch(r"[0-9a-f]{40,64}", head):
                raise ValueError("Invalid HEAD")
        reporter = guard.Reporter(guard.load_denylist(guard.denylist_path()))
        commands = []
        def outgoing(parts, text=None, *, allow_canary=False):
            reporter.text("<outgoing>", json.dumps(parts, ensure_ascii=False))
            if text is not None:
                if len(text.encode("utf-8")) > 1024 * 1024:
                    raise ValueError("Text too large")
                if allow_canary:
                    if not guard.PATTERNS["CANARY"].fullmatch(text):
                        raise ValueError("Expected exactly one canary token")
                    canary_reporter = guard.Reporter(reporter.literals)
                    canary_reporter.text("<outgoing>", text)
                    if (len(canary_reporter.findings) != 1 or
                            canary_reporter.findings[0]["rule"] != "CANARY"):
                        raise ValueError("Outgoing canary rejected")
                else:
                    reporter.text("<outgoing>", text)
            commands.append((parts, text))
        def body(path):
            guard.require_plain_path(path)
            # Keep one bounded snapshot, including if the file grows after inspection.
            with path.open("rb") as stream:
                data = stream.read(1024 * 1024 + 1)
            if len(data) > 1024 * 1024:
                raise ValueError("Text too large")
            value = data.decode("utf-8").replace("\r\n", "\n")
            if not value.strip():
                raise ValueError("Empty text")
            return value
        def labels(parts, option, values):
            for value in values:
                if not re.fullmatch(r"[a-z0-9:_-]{1,40}", value):
                    raise ValueError("Invalid label")
                if value.startswith("-"):
                    parts.append(option + "=" + value)
                else:
                    parts.extend([option, value])
        issue_target = None
        def require_issue(number):
            # gh issue commands also accept pull request numbers; closing or relabelling a pull
            # request must stay behind the assigned-branch check of the pr-* operations.
            info = json.loads(invoke(["gh", "issue", "view", number, "--repo", REPOSITORY,
                                      "--json", "url"], cwd=repo).stdout)
            if info != {"url": "https://github.com/" + REPOSITORY + "/issues/" + str(int(number))}:
                raise ValueError("Not an issue of the fixed repository")
        if hasattr(args, "title"):
            if len(args.title.encode("utf-8")) > 1024 * 1024:
                raise ValueError("Title too large")
            # Inspect the literal title too; JSON escaping must not hide private literals.
            reporter.text("<outgoing>", args.title)
        if args.operation in ("push", "pr-create"):
            # Scan every commit, including metadata, that the fixed repository's main does not already hold.
            # Commits reachable from the main that the destination reports now are published there; scanning
            # them again sends nothing less and grew with main's history. When the destination cannot be asked
            # or reports a main this checkout lacks, every ancestor is scanned. The tip is always scanned.
            published = guard.published_main(repo, "origin", origin)
            # Replacement refs could hide the commits that push sends.
            excluded = ["^" + published] if published else []
            ancestors = git("--no-replace-objects", "rev-list", head, *excluded).splitlines()
            for oid in dict.fromkeys([head, *ancestors]):
                if guard.scan(repo, oid)["result"] != "PASS":
                    raise ValueError("Outgoing commit rejected")
        if args.operation == "push":
            commands.append((["git", "-C", str(repo), "push", "origin", head + ":refs/heads/" + branch], None))
            reporter.text("<outgoing>", branch)
        elif args.operation == "pr-create":
            parts = ["gh", "pr", "create", "--repo", REPOSITORY, "--base", "main",
                     "--head", branch, "--title", args.title, "--body-file", "-"]
            if args.draft:
                parts.append("--draft")
            outgoing(parts, body(args.body_file))
        elif args.operation == "issue-create":
            parts = ["gh", "issue", "create", "--repo", REPOSITORY,
                     "--title", args.title, "--body-file", "-"]
            labels(parts, "--label", args.label)
            outgoing(parts, body(args.body_file))
        elif args.operation in ("issue-comment", "pr-comment"):
            kind = "issue" if args.operation == "issue-comment" else "pr"
            number = args.issue if kind == "issue" else args.pr
            # A numeric selector and explicit --repo cannot select a PR/issue by foreign URL.
            outgoing(["gh", kind, "comment", number, "--repo", REPOSITORY, "--body-file", "-"],
                     body(args.body_file), allow_canary=getattr(args, "allow_canary_test", False))
        elif args.operation == "issue-edit":
            if not args.add_label and not args.remove_label:
                raise ValueError("No label changes")
            issue_target = args.issue
            parts = ["gh", "issue", "edit", args.issue, "--repo", REPOSITORY]
            labels(parts, "--add-label", args.add_label)
            labels(parts, "--remove-label", args.remove_label)
            outgoing(parts)
        elif args.operation in ("pr-ready", "pr-draft", "pr-close", "issue-close"):
            kind = "issue" if args.operation == "issue-close" else "pr"
            number = args.issue if kind == "issue" else args.pr
            if kind == "pr":
                info = json.loads(invoke(["gh", "pr", "view", number, "--repo", REPOSITORY,
                                          "--json", "headRefName,isCrossRepository"], cwd=repo).stdout)
                if info != {"headRefName": branch, "isCrossRepository": False}:
                    raise ValueError("PR does not belong to assigned branch")
            else:
                issue_target = number
            if args.operation in ("pr-close", "issue-close"):
                outgoing(["gh", kind, "comment", number, "--repo", REPOSITORY,
                          "--body-file", "-"], body(args.reason_file))
                outgoing(["gh", kind, "close", number, "--repo", REPOSITORY])
            else:
                parts = ["gh", "pr", "ready", number, "--repo", REPOSITORY]
                if args.operation == "pr-draft":
                    parts.append("--undo")
                outgoing(parts)
        elif args.operation == "comment-delete":
            outgoing(["gh", "api", "--method", "DELETE",
                      "repos/" + REPOSITORY + "/issues/comments/" + args.comment_id])
        elif args.operation == "thread-list":
            # Read only: lists the assigned branch's review threads so they can be answered and resolved.
            # Comment text is data written by others; it is printed, never acted on. Nothing is printed unless
            # the listing is complete; each value that fails the publication checks is withheld.
            if args.pr <= 0:
                raise ValueError("Invalid pull request")
            info = json.loads(invoke(["gh", "pr", "view", str(args.pr), "--repo", "github.com/" + REPOSITORY,
                                      "--json", "headRefOid,headRefName,isCrossRepository"], cwd=repo).stdout)
            if info != {"headRefOid": head, "headRefName": branch, "isCrossRepository": False}:
                raise ValueError("PR does not belong to assigned branch")
            owner, name = REPOSITORY.split("/")
            query = ("query($owner:String!,$name:String!,$number:Int!,$cursor:String){repository(owner:$owner,"
                     "name:$name){pullRequest(number:$number){headRefOid headRefName isCrossRepository "
                     "reviewThreads(first:50,after:$cursor){nodes{id isResolved isOutdated path line "
                     "comments(first:50){nodes{author{login} body} pageInfo{hasNextPage}}}"
                     "pageInfo{hasNextPage endCursor}}}}}")
            rows, cursor, seen = [], None, set()
            for _ in range(100):
                parts = ["gh", "api", "graphql", "--hostname", "github.com", "-f", "query=" + query,
                         "-f", "owner=" + owner, "-f", "name=" + name, "-F", "number=" + str(args.pr)]
                if cursor:
                    parts += ["-f", "cursor=" + cursor]
                pull = json.loads(invoke(parts, cwd=repo).stdout)["data"]["repository"]["pullRequest"]
                if (pull["headRefOid"], pull["headRefName"], pull["isCrossRepository"]) != (head, branch, False):
                    raise ValueError("PR changed or does not belong to assigned branch")
                threads = pull["reviewThreads"]
                for node in threads["nodes"]:
                    comments = []
                    for comment in node["comments"]["nodes"]:
                        text = comment["body"]
                        comments.append({"author": (comment.get("author") or {}).get("login"),
                                         "body": text, "truncated": isinstance(text, str) and len(text) > 4000})
                    rows.append({"thread": node["id"], "isResolved": node["isResolved"],
                                 "isOutdated": node["isOutdated"], "path": node["path"], "line": node["line"],
                                 "comments": comments,
                                 "more_comments": node["comments"]["pageInfo"]["hasNextPage"]})
                if not threads["pageInfo"]["hasNextPage"]:
                    def shown(value):
                        # A printed value carries no backslash, so its JSON line decodes to exactly the text that
                        # was checked: no escape (of any kind or depth) can turn into something else when read.
                        return value.replace("\\", "\u2216") if isinstance(value, str) else None

                    def clean(value):
                        # Both the original value (as text and with escapes resolved) and the printed form pass.
                        if not isinstance(value, str):
                            return False
                        check = guard.Reporter(reporter.literals)
                        check.text("<incoming>", value)
                        check.content("<incoming>", value.encode("utf-8"))
                        check.text("<incoming>", shown(value))
                        return not check.findings
                    lines = []
                    for row in rows:
                        # Structure is not text: anything other than the expected types stops the listing.
                        if (not re.fullmatch(r"PRRT_[A-Za-z0-9_=-]{1,200}", str(row["thread"]))
                                or not isinstance(row["thread"], str) or not clean(row["thread"])
                                or any(type(row[k]) is not bool for k in ("isResolved", "isOutdated",
                                                                         "more_comments"))
                                or not (row["line"] is None or type(row["line"]) is int)
                                or (row["line"] is not None and not clean(str(row["line"])))):
                            raise ValueError("Unexpected review thread data")
                        # A value that fails the publication checks is withheld, not printed. The thread id,
                        # state and line still print, so the thread can be found, answered and resolved.
                        if clean(row["path"]):
                            row["path"] = shown(row["path"])
                        else:
                            row["path"], row["path_withheld"] = None, True
                        for comment in row["comments"]:
                            if clean(comment["author"]):
                                comment["author"] = shown(comment["author"])
                            else:
                                comment["author"], comment["author_withheld"] = None, True
                            text = comment["body"]
                            printed = shown(text)[:4000] if isinstance(text, str) else None
                            if clean(text) and clean(printed):
                                comment["body"] = printed
                            else:
                                # Nothing derived from withheld text (not even its length) is printed.
                                del comment["truncated"]
                                comment["body"], comment["body_withheld"] = None, True
                        # ASCII: any console code page can write it; its only backslashes are JSON's own escapes.
                        lines.append(json.dumps(row, ensure_ascii=True))
                    for line in lines:
                        print(line)
                    return 0
                cursor = threads["pageInfo"]["endCursor"]
                if not cursor or cursor in seen:
                    raise ValueError("Invalid review thread cursor")
                seen.add(cursor)
            raise ValueError("Too many review threads")
        elif args.operation == "ci-rerun":
            if args.run_id <= 0:
                raise ValueError("Invalid run")
            info = json.loads(invoke(["gh", "run", "view", str(args.run_id), "--repo", REPOSITORY,
                                      "--json", "headSha,headBranch,event"], cwd=repo).stdout)
            if info != {"headSha": head, "headBranch": branch, "event": "pull_request"}:
                raise ValueError("Run does not belong to current HEAD")
            outgoing(["gh", "run", "rerun", str(args.run_id), "--repo", REPOSITORY])
        else:
            text = body(args.reason_file)
            if args.operation == "review-record":
                record = json.loads(text)
                text = format_review_record(record, head)
                if args.pr <= 0:
                    raise ValueError("Stale review record")
                info = json.loads(invoke(["gh", "pr", "view", str(args.pr), "--repo", REPOSITORY,
                                          "--json", "headRefOid,headRefName,isCrossRepository"], cwd=repo).stdout)
                if info != {"headRefOid": head, "headRefName": branch, "isCrossRepository": False}:
                    raise ValueError("PR does not belong to assigned branch")
                outgoing(["gh", "pr", "comment", str(args.pr), "--repo", REPOSITORY,
                          "--body-file", "-"], text)
            else:
                if not re.fullmatch(r"PRRT_[A-Za-z0-9_=-]+", args.thread):
                    raise ValueError("Invalid thread")
                query = ('query($id:ID!){node(id:$id){... on PullRequestReviewThread{'
                         'pullRequest{headRefOid headRefName repository{nameWithOwner}}}}}')
                info = json.loads(invoke(["gh", "api", "graphql", "-f", "query=" + query,
                                          "-f", "id=" + args.thread], cwd=repo).stdout)
                pr_info = info["data"]["node"]["pullRequest"]
                if (pr_info["repository"]["nameWithOwner"] != REPOSITORY or
                        pr_info["headRefOid"] != head or pr_info["headRefName"] != branch):
                    raise ValueError("Thread belongs to another repository or HEAD")
                query = ('mutation($id:ID!,$body:String!){addPullRequestReviewThreadReply('
                         'input:{pullRequestReviewThreadId:$id,body:$body}){comment{id}}}')
                payload = json.dumps({"query": query, "variables": {"id": args.thread, "body": text}})
                outgoing(["gh", "api", "graphql", "--input", "-"], payload)
                if args.operation == "thread-resolve":
                    query = ('mutation($id:ID!){resolveReviewThread(input:{threadId:$id}){thread{id}}}')
                    outgoing(["gh", "api", "graphql", "-f", "query=" + query, "-f", "id=" + args.thread])
        if reporter.findings:
            raise ValueError("Outgoing text rejected")
        if issue_target is not None:
            # After inspection: a rejected request reaches GitHub with no call at all.
            require_issue(issue_target)
        for command, text in commands:
            if args.dry_run:
                print(json.dumps({"argv": command_argv(command), "stdin": text}))
            else:
                result = invoke(command, cwd=repo, input=text)
                if args.operation == "issue-create":
                    print(result.stdout, end="")
        return 0
    except (KeyError, TypeError, OSError, ValueError, guard.GuardError, subprocess.SubprocessError) as error:
        # A listing keeps stdout for thread lines only.
        reason = (str(error) if isinstance(error, (guard.ToolVerificationError, guard.MissingEnvironmentError,
                                                   guard.protected_env.ConflictError))
                  else "Repository, identity, guard or command check failed")
        print(json.dumps({"result": "BLOCK", "reason": reason}),
              file=sys.stderr if getattr(args, "operation", None) == "thread-list" else sys.stdout)
        return 1
    finally:
        if git_token is not None:
            guard.GIT_EXECUTABLE.reset(git_token)


if __name__ == "__main__":
    sys.exit(main())
