"""Offline entry-point tests: fake publication commands and gate installation."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "gates" / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


gh = module("gated_gh")
HEAD = "a" * 40


@pytest.fixture
def publication(tmp_path, monkeypatch):
    deny = tmp_path / "synthetic-denylist.txt"
    deny.write_text("synthetic-" + "private-phrase\n", encoding="utf-8")
    for name in ("REPO_ROOT", "AGENT_BRANCH", "GITHUB_REPOSITORY", "PUBLISH_DENYLIST"):
        monkeypatch.delenv("DEVENV_" + name, raising=False)
    monkeypatch.setenv("LSS_REPO_ROOT", str(tmp_path))
    monkeypatch.setenv("LSS_AGENT_BRANCH", "codex/test")
    monkeypatch.setenv("LSS_GITHUB_REPOSITORY", "example-owner/LSS")
    monkeypatch.setenv("LSS_PUBLISH_DENYLIST", str(deny))
    monkeypatch.setattr(gh.guard, "scan", lambda *a, **k: {"result": "PASS"})
    monkeypatch.setattr(gh.guard, "published_main", lambda *a: None)
    calls = []
    replies = {"branch": "codex/test", "run_head": HEAD, "pr_branch": "codex/test",
               "cross_repository": False, "origin": "https://github.com/example-owner/LSS.git\n",
               "push_urls": "https://github.com/example-owner/LSS.git\n",
               "issue_url": "https://github.com/example-owner/LSS/issues/7",
               "write_stdout": "https://github.com/example-owner/LSS/issues/7\n"}

    def runner(argv, *, cwd, input=None):
        calls.append((argv, input))
        if argv[0] == "git":
            parts = argv[3:]
            if parts == ["remote", "get-url", "origin"]:
                return SimpleNamespace(stdout=replies["origin"])
            if parts == ["remote", "get-url", "--push", "--all", "origin"]:
                return SimpleNamespace(stdout=replies["push_urls"])
            if parts == ["symbolic-ref", "--short", "HEAD"]:
                return SimpleNamespace(stdout=replies["branch"])
            if parts in (["rev-parse", "HEAD"], ["rev-list", HEAD], ["--no-replace-objects", "rev-list", HEAD]):
                return SimpleNamespace(stdout=HEAD)
        if argv[:3] == ["gh", "run", "view"]:
            return SimpleNamespace(stdout=json.dumps({"headSha": replies["run_head"],
                                                      "headBranch": "codex/test", "event": "pull_request"}))
        if argv[:3] == ["gh", "pr", "view"]:
            info = {"headRefOid": HEAD, "headRefName": replies["pr_branch"],
                    "isCrossRepository": replies["cross_repository"]}
            return SimpleNamespace(stdout=json.dumps({key: info[key] for key in argv[-1].split(",")}))
        if argv[:3] == ["gh", "issue", "view"]:
            return SimpleNamespace(stdout=json.dumps({"url": replies["issue_url"]}))
        if argv[:3] == ["gh", "api", "graphql"] and any(x.startswith("query=query") for x in argv):
            return SimpleNamespace(stdout=json.dumps({"data": {"node": {"pullRequest": {
                "headRefOid": HEAD, "headRefName": "codex/test",
                "repository": {"nameWithOwner": "example-owner/LSS"}}}}}))
        if (argv[:3] in (["gh", "issue", "create"], ["gh", "issue", "comment"],
                         ["gh", "issue", "edit"], ["gh", "issue", "close"],
                         ["gh", "pr", "create"], ["gh", "pr", "comment"],
                         ["gh", "pr", "ready"], ["gh", "pr", "close"])
                or argv[:4] == ["gh", "api", "--method", "DELETE"]):
            if argv[:3] == replies.get("fail_command"):
                raise subprocess.CalledProcessError(1, argv)
            return SimpleNamespace(stdout=replies["write_stdout"])
        raise AssertionError("Unexpected executable call: " + repr(argv))
    return runner, calls, replies


@pytest.fixture
def installed_publication(publication, tmp_path, monkeypatch):
    home = tmp_path / "installed gates"
    fake_bin = tmp_path / "caller path"
    home.mkdir()
    fake_bin.mkdir()
    monkeypatch.setattr(gh, "__file__", str(home / "gated_gh.py"))
    monkeypatch.setenv("PATH", str(fake_bin), prepend=os.pathsep)
    tools = {}
    for name in ("git", "gh"):
        filename = name + (".exe" if os.name == "nt" else "")
        fake = fake_bin / filename
        fake.write_bytes(b"caller executable")
        fake.chmod(0o755)
        tool_bin = home / name
        tool_bin.mkdir()
        path = tool_bin / filename
        path.write_bytes(f"recorded {name}".encode())
        path.chmod(0o755)
        tools[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = home / "gates-manifest.json"
    manifest.write_text(json.dumps({"tools": tools}), encoding="utf-8")
    return manifest, tools


def test_installed_publication_uses_recorded_tools(installed_publication, publication, tmp_path, monkeypatch):
    _, tools = installed_publication
    runner, _, _ = publication
    names = {entry["path"]: name for name, entry in tools.items()}
    started = []
    inspected = []
    git_path = Path(tools["git"]["path"])
    gh_path = Path(tools["gh"]["path"])
    other_git = gh_path.with_name(git_path.name)
    other_git.write_bytes(b"other Git next to gh")
    other_git.chmod(0o755)
    caller_path = os.environ["PATH"]
    assert shutil.which(git_path.name, path=caller_path) != str(git_path)
    monkeypatch.setenv("GH_PATH", str(other_git))
    monkeypatch.setenv("GIT_EXEC_PATH", str(other_git.parent))

    def popen(argv, *, cwd, env, **options):
        started.append(argv[0])
        if names[argv[0]] == "gh":
            assert env["PATH"] == str(git_path.parent)
            assert shutil.which(git_path.name, path=env["PATH"]) == str(git_path)
            assert env["GH_PATH"] == str(gh_path)
            assert "GIT_EXEC_PATH" not in env
            if os.name == "nt":
                assert env["PATHEXT"] == ".EXE"
                assert env["NODEFAULTCURRENTDIRECTORYINEXEPATH"] == "1"
        else:
            assert env is None

        def communicate(input=None, timeout=None):
            return runner([names[argv[0]], *argv[1:]], cwd=cwd, input=input).stdout, ""

        return SimpleNamespace(returncode=0, communicate=communicate)

    def run_guard_git(argv, **kwargs):
        inspected.append(argv[0])
        return SimpleNamespace(returncode=0, stdout=b"")

    def scan(repo, oid):
        gh.guard.git(repo, "cat-file", "-t", oid)
        return {"result": "PASS"}

    monkeypatch.setattr(gh.subprocess, "Popen", popen)
    monkeypatch.setattr(gh.guard.subprocess, "run", run_guard_git)
    monkeypatch.setattr(gh.guard, "scan", scan)
    body = tmp_path / "body.txt"
    body.write_text("Reviewed\n", encoding="utf-8")
    assert gh.main(["--installed", "pr-create", "--title", "Reviewed", "--body-file", str(body)]) == 0
    assert gh.main(["--installed", "pr-close", "--pr", "7", "--reason-file", str(body)]) == 0
    assert set(started) == set(names)
    assert started.count(str(gh_path)) == 4  # Creation, PR lookup, comment, and closure.
    assert inspected == [tools["git"]["path"]]
    assert gh.guard.GIT_EXECUTABLE.get() is None
    assert os.environ["PATH"] == caller_path


@pytest.mark.parametrize("damage, reason", [
    ("manifest", "Cannot read gates-manifest.json"),
    ("entry", "Missing or invalid gh entry"),
    ("hash", "Recorded gh executable SHA-256 mismatch"),
])
def test_installed_publication_refuses_unverified_tools(installed_publication, capsys, damage, reason):
    manifest, tools = installed_publication
    if damage == "manifest":
        manifest.unlink()
    elif damage == "entry":
        del tools["gh"]
        manifest.write_text(json.dumps({"tools": tools}), encoding="utf-8")
    else:
        Path(tools["gh"]["path"]).write_bytes(b"changed executable")

    def unexpected_command(*args, **kwargs):
        pytest.fail("Git and gh must not run before executable verification")

    for flags in ([], ["--installed"]):
        assert gh.main([*flags, "comment-delete", "--comment-id", "7"], runner=unexpected_command) == 1
        assert reason in json.loads(capsys.readouterr().out)["reason"]


@pytest.mark.skipif(os.name != "nt", reason="Windows gate installer")
@pytest.mark.parametrize("location, arch", [("cmd", "mingw64"), ("bin", "ucrt64")])
def test_installer_records_real_git_and_verifier_checks_its_hash(installed_publication, tmp_path, location, arch):
    _, tools = installed_publication
    root = tmp_path / "Git for Windows"
    wrapper = root / location / "git.exe"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_bytes(b"Git launcher")
    real = root / arch / "bin" / "git.exe"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"real Git")
    driver = tmp_path / "record-git.ps1"
    driver.write_text("""\
param($Installer, $Wrapper, $Real)
$ErrorActionPreference = 'Stop'
$ast = [Management.Automation.Language.Parser]::ParseFile($Installer, [ref]$null, [ref]$null)
$functions = $ast.FindAll({param($node)
    $node -is [Management.Automation.Language.FunctionDefinitionAst] -and
    $node.Name -in @('Resolve-GateGitPath', 'Get-GateToolRecord')
}, $false)
foreach ($function in $functions) { Invoke-Expression $function.Extent.Text }
function Assert-AdministratorPath($Path, $DirectParent) {
    if ($Path -ne $Real -or $DirectParent -ne (Split-Path -Parent $Real)) { throw 'Wrong ACL target' }
}
Get-GateToolRecord git $Wrapper | ConvertTo-Json
""", encoding="utf-8")
    result = subprocess.run([
        "powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(driver),
        str(ROOT / "gates" / "install_gates.ps1"), str(wrapper), str(real),
    ], capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0, result.stderr
    tools["git"] = json.loads(result.stdout)
    assert gh.guard.verified_tools({"tools": tools})["git"] == str(real)

    real.write_bytes(b"changed Git")
    with pytest.raises(gh.guard.ToolVerificationError, match="Recorded git executable SHA-256 mismatch"):
        gh.guard.verified_tools({"tools": tools})

    tools["git"] = {"path": str(wrapper), "sha256": hashlib.sha256(wrapper.read_bytes()).hexdigest()}
    with pytest.raises(gh.guard.ToolVerificationError, match="recorded Git path points to a launcher"):
        gh.guard.verified_tools({"tools": tools})


@pytest.mark.parametrize("argv", [["push", "--force"], ["push", "-f"], ["push", "--no-verify"],
                                  ["push", "origin", "main"], ["api"], ["issue-delete"]])
def test_unknown_and_unsafe_arguments_never_run(publication, argv):
    runner, calls, _ = publication
    with pytest.raises(SystemExit):
        gh.main(argv, runner=runner)
    assert calls == []


def test_main_branch_refused(publication, monkeypatch):
    runner, calls, replies = publication
    replies["branch"] = "main"
    monkeypatch.setenv("LSS_AGENT_BRANCH", "main")
    assert gh.main(["--dry-run", "push"], runner=runner) == 1
    assert not any("push" in argv for argv, _ in calls)


@pytest.mark.parametrize("body", ["synthetic-" + "private-phrase", "C:" + chr(92) + "Users" + chr(92) + "SyntheticUser"])
def test_body_guard_refuses_private_text(publication, tmp_path, body):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_text(body, encoding="utf-8")
    assert gh.main(["--dry-run", "pr-create", "--title", "Safe title", "--body-file", str(path)], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


def test_exact_pr_dry_run_and_snapshot(publication, tmp_path, capsys):
    runner, calls, _ = publication
    body = tmp_path / "body.txt"
    body.write_text("Reviewed purpose\n", encoding="utf-8")
    assert gh.main(["--dry-run", "pr-create", "--title", "Safe title", "--body-file", str(body)], runner=runner) == 0
    assert json.loads(capsys.readouterr().out) == {"argv": ["gh", "pr", "create", "--repo", "example-owner/LSS",
        "--base", "main", "--head", "codex/test", "--title", "Safe title", "--body-file", "-"], "stdin": "Reviewed purpose\n"}
    assert all(argv[0] == "git" for argv, _ in calls)


@pytest.mark.parametrize("settings", ["new", "old", "both", "empty-new"])
def test_exact_push_dry_run(publication, tmp_path, capsys, monkeypatch, settings):
    runner, _, _ = publication
    for name in ("REPO_ROOT", "AGENT_BRANCH", "GITHUB_REPOSITORY", "PUBLISH_DENYLIST"):
        old = "LSS_" + name
        if settings in ("new", "both", "empty-new"):
            monkeypatch.setenv("DEVENV_" + name, "" if settings == "empty-new" else os.environ[old])
        if settings == "new":
            monkeypatch.delenv(old)
        elif settings == "both" and name == "AGENT_BRANCH":
            monkeypatch.setenv(old, "codex/other")
    assert gh.main(["--dry-run", "push"], runner=runner) == 0
    assert json.loads(capsys.readouterr().out) == {"argv": ["git", "-C", str(tmp_path.resolve()), "push", "origin",
        HEAD + ":refs/heads/codex/test"], "stdin": None}


def test_missing_publication_setting_names_both_variables(publication, capsys, monkeypatch):
    runner, calls, _ = publication
    monkeypatch.delenv("LSS_GITHUB_REPOSITORY")
    assert gh.main(["--dry-run", "push"], runner=runner) == 1
    reason = json.loads(capsys.readouterr().out)["reason"]
    assert reason == "Set DEVENV_GITHUB_REPOSITORY (LSS_GITHUB_REPOSITORY)"
    assert not calls


@pytest.mark.parametrize("name", ["REPO_ROOT", "GITHUB_REPOSITORY", "PUBLISH_DENYLIST", "PRIVATE_ROOT"])
def test_publication_entry_points_stop_on_conflict(name, monkeypatch, tmp_path, capsys):
    values = ("test-namespace/disagree-new", "test-namespace/disagree-old")
    # Relative values resolve against the working directory, which must not be the protected checkout.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEVENV_" + name, values[0])
    monkeypatch.setenv("LSS_" + name, values[1])
    monkeypatch.setattr(gh.guard, "load_denylist", lambda *a: pytest.fail("read denylist"))
    denylist = tmp_path / "explicit-denylist.txt"
    assert gh.guard.scan(tmp_path, denylist=denylist)["result"] == "ERROR"
    with pytest.raises(SystemExit) as stop:
        gh.guard.main(["--repo", str(tmp_path), "--denylist", str(denylist), "--pre-push"])
    assert stop.value.code == 2
    assert gh.main(["--dry-run", "push"], runner=lambda *a, **k: pytest.fail("ran a command")) == 1
    out = tmp_path / "surface-results"
    assert module("surface_scan").main(
        ["--repo", "example-owner/explicit", "--denylist", str(denylist), "--out-dir", str(out)],
        runner=lambda *a: pytest.fail("ran a command")) == 2
    assert not out.exists()
    captured = capsys.readouterr()
    for channel in (captured.out, captured.err):
        assert "DEVENV_" + name in channel and "LSS_" + name in channel
        assert all(value not in channel for value in values)


@pytest.mark.parametrize("urls", ["", "https://example.invalid/other.git",
    "https://github.com/example-owner/LSS.git\nhttps://example.invalid/other.git"])
def test_every_push_url_must_be_fixed_repository(publication, urls):
    runner, calls, replies = publication
    replies["push_urls"] = urls
    assert gh.main(["--dry-run", "push"], runner=runner) == 1
    assert not any("push" in argv for argv, _ in calls)


@pytest.mark.parametrize("field,value", [("review_head_sha", "b" * 40), ("base_sha", "bad"),
    ("diff_digest", "bad"), ("engine", "human"), ("complete", False), ("summary", " "),
    ("findings_p0p1", -1), ("findings_p0p1", True), ("findings_p0p1", "0"),
    ("findings_p0p1", 0.0), ("findings_p0p1", None),
    ("unresolved_p0p1", False), ("unresolved_p0p1", "0"),
    ("unresolved_p0p1", 0.0), ("unresolved_p0p1", None)])
def test_review_record_rejects_malformed_or_stale(field, value):
    record = {"base_sha": "b" * 40, "review_head_sha": HEAD, "diff_digest": "d" * 64,
              "engine": "claude", "complete": True, "summary": "Independent review",
              "findings_p0p1": 0, "unresolved_p0p1": 0}
    record[field] = value
    with pytest.raises(ValueError):
        gh.format_review_record(record, HEAD)


@pytest.mark.parametrize("engine", ["claude", "codex"])
def test_review_record_posts_formatter_output(publication, tmp_path, capsys, engine):
    runner, _, _ = publication
    record = {"base_sha": "b" * 40, "review_head_sha": HEAD, "diff_digest": "d" * 64,
              "engine": engine, "complete": True, "summary": "Independent review",
              "findings_p0p1": 2, "unresolved_p0p1": 0}
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record))
    assert gh.main(["--dry-run", "review-record", "--pr", "1", "--reason-file", str(path)], runner=runner) == 0
    assert json.loads(capsys.readouterr().out)["stdin"] == gh.format_review_record(record, HEAD)


@pytest.mark.parametrize("field", ["findings_p0p1", "unresolved_p0p1"])
def test_review_record_requires_finding_counts(field):
    record = {"base_sha": "b" * 40, "review_head_sha": HEAD, "diff_digest": "d" * 64,
              "engine": "codex", "complete": True, "summary": "Independent review",
              "findings_p0p1": 0, "unresolved_p0p1": 0}
    del record[field]
    with pytest.raises(ValueError):
        gh.format_review_record(record, HEAD)


def test_review_record_transports_unresolved_findings():
    record = {"base_sha": "b" * 40, "review_head_sha": HEAD, "diff_digest": "d" * 64,
              "engine": "codex", "complete": True, "summary": "One finding remains",
              "findings_p0p1": 2, "unresolved_p0p1": 1}
    block = gh.format_review_record(record, HEAD)
    assert json.loads(block.splitlines()[1]) == record


@pytest.mark.parametrize("new, old", [(True, False), (False, True), (True, True)])
def test_default_denylist_uses_private_root_and_missing_stays_closed(tmp_path, monkeypatch, new, old):
    import runpy
    for prefix in ("DEVENV_", "LSS_"):
        monkeypatch.delenv(prefix + "PUBLISH_DENYLIST", raising=False)
        monkeypatch.delenv(prefix + "PRIVATE_ROOT", raising=False)
    if new:
        monkeypatch.setenv("DEVENV_PRIVATE_ROOT", str(tmp_path))
    if old:
        monkeypatch.setenv("LSS_PRIVATE_ROOT", str(tmp_path))
    loaded = runpy.run_path(str(ROOT / "gates/public_guard.py"))
    assert loaded["denylist_path"]() == tmp_path / "publish-denylist.txt"
    assert loaded["scan"](tmp_path)["result"] != "PASS"
    monkeypatch.delenv("DEVENV_PRIVATE_ROOT", raising=False)
    monkeypatch.delenv("LSS_PRIVATE_ROOT", raising=False)
    loaded = runpy.run_path(str(ROOT / "gates/public_guard.py"))
    assert loaded["scan"](tmp_path)["result"] != "PASS"


@pytest.mark.parametrize("settings", ["new", "old", "both"])
def test_surface_scan_uses_configured_repository_and_private_root(tmp_path, monkeypatch, settings):
    private = tmp_path / "private"
    private.mkdir()
    denylist = private / "publish-denylist.txt"
    denylist.write_text("synthetic scan term\n", encoding="utf-8")
    repo = "example-owner/scan"
    for prefix in ("DEVENV_", "LSS_"):
        for name in ("GITHUB_REPOSITORY", "PRIVATE_ROOT", "PUBLISH_DENYLIST"):
            monkeypatch.delenv(prefix + name, raising=False)
    if settings in ("new", "both"):
        monkeypatch.setenv("DEVENV_GITHUB_REPOSITORY", repo)
        monkeypatch.setenv("DEVENV_PRIVATE_ROOT", str(private))
    if settings in ("old", "both"):
        monkeypatch.setenv("LSS_GITHUB_REPOSITORY", repo.upper() if settings == "both" else repo)
        monkeypatch.setenv("LSS_PRIVATE_ROOT", str(private))

    def runner(argv):
        assert argv[-1] == "repos/" + repo
        return SimpleNamespace(stdout="HTTP/1.1 404 Not Found\n\n{}", returncode=1)

    assert module("surface_scan").main([], runner=runner) == 0
    result_path, = (private / "run" / "scan").glob("*.json")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["repo"] == repo and result["status"] == "not_published"


@pytest.mark.parametrize("ref", ["refs/heads/main", "refs/heads/codex/test", "refs/heads/claude/test-2/sub"])
def test_pre_push_accepts_agent_refs_with_full_scan(tmp_path, monkeypatch, ref):
    import io
    monkeypatch.setattr(gh.guard, "published_main", lambda *a: None)
    monkeypatch.setattr(gh.guard.sys, "stdin", io.StringIO(f"HEAD {HEAD} {ref} {'0' * 40}\n"))
    monkeypatch.setattr(gh.guard, "resolve_object", lambda *a: (HEAD, "commit"))
    monkeypatch.setattr(gh.guard, "git", lambda *a: (HEAD + "\n" + "b" * 40).encode())
    scanned = []
    def scan(repo, oid, **kwargs):
        scanned.append(oid)
        return {"result": "BLOCK" if oid == "b" * 40 else "PASS", "files_checked": 1,
                "findings": [], "object_oid": oid, "allowlist_sha256": "synthetic"}
    monkeypatch.setattr(gh.guard, "scan", scan)
    assert gh.guard.pre_push(tmp_path, None, None) == 1
    assert set(scanned) == {HEAD, "b" * 40}
    scanned.clear()
    monkeypatch.setattr(gh.guard.sys, "stdin", io.StringIO(f"HEAD {HEAD} {ref} {'0' * 40}\n"))
    monkeypatch.setattr(gh.guard, "git", lambda *a: HEAD.encode())
    assert gh.guard.pre_push(tmp_path, None, None) == 0
    assert scanned == [HEAD]


@pytest.mark.parametrize("ref,oid", [("refs/tags/v1", HEAD), ("refs/heads/other", HEAD),
    ("refs/heads/codex/", HEAD), ("refs/heads/codex/-bad", HEAD),
    ("refs/heads/claude/a!", HEAD), ("refs/heads/main", "0" * 40),
    ("refs/heads/codex/test", "0" * 40)])
def test_pre_push_refuses_other_refs_and_deletions(tmp_path, monkeypatch, ref, oid):
    import io
    monkeypatch.setattr(gh.guard.sys, "stdin", io.StringIO(f"HEAD {oid} {ref} {'0' * 40}\n"))
    monkeypatch.setattr(gh.guard, "scan", lambda *a, **k: pytest.fail("Forbidden update reached scan"))
    assert gh.guard.pre_push(tmp_path, None, None) != 0


def test_commit_guard_blocks_before_push(publication, monkeypatch):
    runner, calls, _ = publication
    monkeypatch.setattr(gh.guard, "scan", lambda *a, **k: {"result": "BLOCK"})
    assert gh.main(["--dry-run", "push"], runner=runner) == 1
    assert not any("push" in argv for argv, _ in calls)


def test_rerun_requires_current_head(publication, capsys):
    runner, _, replies = publication
    assert gh.main(["--dry-run", "ci-rerun", "--run-id", "12"], runner=runner) == 0
    assert json.loads(capsys.readouterr().out)["argv"] == ["gh", "run", "rerun", "12", "--repo", "example-owner/LSS"]
    replies["run_head"] = "b" * 40
    assert gh.main(["--dry-run", "ci-rerun", "--run-id", "12"], runner=runner) == 1


def thread_page(nodes, cursor=None, branch="codex/test"):
    return {"data": {"repository": {"pullRequest": {
        "headRefOid": HEAD, "headRefName": branch, "isCrossRepository": False,
        "reviewThreads": {"nodes": nodes, "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor}}}}}}


def thread(name, body, more=False):
    return {"id": name, "isResolved": False, "isOutdated": True, "path": "x.py", "line": 3,
            "comments": {"nodes": [{"author": {"login": "bot"}, "body": body}], "pageInfo": {"hasNextPage": more}}}


def listing_runner(runner, calls, pages):
    def listing(argv, *, cwd, input=None):
        if argv[:3] == ["gh", "api", "graphql"] and any("reviewThreads" in x for x in argv):
            calls.append((argv, input))
            count = sum(1 for c in calls if c[0][:3] == ["gh", "api", "graphql"])
            return SimpleNamespace(stdout=json.dumps(pages[count - 1]))
        return runner(argv, cwd=cwd, input=input)
    return listing


def test_thread_list_reads_only_the_assigned_branch_threads(publication, capsys):
    runner, calls, replies = publication
    pages = [thread_page([thread("PRRT_a", "P1 do something")], "c1"),
             thread_page([thread("PRRT_b", "x" * 4001, more=True)])]
    assert gh.main(["thread-list", "--pr", "48"], runner=listing_runner(runner, calls, pages)) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["thread"] for row in rows] == ["PRRT_a", "PRRT_b"]
    assert rows[0]["comments"] == [{"author": "bot", "body": "P1 do something", "truncated": False}]
    assert rows[1]["comments"][0]["truncated"] and rows[1]["more_comments"]
    graphql = [c[0] for c in calls if c[0][:3] == ["gh", "api", "graphql"]]
    assert all(argv[3:5] == ["--hostname", "github.com"] for argv in graphql)
    assert "cursor=c1" in graphql[1]
    assert not any("mutation" in " ".join(argv) for argv, _ in calls)


PRIVATE = "synthetic-" + "private-phrase"


@pytest.mark.parametrize("body", [
    PRIVATE,
    "x" * 3990 + PRIVATE,                       # passes only if the check reads past the printed 4,000
    "x" * 3995 + PRIVATE,                       # straddles the cut
    "see \\u0073ynthetic-private-phrase",      # a written escape that resolves to the literal
])
def test_thread_list_withholds_only_the_text_that_fails_the_checks(publication, capsys, body):
    runner, calls, _ = publication
    pages = [thread_page([thread("PRRT_a", "fine"), thread("PRRT_b", body)])]
    assert gh.main(["thread-list", "--pr", "48"], runner=listing_runner(runner, calls, pages)) == 0
    captured = capsys.readouterr()
    assert "private-phrase" not in captured.out + captured.err
    rows = [json.loads(line) for line in captured.out.splitlines()]
    assert [row["thread"] for row in rows] == ["PRRT_a", "PRRT_b"]
    assert rows[0]["comments"][0]["body"] == "fine"
    assert rows[1]["comments"][0] == {"author": "bot", "body": None, "body_withheld": True}
    assert rows[1]["path"] == "x.py" and rows[1]["line"] == 3


def test_thread_list_withholds_a_failing_path_and_author(publication, capsys):
    runner, calls, _ = publication
    node = thread("PRRT_a", "fine")
    node["path"] = PRIVATE + ".py"
    node["comments"]["nodes"][0]["author"] = {"login": PRIVATE}
    pages = [thread_page([node])]
    assert gh.main(["thread-list", "--pr", "48"], runner=listing_runner(runner, calls, pages)) == 0
    captured = capsys.readouterr()
    assert "private-phrase" not in captured.out + captured.err
    row = json.loads(captured.out)
    assert row["path"] is None and row["path_withheld"]
    assert row["comments"][0] == {"author": None, "author_withheld": True, "body": "fine", "truncated": False}


@pytest.mark.parametrize("field", ["thread", "more_comments", "isResolved", "isOutdated", "line"])
def test_thread_list_prints_nothing_when_structure_is_unexpected(publication, capsys, field):
    runner, calls, _ = publication
    node = thread("PRRT_a", "fine")
    if field == "thread":
        node["id"] = PRIVATE
    elif field == "more_comments":
        node["comments"]["pageInfo"]["hasNextPage"] = PRIVATE
    else:
        node[field] = PRIVATE
    pages = [thread_page([node])]
    assert gh.main(["thread-list", "--pr", "48"], runner=listing_runner(runner, calls, pages)) != 0
    captured = capsys.readouterr()
    assert captured.out == "" and "private-phrase" not in captured.err


def test_rejected_numbers_are_not_echoed(publication, capsys):
    runner, _, _ = publication
    for argv in (["thread-list", "--pr", PRIVATE], ["thread-list", "--pr=" + PRIVATE]):
        with pytest.raises(SystemExit):
            gh.main(argv, runner=runner)
        captured = capsys.readouterr()
        assert "private-phrase" not in captured.out + captured.err


def test_thread_list_prints_no_backslash_so_nothing_decodes_further(publication, capsys):
    runner, calls, _ = publication
    body = "regex a\\s+b and \\x5cu0073 and \\\\n"
    pages = [thread_page([thread("PRRT_a", body)])]
    assert gh.main(["thread-list", "--pr", "48"], runner=listing_runner(runner, calls, pages)) == 0
    out = capsys.readouterr().out
    printed = json.loads(out)["comments"][0]["body"]
    assert out.isascii()
    assert "\\" not in printed and printed == body.replace("\\", "\u2216")
    # A backslash inside a private literal prints as U+2216 and no longer forms it.
    pages = [thread_page([thread("PRRT_b", "see synthetic\\-private-phrase")])]
    assert gh.main(["thread-list", "--pr", "48"], runner=listing_runner(runner, [], pages)) == 0
    printed = json.loads(capsys.readouterr().out)["comments"][0]["body"]
    assert printed == "see synthetic\u2216-private-phrase"


def test_thread_list_keeps_other_threads_when_one_value_is_withheld(publication, capsys):
    runner, calls, _ = publication
    pages = [thread_page([thread("PRRT_a", "Cook" + "ie: ok"), thread("PRRT_b", "fine")])]
    assert gh.main(["thread-list", "--pr", "48"], runner=listing_runner(runner, calls, pages)) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["thread"] for row in rows] == ["PRRT_a", "PRRT_b"]
    assert rows[1]["comments"][0]["body"] == "fine"


@pytest.mark.parametrize("case", ["other_branch", "page_branch", "repeated_cursor"])
def test_thread_list_prints_nothing_unless_complete_and_clean(publication, capsys, case):
    runner, calls, replies = publication
    pages = [thread_page([thread("PRRT_a", "fine")], "c1"), thread_page([thread("PRRT_b", "fine")])]
    if case == "other_branch":
        replies["pr_branch"] = "codex/other"
    elif case == "page_branch":
        pages[1] = thread_page([thread("PRRT_b", "fine")], branch="codex/other")
    else:
        pages = [thread_page([], "c1"), thread_page([], "c1"), thread_page([])]
    assert gh.main(["thread-list", "--pr", "48"], runner=listing_runner(runner, calls, pages)) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "BLOCK" in captured.err


def test_resolve_records_reason_before_resolution(publication, tmp_path, capsys):
    runner, _, _ = publication
    reason = tmp_path / "reason.txt"
    reason.write_text("Addressed by current implementation", encoding="utf-8")
    assert gh.main(["--dry-run", "thread-resolve", "--thread", "PRRT_test", "--reason-file", str(reason)], runner=runner) == 0
    plans = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(plans) == 2
    assert "addPullRequestReviewThreadReply" in json.loads(plans[0]["stdin"])["query"]
    assert "resolveReviewThread" in plans[1]["argv"][4]


@pytest.mark.parametrize("arguments,expected", [
    (["issue-create", "--title", "Work item", "--body-file", "BODY", "--label", "work:queue",
      "--label", "agent_1-ready"],
     ["gh", "issue", "create", "--repo", "example-owner/LSS", "--title", "Work item",
      "--body-file", "-", "--label", "work:queue", "--label", "agent_1-ready"]),
    (["issue-comment", "--issue", "7", "--body-file", "BODY"],
     ["gh", "issue", "comment", "7", "--repo", "example-owner/LSS", "--body-file", "-"]),
    (["issue-edit", "--issue", "7", "--add-label", "queued", "--add-label", "agent:codex",
      "--remove-label", "held", "--remove-label", "old"],
     ["gh", "issue", "edit", "7", "--repo", "example-owner/LSS", "--add-label", "queued",
      "--add-label", "agent:codex", "--remove-label", "held", "--remove-label", "old"]),
    (["pr-comment", "--pr", "8", "--body-file", "BODY"],
     ["gh", "pr", "comment", "8", "--repo", "example-owner/LSS", "--body-file", "-"]),
    (["pr-create", "--title", "Interrupted work", "--body-file", "BODY", "--draft"],
     ["gh", "pr", "create", "--repo", "example-owner/LSS", "--base", "main", "--head",
      "codex/test", "--title", "Interrupted work", "--body-file", "-", "--draft"]),
    (["pr-ready", "--pr", "8"],
     ["gh", "pr", "ready", "8", "--repo", "example-owner/LSS"]),
    (["pr-draft", "--pr", "8"],
     ["gh", "pr", "ready", "8", "--repo", "example-owner/LSS", "--undo"]),
    (["comment-delete", "--comment-id", "123"],
     ["gh", "api", "--method", "DELETE", "repos/example-owner/LSS/issues/comments/123"]),
])
def test_new_operation_command_shapes(publication, tmp_path, capsys, arguments, expected):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_text("Reviewed work\n", encoding="utf-8")
    args = [str(path) if arg == "BODY" else arg for arg in arguments]
    assert gh.main(["--dry-run", *args], runner=runner) == 0
    assert json.loads(capsys.readouterr().out) == {
        "argv": expected, "stdin": "Reviewed work\n" if "BODY" in arguments else None}
    assert not any(argv == expected for argv, _ in calls)


@pytest.mark.parametrize("kind", ["issue", "pr"])
@pytest.mark.parametrize("post_fails", [False, True])
def test_close_posts_reason_before_closing(publication, tmp_path, kind, post_fails):
    runner, calls, replies = publication
    path = tmp_path / "reason.txt"
    path.write_text("Work is superseded\n", encoding="utf-8")
    if post_fails:
        replies["fail_command"] = ["gh", kind, "comment"]
    assert gh.main([kind + "-close", "--" + kind, "7", "--reason-file", str(path)],
                   runner=runner) == (1 if post_fails else 0)
    writes = [(argv, text) for argv, text in calls if argv[:2] == ["gh", kind] and argv[2] != "view"]
    expected = [(["gh", kind, "comment", "7", "--repo", "example-owner/LSS", "--body-file", "-"],
                 "Work is superseded\n")]
    if not post_fails:
        expected.append((["gh", kind, "close", "7", "--repo", "example-owner/LSS"], None))
    assert writes == expected


@pytest.mark.parametrize("arguments", [
    ["issue-create", "--title", "Work", "--body-file"],
    ["issue-comment", "--issue", "7", "--body-file"],
    ["issue-close", "--issue", "7", "--reason-file"],
    ["issue-edit", "--issue", "7", "--add-label", "queued"],
    ["pr-comment", "--pr", "8", "--body-file"],
    ["comment-delete", "--comment-id", "123"],
])
def test_unbound_operations_work_without_agent_checkout(publication, tmp_path, monkeypatch, arguments):
    runner, calls, replies = publication
    replies["branch"] = "main"
    replies["pr_branch"] = "someone/other"
    monkeypatch.delenv("LSS_AGENT_BRANCH")
    path = tmp_path / "body.txt"
    path.write_text("Reviewed work", encoding="utf-8")
    args = arguments + ([str(path)] if arguments[-1].endswith("-file") else [])
    assert gh.main(args, runner=runner) == 0
    assert not any("symbolic-ref" in argv or "rev-parse" in argv for argv, _ in calls)


@pytest.mark.parametrize("operation", ["pr-ready", "pr-draft", "pr-close"])
@pytest.mark.parametrize("mismatch", ["remote_branch", "fork", "checkout", "missing_assignment"])
def test_pr_state_requires_assigned_branch(publication, tmp_path, monkeypatch, operation, mismatch):
    runner, calls, replies = publication
    if mismatch == "remote_branch":
        replies["pr_branch"] = "codex/other"
    elif mismatch == "fork":
        replies["cross_repository"] = True
    elif mismatch == "checkout":
        replies["branch"] = "main"
    else:
        monkeypatch.delenv("LSS_AGENT_BRANCH")
    path = tmp_path / "reason.txt"
    path.write_text("Reviewed reason", encoding="utf-8")
    args = [operation, "--pr", "8"]
    if operation == "pr-close":
        args += ["--reason-file", str(path)]
    assert gh.main(args, runner=runner) == 1
    assert not any(argv[:3] in (["gh", "pr", "ready"], ["gh", "pr", "comment"],
                               ["gh", "pr", "close"]) for argv, _ in calls)


@pytest.mark.parametrize("operation", ["issue-create", "issue-comment", "issue-close", "pr-comment", "pr-close"])
@pytest.mark.parametrize("unsafe", [
    "synthetic-" + "private-phrase", "gh" + "p_" + "x" * 40,
    "C:" + chr(92) + "Users" + chr(92) + "SyntheticUser", "LSS-" + "CANARY-12345678",
])
def test_all_new_body_paths_inspect_before_writing(publication, tmp_path, capsys, operation, unsafe):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_text(unsafe, encoding="utf-8")
    args = [operation]
    if operation == "issue-create":
        args += ["--title", "Work"]
    else:
        args += ["--issue" if operation.startswith("issue-") else "--pr", "7"]
    args += ["--reason-file" if operation.endswith("-close") else "--body-file", str(path)]
    assert gh.main(args, runner=runner) == 1
    assert not any(argv[0] == "gh" and argv[2] != "view" for argv, _ in calls)
    assert unsafe not in capsys.readouterr().out


@pytest.mark.parametrize("suffix,accepted", [
    ("", True), ("\n", False), (" ", False), (" extra", False),
    ("\n" + "LSS-" + "CANARY-abcdefgh", False),
    ("\nsynthetic-" + "private-phrase", False),
    ("\n" + "gh" + "p_" + "x" * 40, False),
])
def test_canary_exception_requires_exactly_one_token(publication, tmp_path, suffix, accepted):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    text = "lss-" + "canary-1234abcd" + suffix
    path.write_text(text, encoding="utf-8")
    assert gh.main(["issue-comment", "--issue", "7", "--body-file", str(path),
                    "--allow-canary-test"], runner=runner) == (0 if accepted else 1)
    writes = [(argv, value) for argv, value in calls if argv[:3] == ["gh", "issue", "comment"]]
    assert len(writes) == int(accepted)
    if accepted:
        assert writes[0][1] == text


@pytest.mark.parametrize("text", ["Safe text", "", "LSS-" + "CANARY-short", " LSS-" + "CANARY-12345678"])
def test_canary_flag_rejects_non_canary_body(publication, tmp_path, text):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_text(text, encoding="utf-8")
    assert gh.main(["issue-comment", "--issue", "7", "--body-file", str(path),
                    "--allow-canary-test"], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


def test_canary_exception_never_bypasses_private_literals(publication, tmp_path, monkeypatch, capsys):
    runner, calls, _ = publication
    text = "LSS-" + "CANARY-12345678"
    deny = tmp_path / "private-canary-list.txt"
    deny.write_text(text, encoding="utf-8")
    monkeypatch.setenv("LSS_PUBLISH_DENYLIST", str(deny))
    path = tmp_path / "body.txt"
    path.write_text(text, encoding="utf-8")
    assert gh.main(["issue-comment", "--issue", "7", "--body-file", str(path),
                    "--allow-canary-test"], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)
    assert text not in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [
    ["issue-create", "--title", "Work", "--body-file", "unused", "--allow-canary-test"],
    ["pr-comment", "--pr", "7", "--body-file", "unused", "--allow-canary-test"],
    ["issue-close", "--issue", "7", "--reason-file", "unused", "--allow-canary-test"],
    ["issue-edit", "--issue", "7", "--title", "Changed"],
    ["issue-edit", "--issue", "7", "--body-file", "unused"],
    ["issue-comment", "--issue", "7", "--body-f", "unused"],
])
def test_new_operations_refuse_unlisted_options(publication, arguments):
    runner, calls, _ = publication
    with pytest.raises(SystemExit):
        gh.main(arguments, runner=runner)
    assert calls == []


@pytest.mark.parametrize("operation,selector", [
    ("issue-comment", "--issue"), ("issue-close", "--issue"), ("issue-edit", "--issue"),
    ("pr-comment", "--pr"), ("pr-ready", "--pr"), ("pr-draft", "--pr"), ("pr-close", "--pr"),
    ("comment-delete", "--comment-id"),
])
@pytest.mark.parametrize("value", ["abc", "0", "-1", "+1", "1.0", "1/2", "https://github.com/other/repo/issues/1", "\u0661"])
def test_new_ids_are_positive_ascii_digits(publication, operation, selector, value):
    runner, calls, _ = publication
    args = [operation, selector, value]
    if operation.endswith("-comment"):
        args += ["--body-file", "unused"]
    elif operation.endswith("-close"):
        args += ["--reason-file", "unused"]
    elif operation == "issue-edit":
        args += ["--add-label", "queued"]
    with pytest.raises(SystemExit):
        gh.main(args, runner=runner)
    assert calls == []


@pytest.mark.parametrize("option,operation", [
    ("--label", "issue-create"), ("--add-label", "issue-edit"), ("--remove-label", "issue-edit")])
@pytest.mark.parametrize("label", ["", "Upper", "has space", "a,b", "a" * 41, "a/b", "\u00e9"])
def test_invalid_labels_never_write(publication, tmp_path, option, operation, label):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_text("Reviewed work", encoding="utf-8")
    args = ([operation, "--title", "Work", "--body-file", str(path)] if operation == "issue-create"
            else [operation, "--issue", "7"])
    assert gh.main([*args, option + "=" + label], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


@pytest.mark.parametrize("label", ["a", "a" * 40, "--repo"])
@pytest.mark.parametrize("option,operation", [
    ("--label", "issue-create"), ("--add-label", "issue-edit"), ("--remove-label", "issue-edit")])
def test_valid_label_boundaries_and_option_like_values(publication, tmp_path, label, option, operation):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_text("Reviewed work", encoding="utf-8")
    args = ([operation, "--title", "Work", "--body-file", str(path)] if operation == "issue-create"
            else [operation, "--issue", "7"])
    assert gh.main([*args, option + "=" + label], runner=runner) == 0
    command = calls[-1][0]
    if label.startswith("-"):
        assert command[-1] == option + "=" + label
    else:
        assert command[-2:] == [option, label]
    assert command.count("--repo") == 1


@pytest.mark.parametrize("arguments", [
    ["issue-create", "--title", "synthetic-" + "private-phrase", "--body-file", "BODY"],
    ["issue-create", "--title", "Work", "--body-file", "BODY", "--label", "synthetic-private-phrase"],
    ["issue-edit", "--issue", "7", "--add-label", "synthetic-private-phrase"],
    ["issue-edit", "--issue", "7", "--remove-label", "synthetic-private-phrase"],
    ["issue-create", "--title", "LSS-" + "CANARY-12345678", "--body-file", "BODY"],
])
def test_titles_and_valid_labels_receive_public_inspection(publication, tmp_path, arguments):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_text("Reviewed work", encoding="utf-8")
    assert gh.main([str(path) if arg == "BODY" else arg for arg in arguments], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


@pytest.mark.parametrize("operation", ["issue-create", "issue-comment", "issue-close", "issue-edit",
                                       "pr-comment", "pr-ready", "pr-draft", "pr-close", "comment-delete"])
@pytest.mark.parametrize("field", ["origin", "push_urls"])
def test_new_operations_refuse_wrong_repository(publication, operation, field):
    runner, calls, replies = publication
    replies[field] = "https://github.com/other-owner/other.git"
    args = [operation]
    if operation == "issue-create":
        args += ["--title", "Work", "--body-file", "unused"]
    elif operation == "comment-delete":
        args += ["--comment-id", "7"]
    else:
        args += ["--issue" if operation.startswith("issue-") else "--pr", "7"]
        if operation.endswith("-comment"):
            args += ["--body-file", "unused"]
        elif operation.endswith("-close"):
            args += ["--reason-file", "unused"]
        elif operation == "issue-edit":
            args += ["--add-label", "queued"]
    assert gh.main(args, runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


@pytest.mark.parametrize("data", [b"a" * (1024 * 1024 + 1), b"\xff", b" \n"])
def test_new_body_paths_fail_closed_on_invalid_files(publication, tmp_path, data):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_bytes(data)
    assert gh.main(["issue-comment", "--issue", "7", "--body-file", str(path)], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


def test_issue_create_prints_gh_result_and_reads_body_once(publication, tmp_path, monkeypatch, capsys):
    runner, calls, replies = publication
    path = tmp_path / "body.txt"
    path.write_bytes(b"Reviewed purpose\r\n")
    original_open = Path.open
    reads = []
    def tracked_open(self, *args, **kwargs):
        if self == path:
            reads.append((args, kwargs))
        return original_open(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", tracked_open)
    assert gh.main(["issue-create", "--title", "Work", "--body-file", str(path)], runner=runner) == 0
    assert len(reads) == 1
    assert calls[-1][1] == "Reviewed purpose\n"
    assert capsys.readouterr().out == replies["write_stdout"]


def test_issue_edit_requires_a_label_change(publication):
    runner, calls, _ = publication
    assert gh.main(["issue-edit", "--issue", "7"], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


@pytest.mark.parametrize("operation", ["issue-create", "pr-create"])
def test_title_inspection_uses_literal_text(publication, tmp_path, monkeypatch, operation):
    runner, calls, _ = publication
    text = 'synthetic-"private-phrase'
    deny = tmp_path / "quoted-denylist.txt"
    deny.write_text(text, encoding="utf-8")
    monkeypatch.setenv("LSS_PUBLISH_DENYLIST", str(deny))
    path = tmp_path / "body.txt"
    path.write_text("Reviewed work", encoding="utf-8")
    assert gh.main([operation, "--title", text, "--body-file", str(path)], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


@pytest.mark.parametrize("operation", ["issue-create", "pr-create"])
def test_title_size_limit_counts_utf8_bytes(publication, tmp_path, operation):
    runner, calls, _ = publication
    path = tmp_path / "body.txt"
    path.write_text("Reviewed work", encoding="utf-8")
    assert gh.main([operation, "--title", "\u00e9" * (512 * 1024 + 1),
                    "--body-file", str(path)], runner=runner) == 1
    assert not any(argv[0] == "gh" for argv, _ in calls)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows installer")
def test_installer_plan_and_non_elevated_refusal(tmp_path):
    script = ROOT / "gates" / "install_gates.ps1"
    target = tmp_path / "private-bin"
    command = ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(script), "-Target", str(target)]
    result = subprocess.run([*command, "-WhatIf"], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["target"] == str(target) and plan["mutates"] is False and plan["elevation_required"] is True
    assert not target.exists()
    # Never call the real installer when this test process is elevated.
    import ctypes
    if ctypes.windll.shell32.IsUserAnAdmin():
        pytest.skip("Non-elevated refusal requires a normal-user process")
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "Elevation required" in result.stderr
    assert not target.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows installer")
@pytest.mark.parametrize("case", ["explicit-refused", "path-shim", "explicit-trusted", "missing-git"])
def test_installer_plan_checks_tool_paths(tmp_path, case):
    script = ROOT / "gates" / "install_gates.ps1"
    target = tmp_path / "gate"
    shell = ["pwsh", "-NoProfile", "-NonInteractive"]
    command = [*shell, "-File", str(script), "-Target", str(target), "-WhatIf"]
    env = os.environ.copy()
    name = "gh"
    path = tmp_path / "gh.exe"
    if case in ("explicit-refused", "path-shim"):
        path.touch()
        if case == "path-shim":
            env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
        else:
            command += ["-Gh", str(path)]
    elif case == "explicit-trusted":
        path = Path(os.environ["SystemRoot"]) / "System32" / "where.exe"
        command += ["-Gh", str(path)]
    else:
        name = "git"
        path = tmp_path / "missing-git.exe"
        command += ["-Git", str(path)]

    result = subprocess.run(command, env=env, capture_output=True, encoding="utf-8", timeout=30,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0, result.stderr
    tool = json.loads(result.stdout)["tools"][name]
    assert tool["path"] == str(path)
    assert not target.exists()
    if case == "explicit-trusted":
        expected = subprocess.run([
            *shell, "-Command",
            "(Get-FileHash -LiteralPath (Join-Path $env:SystemRoot 'System32/where.exe') -Algorithm SHA256).Hash",
        ], check=True, capture_output=True, text=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        assert "refused" not in tool
        assert len(tool["sha256"]) == 64
        assert tool["sha256"] == expected.stdout.strip().lower()
    else:
        assert "sha256" not in tool
        assert tool["refused"]
        if case in ("explicit-refused", "path-shim"):
            assert "administrator" in tool["refused"]


@pytest.mark.parametrize("arguments", [
    ["issue-close", "--issue", "7", "--reason-file", "BODY"],
    ["issue-edit", "--issue", "7", "--add-label", "queued"],
])
@pytest.mark.parametrize("url", [
    "https://github.com/example-owner/LSS/pull/7",
    "https://github.com/example-owner/LSS/issues/8",
    "https://github.com/other-owner/LSS/issues/7",
])
def test_issue_state_operations_refuse_pull_requests(publication, tmp_path, arguments, url):
    """gh issue close/edit accept a pull request number; the entry must not."""
    runner, calls, replies = publication
    replies["issue_url"] = url
    path = tmp_path / "reason.txt"
    path.write_text("Work is superseded\n", encoding="utf-8")
    args = [str(path) if arg == "BODY" else arg for arg in arguments]
    assert gh.main(args, runner=runner) == 1
    assert not any(argv[:2] == ["gh", "issue"] and argv[2] != "view" for argv, _ in calls)


def test_run_carries_text_outside_the_console_code_page(tmp_path):
    """A body with an emoji reaches the child unchanged whatever the Windows code page is."""
    text = "Reviewed \U0001f916 日本語\n"
    echo = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
    assert gh.run([sys.executable, "-I", "-c", echo], cwd=tmp_path, input=text).stdout == text


def test_dry_run_output_is_ascii_json(publication, tmp_path, capsysbinary):
    runner, _, _ = publication
    path = tmp_path / "body.txt"
    path.write_text("Reviewed \U0001f916\n", encoding="utf-8")
    assert gh.main(["--dry-run", "issue-comment", "--issue", "7", "--body-file", str(path)], runner=runner) == 0
    out = capsysbinary.readouterr().out
    assert out.isascii() and json.loads(out)["stdin"] == "Reviewed \U0001f916\n"


def test_only_git_push_gets_the_longer_timeout(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(gh, "run_bounded", lambda argv, **k: seen.append(k["timeout"]))
    gh.run(["git", "-C", "repo", "push", "origin", "x:refs/heads/y"], cwd=".")
    gh.run([str(tmp_path / "git.exe"), "-C", "repo", "push", "origin", "x:refs/heads/y"], cwd=".")
    gh.run(["git", "-C", "repo", "rev-parse", "HEAD"], cwd=".")
    gh.run(["gh", "pr", "create"], cwd=".")
    assert seen == [900, 900, 120, 120]


def test_a_timeout_ends_children_that_hold_the_output_open(tmp_path):
    import time
    child = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        gh.run_bounded([sys.executable, "-c", child], cwd=tmp_path, timeout=2)
    assert time.monotonic() - started < 30


def test_bounded_run_reports_output_and_failure(tmp_path):
    done = gh.run_bounded([sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"], cwd=tmp_path,
                          input="body", timeout=30)
    assert done.stdout.strip() == "BODY"
    with pytest.raises(subprocess.CalledProcessError):
        gh.run_bounded([sys.executable, "-c", "raise SystemExit(3)"], cwd=tmp_path, timeout=30)


def test_a_failed_tree_kill_still_ends_the_command_and_reports_the_timeout(tmp_path, monkeypatch):
    import time
    real_run = subprocess.run
    def refuse_taskkill(argv, **k):
        if argv[:1] == ["taskkill"]:
            return SimpleNamespace(returncode=1)
        return real_run(argv, **k)
    monkeypatch.setattr(gh.subprocess, "run", refuse_taskkill)
    monkeypatch.setattr(gh.os, "killpg", lambda *a: (_ for _ in ()).throw(OSError("denied")), raising=False)
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        gh.run_bounded([sys.executable, "-c", "import time; time.sleep(60)"], cwd=tmp_path, timeout=2)
    assert time.monotonic() - started < 30


@pytest.mark.parametrize("published, expected", [("c" * 40, [HEAD, "b" * 40]), (None, [HEAD, "b" * 40, "c" * 40])])
def test_lss_gh_scans_only_commits_the_destinations_main_lacks(publication, monkeypatch, published, expected):
    runner, calls, _ = publication
    monkeypatch.setattr(gh.guard, "published_main", lambda repo, remote, url: published if remote == "origin" else None)
    scanned = []
    monkeypatch.setattr(gh.guard, "scan", lambda repo, oid, **k: scanned.append(oid) or {"result": "PASS"})
    def answer(argv, *, cwd, input=None):
        if argv[3:] == ["--no-replace-objects", "rev-list", HEAD, "^" + "c" * 40]:
            calls.append((argv, input))
            return SimpleNamespace(stdout=HEAD + "\n" + "b" * 40 + "\n")
        if argv[3:] == ["--no-replace-objects", "rev-list", HEAD]:
            calls.append((argv, input))
            return SimpleNamespace(stdout="\n".join([HEAD, "b" * 40, "c" * 40]) + "\n")
        return runner(argv, cwd=cwd, input=input)
    assert gh.main(["--dry-run", "push"], runner=answer) == 0
    assert scanned == expected


def test_lss_gh_scans_the_tip_even_when_main_already_holds_it(publication, monkeypatch):
    runner, calls, _ = publication
    monkeypatch.setattr(gh.guard, "published_main", lambda *a: HEAD)
    scanned = []
    monkeypatch.setattr(gh.guard, "scan", lambda repo, oid, **k: scanned.append(oid) or {"result": "PASS"})
    def answer(argv, *, cwd, input=None):
        if argv[3:] == ["--no-replace-objects", "rev-list", HEAD, "^" + HEAD]:
            return SimpleNamespace(stdout="")
        return runner(argv, cwd=cwd, input=input)
    assert gh.main(["--dry-run", "push"], runner=answer) == 0
    assert scanned == [HEAD]


def test_a_new_branch_push_skips_commits_already_on_the_fetched_main(tmp_path, monkeypatch):
    import io
    main = "c" * 40
    monkeypatch.setattr(gh.guard.sys, "stdin", io.StringIO(f"HEAD {HEAD} refs/heads/claude/x {'0' * 40}\n"))
    monkeypatch.setattr(gh.guard, "resolve_object", lambda *a: (HEAD, "commit"))
    monkeypatch.setattr(gh.guard, "published_main", lambda repo, remote, url: main if remote == "origin" else None)
    asked = []
    monkeypatch.setattr(gh.guard, "git", lambda repo, *args: asked.append(args) or HEAD.encode())
    monkeypatch.setattr(gh.guard, "scan", lambda repo, oid, **k: {"result": "PASS", "files_checked": 1, "findings": [],
                                                                  "object_oid": oid, "allowlist_sha256": "synthetic"})
    assert gh.guard.pre_push(tmp_path, None, None, "origin", "https://example.invalid/repo.git") == 0
    assert asked == [("rev-list", HEAD, "^" + main)]


def test_a_stalled_destination_query_ends_and_falls_back_to_a_full_scan(tmp_path, monkeypatch):
    import time
    real_popen = subprocess.Popen
    # git stands in for a stalled ls-remote whose helper (a grandchild) keeps git's output open.
    stall = ("import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
             "time.sleep(60)")
    monkeypatch.setattr(gh.guard.subprocess, "Popen", lambda argv, **k: real_popen(
        [sys.executable, "-c", stall] if argv[:1] == ["git"] else argv, **k))
    monkeypatch.setattr(gh.guard, "LS_REMOTE_TIMEOUT", 2)
    monkeypatch.setattr(gh.guard, "url_rewrites", lambda repo: False)
    started = time.monotonic()
    assert gh.guard.published_main(tmp_path, "origin", "https://example.invalid/repo.git") is None
    assert time.monotonic() - started < 30


def test_a_refused_tree_kill_still_ends_git_and_falls_back(tmp_path, monkeypatch):
    import time
    real_popen = subprocess.Popen
    def popen(argv, **k):
        if argv[:1] == ["taskkill"]:
            raise OSError("refused")
        return real_popen([sys.executable, "-c", "import time; time.sleep(60)"] if argv[:1] == ["git"] else argv, **k)
    monkeypatch.setattr(gh.guard.subprocess, "Popen", popen)
    monkeypatch.setattr(gh.guard, "LS_REMOTE_TIMEOUT", 2)
    monkeypatch.setattr(gh.guard, "url_rewrites", lambda repo: False)
    started = time.monotonic()
    assert gh.guard.published_main(tmp_path, "origin", "https://example.invalid/repo.git") is None
    assert time.monotonic() - started < 30


@pytest.mark.parametrize("reply,local,trusted", [
    ("c" * 40 + "\trefs/heads/main\n", True, True),
    ("c" * 40 + "\trefs/heads/main\n", False, False),     # the destination's main is not in this repository
    ("", True, False),                                    # no main at the destination
    (None, True, False),                                  # the destination cannot be asked
    ("c" * 40 + "\trefs/heads/main\n" + "d" * 40 + "\trefs/heads/main\n", True, False)])
def test_only_the_destinations_own_main_is_trusted(tmp_path, monkeypatch, reply, local, trusted):
    main = "c" * 40
    asked = []
    def git(repo, *args, **kwargs):
        asked.append(args)
        if reply is None:
            raise gh.guard.GuardError("network")
        return reply.encode()
    def resolve(repo, oid):
        if not local:
            raise gh.guard.GuardError("missing")
        return oid, "commit"
    monkeypatch.setattr(gh.guard, "git", git)
    monkeypatch.setattr(gh.guard, "resolve_object", resolve)
    monkeypatch.setattr(gh.guard, "url_rewrites", lambda repo: False)
    assert (gh.guard.published_main(tmp_path, "origin", "https://example.invalid/a.git") == main) == trusted
    assert asked == [("ls-remote", "--", "https://example.invalid/a.git", "refs/heads/main")]
    assert gh.guard.published_main(tmp_path, None, None) is None


def test_a_url_rewrite_rule_disables_the_trust(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert gh.guard.url_rewrites(tmp_path) is False
    subprocess.run(["git", "-C", str(tmp_path), "config", "url.https://example.invalid/b/.insteadOf",
                    "https://example.invalid/a/"], check=True)
    assert gh.guard.url_rewrites(tmp_path) is True
    assert gh.guard.published_main(tmp_path, "origin", "https://example.invalid/a/repo.git") is None
    empty = tmp_path / "empty.config"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG", str(empty))   # narrows `git config` only; the rule still applies
    assert gh.guard.url_rewrites(tmp_path) is True
