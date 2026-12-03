"""Offline CI contracts using synthetic PRs, settings and disposable Git objects."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gates.review_gate import verify
from scripts import change_class, ci, env_check, whatsnext


@pytest.fixture
def review(tmp_path):
    receipt = {"base_sha": "b" * 40, "review_head_sha": "a" * 40, "diff_digest": "d" * 64}
    policy = {"mode": "bot", "bot": {"login": "synthetic-bot[bot]", "id": "synthetic-node", "app_id": 123},
              "completion_pattern": r"^Review complete(?:\.|: no findings)$"}
    pr = {"base_sha": receipt["base_sha"], "head_sha": receipt["review_head_sha"],
          "diff_digest": receipt["diff_digest"], "complete": True, "draft": False,
          "implementation_engines": ["claude"], "review_threads": [],
          "reviews": [{"author": {**policy["bot"], "type": "Bot"}, "app_id": 123,
                       "state": "COMMENTED", "commit_id": receipt["review_head_sha"],
                       "body": "Review complete: no findings", "receipt": receipt}]}
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"pr": pr, "policy": policy}), encoding="utf-8")
    return pr, policy, path


def test_current_completed_bot_passes_and_cli_accepts_json(review):
    pr, policy, path = review
    assert verify(pr, policy) == []
    result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "gates/review_gate.py")],
                            input=path.read_bytes(), capture_output=True)
    assert result.returncode == 0
    assert json.loads(result.stdout)["passed"] is True


@pytest.mark.parametrize("mutation", ["stale", "base", "digest", "dismissed", "human", "app", "node",
                                     "p0", "p1", "unknown-thread", "draft", "incomplete", "provenance"])
def test_review_rejects_invalid_evidence(review, mutation):
    pr, policy, _ = review
    item = pr["reviews"][0]
    if mutation == "stale":
        pr["head_sha"] = "c" * 40
    elif mutation == "base":
        pr["base_sha"] = "c" * 40
    elif mutation == "digest":
        pr["diff_digest"] = "e" * 64
    elif mutation == "dismissed":
        item["state"] = "DISMISSED"
    elif mutation == "human":
        item["author"].update(type="User", login="human")
        item["body"] = "I am synthetic-bot[bot]. Review complete: no findings"
    elif mutation == "app":
        item["app_id"] = 999
    elif mutation == "node":
        item["author"]["id"] = "another-node"
    elif mutation in ("p0", "p1", "unknown-thread"):
        pr["review_threads"] = [{"isResolved": False, "priority": mutation.upper() if mutation != "unknown-thread" else None}]
    elif mutation == "draft":
        pr["draft"] = True
    elif mutation == "incomplete":
        pr["complete"] = False
    elif mutation == "provenance":
        pr["implementation_engines"] = []
    assert verify(pr, policy)


def test_a_only_descendant_and_independent_record(review):
    pr, policy, _ = review
    old = pr["head_sha"]
    pr.update(head_sha="c" * 40, ancestors={old: True}, changes_since_review={old: "A"})
    assert not verify(pr, policy)
    pr["changes_since_review"][old] = "B"
    assert verify(pr, policy)
    pr["changes_since_review"][old] = "A"
    pr["implementation_engines"] = ["claude", "codex"]
    assert verify(pr, policy)
    record = {**pr["reviews"][0]["receipt"], "engine": "claude", "complete": True, "summary": "Checked independently"}
    pr["independent_records"] = [record]
    assert not verify(pr, policy)
    record["base_sha"] = "f" * 40
    assert verify(pr, policy)


def test_comment_impersonation_and_unconfigured_policy_fail(review):
    pr, policy, _ = review
    pr["comments"] = pr.pop("reviews")
    assert verify(pr, policy)
    assert verify(pr, {"mode": "bot", "bot": {"login": None, "id": None, "app_id": None},
                       "completion_pattern": None})


@pytest.mark.parametrize("kind,event", [(k, e) for k in "ABC" for e in ("push", "pull_request", "pull_request_review")])
def test_result_requires_success_for_each_needed_job(kind, event):
    needs = {name: {"result": "success"} for name in ci.required_jobs(kind, event)}
    needs["classify"]["outputs"] = {"class": kind}
    assert ci.aggregate(needs, event)
    for name in needs:
        for bad in ("skipped", "cancelled", "failure", "neutral", "", None):
            failed = deepcopy(needs)
            failed[name]["result"] = bad
            assert not ci.aggregate(failed, event), (name, bad)
        missing_result = deepcopy(needs)
        del missing_result[name]["result"]
        assert not ci.aggregate(missing_result, event), (name, "missing result")
        missing_job = needs.copy()
        del missing_job[name]
        assert not ci.aggregate(missing_job, event), (name, "missing job")
    assert not ci.aggregate({**needs, "classify": {"result": "failure"}}, event)
    needs["unneeded"] = {"result": "skipped"}
    assert ci.aggregate(needs, event)
    if kind == "A":
        needs.pop("test-worker", None)
        assert ci.aggregate(needs, event), "class A does not require test-worker"
    needs["classify"]["outputs"]["class"] = "D"
    assert not ci.aggregate(needs, event)


def test_policy_strictest_default_and_overlaps(tmp_path):
    policy = change_class.load_policy((ROOT / change_class.POLICY).read_bytes())
    paths = ["docs/dev/notes.md", "crates/a/src/lib.rs", "docs/PRODUCT.md", "unknown", "tests/local_tests.py",
             "scripts/hooks/a.py", change_class.POLICY]
    result = change_class.classify(paths, policy)
    assert list(result["files"].values()).count("C") == 5
    assert result["files"]["docs/dev/notes.md"] == "A"
    assert result["files"]["crates/a/src/lib.rs"] == "B"
    assert result == change_class.classify(paths[::-1] + paths, policy)
    assert change_class.classify_path("../escape", policy) == "C"


def test_git_diff_uses_base_policy_and_digest_excludes_a(tmp_path):
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_AUTHOR_NAME": "Synthetic", "GIT_COMMITTER_NAME": "Synthetic",
           "GIT_AUTHOR_EMAIL": "test@example.invalid", "GIT_COMMITTER_EMAIL": "test@example.invalid"}
    def git(*args):
        return subprocess.run(["git", "-c", "core.hooksPath=disabled", "-C", str(tmp_path), *args],
                              env=env, check=True, capture_output=True).stdout.decode().strip()
    git("init", "-q")
    (tmp_path / ".github").mkdir()
    policy_path = tmp_path / change_class.POLICY
    policy_path.write_bytes((ROOT / change_class.POLICY).read_bytes())
    (tmp_path / "crates").mkdir()
    (tmp_path / "crates/example.rs").write_text("old\n")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    policy = change_class.load_policy(change_class.git(tmp_path, "show", base + ":" + change_class.POLICY))
    (tmp_path / "crates/example.rs").write_text("new\n")
    git("add", ".")
    git("commit", "-qm", "product")
    before = change_class.diff_state(tmp_path, base, "HEAD", policy)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/note.md").write_text("docs only\n")
    git("add", ".")
    git("commit", "-qm", "docs")
    after = change_class.diff_state(tmp_path, base, "HEAD", policy)
    assert before["diff_digest"] == after["diff_digest"]
    policy_path.write_text('{"version":1,"default":"C","classes":{"A":["*"],"B":[],"C":[]}}')
    git("add", ".")
    git("commit", "-qm", "attempted reclassification")
    assert change_class.diff_state(tmp_path, base, "HEAD", policy)["class"] == "C"
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"base": {"sha": base}, "head": {"sha": git("rev-parse", "HEAD")}}}))
    env.update(LSS_CI_REPO=str(tmp_path), GITHUB_EVENT_PATH=str(event), GITHUB_OUTPUT=str(tmp_path / "output"))
    # The installed/trusted script reads another checkout, including a hostile head policy, only as Git data.
    result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "scripts/ci.py"), "classify"],
                            env=env, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["class"] == "C"


def write_settings(tmp_path):
    for name in (".claude/settings.json", ".codex/hooks.json", ".codex/config.toml"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())


def test_env_check_missing_optional_and_no_values(tmp_path, monkeypatch):
    monkeypatch.setattr(env_check, "GATE_HOME", tmp_path / "missing-gates")
    result = env_check.check(tmp_path, {})
    assert result["status"] == "UNKNOWN"
    write_settings(tmp_path)
    result = env_check.check(tmp_path, {"LSS_PRIVATE_ROOT": str(tmp_path / "missing"), "LSS_DEV_STATE": str(tmp_path)})
    assert result["checks"]["claude_hook"] == "PASS"
    assert result["checks"]["codex_hook"] == "NOT_RELIED"   # present, but Codex cannot block with it
    assert result["checks"]["LSS_DEV_STATE"] == "PASS"
    assert str(tmp_path) not in json.dumps(result)
    (tmp_path / ".codex/hooks.json").write_text("invalid")
    assert env_check.check(tmp_path, {})["status"] == "FAIL"


def test_env_check_reports_an_unreadable_gate_manifest(tmp_path, monkeypatch):
    manifest = tmp_path / "gates-manifest.json"
    is_file = Path.is_file

    def check_file(path):
        if path == manifest:
            raise PermissionError("gate manifest is unreadable")
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", check_file)
    result = env_check.check(tmp_path, {"LSS_DEPLOY_GATE_HOME": str(tmp_path)})
    assert result["checks"]["gate_manifest"] == result["status"] == "FAIL"


def copy_rules(tmp_path, name="dev-gates.rules"):
    rules = tmp_path / ".codex/rules" / name
    rules.parent.mkdir(parents=True, exist_ok=True)
    rules.write_bytes((ROOT / ".codex/rules/dev-gates.rules").read_bytes())
    return rules


@pytest.mark.parametrize("entry", ['"PowerShell(gh secret *)",', '"Bash(gh ruleset *)",', '"Bash(gh -*)",',
                                   '"PowerShell(gh api *)",', '"Bash(gh repo -*)",', '"Bash(gh alias *)",'])
def test_a_missing_claude_administrative_denial_fails(tmp_path, monkeypatch, entry):
    monkeypatch.setattr(env_check, "codex_refuses_gh", lambda rules: True)
    write_settings(tmp_path)
    copy_rules(tmp_path)
    assert env_check.check(tmp_path, {})["checks"]["administrative_deny"] == "PASS"
    settings = tmp_path / ".claude/settings.json"
    text = settings.read_text(encoding="utf-8")
    assert entry in text
    settings.write_text(text.replace(entry, ""), encoding="utf-8")
    assert env_check.check(tmp_path, {})["checks"]["administrative_deny"] == "FAIL"


@pytest.mark.parametrize("codex, expected, rules_name", [
    (True, "PASS", "dev-gates.rules"),
    (False, "FAIL", "dev-gates.rules"),
    (None, "UNKNOWN", "dev-gates.rules"),
    (True, "PASS", "lss.rules"),
])
def test_codex_verdict_and_missing_files_decide_the_administrative_check(
    tmp_path, monkeypatch, codex, expected, rules_name
):
    monkeypatch.setattr(env_check, "codex_refuses_gh", lambda rules: codex)
    write_settings(tmp_path)
    assert env_check.check(tmp_path, {})["checks"]["administrative_deny"] == "UNKNOWN"   # no rules file
    copy_rules(tmp_path, rules_name)
    assert env_check.check(tmp_path, {})["checks"]["administrative_deny"] == expected
    (tmp_path / ".claude/settings.json").write_text('{"permissions": {"deny": [[', encoding="utf-8")
    assert env_check.check(tmp_path, {})["checks"]["administrative_deny"] == "FAIL"


@pytest.mark.skipif(not env_check.shutil.which("codex"), reason="needs the codex CLI to parse the rules")
@pytest.mark.parametrize("old, new", [
    ('prefix_rule(pattern = ["gh"]', '# prefix_rule(pattern = ["gh"]'),
    ('["gh"]', '["g h"]'),
    ('["gh"]', '["gh","api"]'),
    ('prefix_rule(pattern = ["git","push"]', '\tprefix_rule(pattern = ["git","push"]'),
    ('["git","push"]', '["git\\","push"]'),
    ('pattern = ["git"', 'pattern = ["git"'),
    ('prefix_rule(pattern = ["git","push"]', 'prefix_rule(\nprefix_rule(pattern = ["git","push"]'),
])
def test_codex_parses_the_project_rules_and_refuses_gh(tmp_path, old, new):
    rules = copy_rules(tmp_path)
    assert env_check.codex_refuses_gh(rules) is True
    text = rules.read_text(encoding="utf-8")
    assert old in text
    rules.write_text(text.replace(old, new, 1), encoding="utf-8")
    assert env_check.codex_refuses_gh(rules) is False


def test_gate_copy_manifest_detects_drift(tmp_path):
    import hashlib
    gates = tmp_path / "bin"
    gates.mkdir()
    (gates / "example.py").write_bytes(b"pass\n")
    manifest = {"schema_version": 1, "python": "synthetic-python",
                "files": [{"path": "example.py", "source_blob": "a" * 40,
                           "sha256": hashlib.sha256(b"pass\n").hexdigest()}]}
    (gates / "gates-manifest.json").write_text(json.dumps(manifest))
    env = {"LSS_DEPLOY_GATE_HOME": str(tmp_path / "bin")}
    assert env_check.check(tmp_path, env)["checks"]["gate_manifest"] == "PASS"
    (gates / "example.py").write_text("changed\n")
    assert env_check.check(tmp_path, env)["checks"]["gate_manifest"] == "FAIL"


@pytest.mark.parametrize(("new", "old", "expected"), [
    ("new", None, "new"),
    (None, "old", "old"),
    ("same", "same", "same"),
    ("", "old", "old"),
    ("", "", None),
])
def test_gate_home_resolves_environment_names(tmp_path, new, old, expected):
    env = {}
    if new is not None:
        env["DEVENV_DEPLOY_GATE_HOME"] = str(tmp_path / new) if new else ""
    if old is not None:
        env["LSS_DEPLOY_GATE_HOME"] = str(tmp_path / old) if old else ""
    default = env_check.GATE_HOME if os.name == "nt" else None
    assert env_check.gate_home(env) == (tmp_path / expected if expected else default)


@pytest.mark.parametrize("name", ["PRIVATE_ROOT", "DEPLOY_GATE_HOME"])
def test_environment_status_refuses_conflicting_locations(name, tmp_path, monkeypatch):
    env = {"DEVENV_" + name: str(tmp_path / "new"), "LSS_" + name: str(tmp_path / "old")}
    monkeypatch.setattr(env_check, "gate_home_owner", lambda *a: pytest.fail("checked gate ownership"))
    monkeypatch.setattr(whatsnext, "command", lambda *a: pytest.fail("ran a command"))
    assert env_check.check(tmp_path, env)["status"] == "FAIL"
    with pytest.raises(env_check.devenv_vars.ConflictError) as error:
        whatsnext.snapshot(tmp_path, env)
    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize(("script", "command", "name"), [
    ("ci.py", "classify", "CI_REPO"),
    ("ci.py", "fetch-review", "GITHUB_REPOSITORY"),
    ("product_checks.py", "list", "CI_REPO"),
])
def test_ci_entry_points_report_conflicting_locations(script, command, name, tmp_path):
    new, old = "example-owner/new", "example-owner/old"
    env = dict(os.environ, GITHUB_EVENT_PATH=str(tmp_path / "absent.json"))
    env.update({"DEVENV_" + name: new, "LSS_" + name: old})
    result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "scripts" / script), command],
                            env=env, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and not result.stdout
    assert "DEVENV_" + name in result.stderr and "LSS_" + name in result.stderr
    assert new not in result.stderr and old not in result.stderr


@pytest.mark.parametrize("schema_version", [1, 2])
def test_installed_manifest_checks_all_files_and_substituted_cmd(tmp_path, monkeypatch, schema_version):
    import hashlib
    folder = tmp_path / "bin"
    folder.mkdir()
    # The renamed entry point carries the new marker; one from before the rename the former one.
    sources = {"example.py": b"pass\n", "lss-gh.cmd": b'@"__LSS_GATE_PYTHON__" -I -B gate.py\r\n',
               "gated-gh.cmd": b'@"__DEVENV_GATE_PYTHON__" -I -B gate.py\r\n'}
    python = "synthetic-python.exe"
    files = []
    for name, raw in sources.items():
        installed = raw.replace(b"__LSS_GATE_PYTHON__", python.encode()).replace(
            b"__DEVENV_GATE_PYTHON__", python.encode())
        (folder / name).write_bytes(installed)
        files.append({"path": name, "source_blob": "a" * 40, "sha256": hashlib.sha256(installed).hexdigest()})
    manifest = {"schema_version": schema_version, "source_commit": "b" * 40, "python": python, "files": files}
    (folder / "gates-manifest.json").write_text(json.dumps(manifest), encoding="utf-8-sig")
    def runner(args, **kwargs):
        name = args[-1].removeprefix("origin/main:gates/")
        return SimpleNamespace(stdout=sources.get(name, b""))
    monkeypatch.setattr(env_check.subprocess, "run", runner)
    env = {"LSS_DEPLOY_GATE_HOME": str(tmp_path / "bin")}
    result = env_check.check(tmp_path, env)["checks"]
    assert result["gate_manifest"] == result["gate_main_hashes"] == "PASS"
    (folder / "lss-gh.cmd").write_bytes(b"changed")
    assert env_check.check(tmp_path, env)["checks"]["gate_manifest"] == "FAIL"
    (folder / "lss-gh.cmd").unlink()
    assert env_check.check(tmp_path, env)["checks"]["gate_manifest"] == "FAIL"


def test_whatsnext_offline_resume_is_headings_only(tmp_path, monkeypatch):
    progress = tmp_path / "env-build/PROGRESS.md"
    progress.parent.mkdir()
    progress.write_text("# Resume\nprivate prose must stay private\n## Older\nold prose\n")
    calls = []
    def command(root, args):
        calls.append(args)
        if args[:3] == ["git", "worktree", "list"]:
            return "worktree " + str(tmp_path) + "\nHEAD " + "a" * 40 + "\nbranch refs/heads/synthetic\n"
        return "" if "status" in args else "synthetic\n"
    monkeypatch.setattr(whatsnext, "command", command)
    result = whatsnext.snapshot(tmp_path, {"LSS_PRIVATE_ROOT": str(tmp_path)})
    assert result["resume"]["status"] == "PRESENT"
    assert "private prose" not in json.dumps(result)
    assert all(args[0] == "git" for args in calls)
    assert result["github"]["status"] == "DISABLED"
    assert result["worktrees"][0]["dirty"] is False


def test_gh_requires_flag_and_executable(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(whatsnext.shutil, "which", lambda name: None)
    monkeypatch.setattr(whatsnext, "command", lambda root, args: calls.append(args))
    assert whatsnext.snapshot(tmp_path, {}, github=True)["github"]["status"] == "UNKNOWN"
    assert all(args[0] != "gh" for args in calls)


def test_form_requires_risk_field_for_c():
    body = "\n".join("## " + f + "\nEvidence" for f in
                     ("Checked", "Not checked", "Rollback", "Implementation engines"))
    assert not ci.form_errors(body, "B")
    assert ci.form_errors(body, "C")
    assert not ci.form_errors(body + "\n## Review\nRisk analysis", "C")


@pytest.mark.parametrize("field", ["Checked", "Not checked", "Rollback", "Implementation engines", "Review"])
@pytest.mark.parametrize("content", ["", "\n  \n", "### Nested heading\n", "#\n",
                                   "  ### Nested heading\n", "Next heading\n---\n"])
def test_form_rejects_heading_only_sections(field, content):
    fields = ["Checked", "Not checked", "Rollback", "Implementation engines", "Review"]
    body = "\n".join("## " + f + "\n" + (content if f == field else "Evidence") for f in fields)
    assert "Missing PR field: " + field in ci.form_errors(body, "C")


def test_pr_event_reads_shell_characters_as_literal_text(tmp_path, monkeypatch):
    from gates.public_guard import Reporter

    shell_text = " 'single quotes' \"double quotes\" $(echo dollar) `echo backtick`;\nsecond line "
    base, head = "a" * 40, "b" * 40
    pr = {
        "title": "Title" + shell_text,
        "body": "Body" + shell_text,
        "base": {"sha": base},
        "head": {"sha": head, "ref": "Branch" + shell_text},
    }
    event = {"pull_request": pr}
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setattr(sys, "argv", ["ci.py", "public-metadata"])

    received_events = []
    received_metadata = []

    def record_event(value, _root):
        received_events.append(value)
        return {"bootstrap": False, "base_sha": base, "head_sha": head}

    monkeypatch.setattr(ci, "classify_event", record_event)
    monkeypatch.setattr(ci, "git", lambda *_: b"")
    monkeypatch.setattr(Reporter, "text", lambda _, path, value: received_metadata.append((path, value)))

    assert ci.main() == 0
    assert received_events == [event]
    assert received_metadata == [("<pr-title>", pr["title"]), ("<pr-body>", pr["body"])]


def test_workflow_run_steps_do_not_interpolate_pr_text():
    import yaml

    expressions = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
    property_index = re.compile(r"\[\s*'(\w+)'\s*\]")
    pr_text = re.compile(
        r"\bgithub\s*\.\s*(?:head_ref|event\s*\.\s*pull_request\s*\.\s*"
        r"(?:title|body|head\s*\.\s*ref))\b",
        re.IGNORECASE,
    )
    workflows = sorted((ROOT / ".github/workflows").glob("*.yml"))
    assert workflows
    for path in workflows:
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in workflow["jobs"].items():
            for step_number, step in enumerate(job.get("steps", []), start=1):
                for expression in expressions.findall(step.get("run", "")):
                    dotted = property_index.sub(r".\1", expression)
                    assert not pr_text.search(dotted), (path.name, job_name, step_number, expression)


def test_pr_deciding_scripts_use_trusted_checkout():
    import yaml
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert workflow["env"]["LSS_CI_REPO"] == "${{ github.workspace }}"
    count = 0
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            run = step.get("run", "")
            if re.search(r"\bscripts/(?:ci|change_class|review_gate)\.py\b", run):
                count += 1
                assert step.get("working-directory") == "_trusted"
                checkouts = [s for s in job["steps"] if s.get("with", {}).get("path") == "_trusted"]
                assert len(checkouts) == 1
                checkout = checkouts[0]
                assert checkout["uses"] == "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
                assert checkout["with"]["ref"] == "${{ github.event.pull_request.base.sha || github.sha }}"
                assert checkout["with"]["persist-credentials"] is False
                assert checkout["with"]["fetch-depth"] == 0
                head_checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")
                                     and s.get("with", {}).get("path") != "_trusted")
                assert job["steps"].index(head_checkout) < job["steps"].index(checkout)
    assert count >= 5


def test_actions_are_pinned_before_first_push():
    """Every action is pinned to a full commit; an all-zero placeholder fails."""
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    uses = __import__("re").findall(r"uses:\s*(\S+)", workflow)
    assert uses
    for action in uses:
        owner, sha = action.rsplit("@", 1)
        assert owner in ("actions/checkout", "actions/setup-python")
        assert __import__("re").fullmatch("[0-9a-f]{40}", sha)
        assert sha != "0" * 40, "ACTION_SHA_PLACEHOLDER: owner must pin verified action commits before first push"
    assert "ACTION_SHA_PLACEHOLDER" not in workflow


def test_workflow_contract():
    # PyYAML is available in the supplied venv; runtime tools do not require it.
    import yaml
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    assert jobs["result"]["if"] == "always()"
    assert set(jobs["result"]["needs"]) == set(jobs) - {"result"}
    runs = {job: [step.get("run") for step in jobs[job]["steps"]]
            for job in ("test-linux", "test-windows", "test-worker")}
    assert "python scripts/product_checks.py run --job windows" in runs["test-windows"]
    assert "python scripts/product_checks.py run --job worker" in runs["test-worker"]
    from scripts import product_checks
    product = {job: {" ".join(step["argv"]) for step in steps} for job, steps in product_checks.load(ROOT).items()}
    assert {"npm ci", "npm test", "npm run build", "cargo test --workspace --locked --no-fail-fast",
            "cargo clippy --workspace --all-targets --locked -- -D warnings"} <= product["windows"]
    assert "python -m pip install .[test]" in product["worker"]
    assert "python -B -m pytest -q -p no:cacheprovider tests/gates tests/test_dev_state_root.py tests/test_s1_ci.py tests/test_product_checks.py" in runs["test-linux"]
    raw = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "secrets." not in raw and "pull_request_target" not in raw
    assert "persist-credentials: true" not in raw



def test_rest_pagination_and_thread_truncation_fail_closed():
    api = ci.GitHub("synthetic/repo", "synthetic")
    calls = []
    def request(route, payload=None):
        calls.append(route)
        return [None] * 100 if route.endswith("&page=1") else [None]
    api.request = request
    assert len(api.pages("pulls/1/reviews")) == 101
    assert len(calls) == 2
    def truncated(route, payload):
        return {"data": {"repository": {"pullRequest": {"reviewThreads": {
            "nodes": [{"isResolved": True, "comments": {"nodes": [], "pageInfo": {"hasNextPage": True}}}],
            "pageInfo": {"hasNextPage": False}}}}}}
    api.request = truncated
    with pytest.raises(ValueError, match="truncated"):
        api.threads(1)


def test_collector_transforms_raw_api_json(review, monkeypatch):
    pr, policy, _ = review
    receipt = {**pr["reviews"][0]["receipt"], "review_id": 123}
    current = {"head": {"sha": pr["head_sha"]}, "base": {"sha": pr["base_sha"]},
               "draft": False, "body": "## Implementation engines\nclaude\n"}
    raw_review = {"id": 123, "user": {"login": policy["bot"]["login"], "node_id": policy["bot"]["id"], "type": "Bot"},
                  "performed_via_github_app": {"id": 123}, "state": "COMMENTED",
                  "body": "Review complete: no findings", "commit_id": pr["head_sha"]}
    class FakeAPI:
        repo = "synthetic/repo"
        def request(self, route):
            return current
        def pages(self, route):
            return ([{"author_association": "OWNER", "body": "```lss-review-receipt\n" + json.dumps(receipt) + "\n```"}]
                    if "comments" in route else [raw_review])
        def threads(self, number):
            return []
    monkeypatch.setattr(ci, "git", lambda *args: (ROOT / change_class.POLICY).read_bytes())
    monkeypatch.setattr(ci, "diff_state", lambda *args: {"class": "A"})
    expected = {k: pr[k] for k in ("head_sha", "base_sha", "diff_digest")}
    actual = ci.collect_review(FakeAPI(), 1, expected)
    assert not verify(actual, policy)
    raw_review["performed_via_github_app"] = None
    assert verify(ci.collect_review(FakeAPI(), 1, expected), policy)
    current["base"]["sha"] = "f" * 40
    with pytest.raises(ValueError, match="changed"):
        ci.collect_review(FakeAPI(), 1, expected)


def _collect_with_comments(review, monkeypatch, bodies):
    pr, policy, _ = review
    record = {**pr["reviews"][0]["receipt"], "engine": "claude", "complete": True,
              "summary": "Independent synthetic review", "findings_p0p1": 0, "unresolved_p0p1": 0}
    policy["mode"] = "local-records"
    pr["implementation_engines"] = ["codex"]

    class API:
        repo = "synthetic/repo"
        def request(self, route):
            return {"head": {"sha": pr["head_sha"]}, "base": {"sha": pr["base_sha"]},
                    "draft": False, "body": "## Implementation engines\ncodex\n"}
        def pages(self, route):
            if "comments" in route:
                return [{"author_association": "OWNER", "body": b.format(json.dumps(record))} for b in bodies]
            return []
        def threads(self, number):
            return []
    monkeypatch.setattr(ci, "git", lambda *args: (ROOT / change_class.POLICY).read_bytes())
    monkeypatch.setattr(ci, "diff_state", lambda *args: {"class": "A"})
    expected = {k: pr[k] for k in ("head_sha", "base_sha", "diff_digest")}
    return ci.collect_review(API(), 1, expected), record, policy


def _fence(tag, text="{}"):
    return "```" + tag + "\n" + text + "\n```"


@pytest.mark.parametrize("tag", ["lss-review-record", "dev-review-record"])
def test_either_record_tag_is_read_identically(review, monkeypatch, tag):
    collected, record, policy = _collect_with_comments(review, monkeypatch, [_fence(tag)])
    assert collected["independent_records"] == [record]
    assert verify(collected, policy) == []


def test_mixed_record_tags_behave_like_two_records_of_one_tag(review, monkeypatch):
    mixed, _, _ = _collect_with_comments(review, monkeypatch, [
        _fence("lss-review-record"), _fence("dev-review-record")])
    same, _, _ = _collect_with_comments(review, monkeypatch, [
        _fence("lss-review-record"), _fence("lss-review-record")])
    assert mixed["independent_records"] == same["independent_records"]
    assert len(mixed["independent_records"]) == 2


def test_unrelated_fence_tag_is_ignored(review, monkeypatch):
    collected, _, _ = _collect_with_comments(review, monkeypatch, [_fence("other-review-record")])
    assert collected["independent_records"] == []
    assert ci.embedded_records(_fence("dev-review-receipt", '{"a": 1}'), ci.RECEIPT_TAGS) == [{"a": 1}]
    assert ci.embedded_records(_fence("xdev-review-record", '{"a": 1}'), ci.RECORD_TAGS) == []


@pytest.mark.parametrize("mode,implementation,reviewer", [
    ("bot", "codex", "claude"),
    ("local-records", "codex", "claude"),
    ("local-records", "claude", "codex"),
])
def test_wrapper_record_collects_and_passes_review_gate(review, monkeypatch, mode, implementation, reviewer):
    from gates import gated_gh
    pr, policy, _ = review
    policy["mode"] = mode
    pr["implementation_engines"] = [implementation]
    receipt = {**pr["reviews"][0]["receipt"], "review_id": 123}
    record = {**pr["reviews"][0]["receipt"], "engine": reviewer, "complete": True,
              "summary": "Independent synthetic review", "findings_p0p1": 0, "unresolved_p0p1": 0}
    posted = gated_gh.format_review_record(record, pr["head_sha"])
    assert posted.startswith("```dev-review-record\n")
    class API:
        repo = "synthetic/repo"
        association = "OWNER"
        def request(self, route):
            return {"head": {"sha": pr["head_sha"]}, "base": {"sha": pr["base_sha"]},
                    "draft": False, "body": "## Implementation engines\n" + implementation + "\n"}
        def pages(self, route):
            if "comments" in route:
                return [{"author_association": self.association, "body": posted},
                        {"author_association": self.association,
                         "body": "```lss-review-receipt\n" + json.dumps(receipt) + "\n```"}]
            if mode == "local-records":
                return []
            return [{"id": 123, "user": {"login": policy["bot"]["login"], "node_id": policy["bot"]["id"], "type": "Bot"},
                     "performed_via_github_app": {"id": 123}, "state": "COMMENTED",
                     "body": "Review complete: no findings", "commit_id": pr["head_sha"]}]
        def threads(self, number):
            return []
    monkeypatch.setattr(ci, "git", lambda *args: (ROOT / change_class.POLICY).read_bytes())
    monkeypatch.setattr(ci, "diff_state", lambda *args: {"class": "A"})
    expected = {k: pr[k] for k in ("head_sha", "base_sha", "diff_digest")}
    collected = ci.collect_review(API(), 1, expected)
    assert collected["independent_records"] == [record]
    assert verify(collected, policy) == []
    # Anyone may comment on a public pull request; only the owner and collaborators can post a record.
    API.association = "NONE"
    outsider = ci.collect_review(API(), 1, expected)
    assert outsider["independent_records"] == []
    if mode == "local-records":
        assert verify(outsider, policy)


def test_whatsnext_runs_as_an_isolated_script(tmp_path):
    import subprocess, sys
    proc = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "scripts/whatsnext.py")],
                          cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert proc.returncode in (0, 1), proc.stderr
    assert "Traceback" not in proc.stderr


@pytest.mark.parametrize("tag", ["lss-review-record", "dev-review-record", "lss-review-receipt", "dev-review-receipt"])
@pytest.mark.parametrize("wrap", [
    lambda block: "Example:\n````markdown\n" + block + "\n````",
    lambda block: "\n".join("> " + line for line in block.split("\n")),
    lambda block: "\n".join("    " + line for line in block.split("\n")),
    lambda block: "~~~\n" + block + "\n~~~",
])
def test_examples_inside_other_blocks_are_not_records(tag, wrap):
    block = _fence(tag, '{"a": 1}')
    tags = ci.RECORD_TAGS if tag.endswith("record") else ci.RECEIPT_TAGS
    assert ci.embedded_records(wrap(block), tags) == []
    assert ci.embedded_records(wrap(block) + "\n\n" + block, tags) == []
    assert ci.embedded_records(block, tags) == [{"a": 1}]


@pytest.mark.parametrize("body", [
    "Note:\n- item\n  ```dev-review-record\n  {\"a\": 1}\n  ```",
    "<!--\n```dev-review-record\n{\"a\": 1}\n```\n-->",
    "```dev-review-record\n{\"a\": 1}\n```\ntrailing text",
    "```dev-review-record\n{\"a\": 1}\n```\n\n```dev-review-record\n{\"a\": 1}\n```",
    "```dev-review-record\n{\"a\": 1}\n```\u00a0",
    "```dev-review-record \n{\"a\": 1}\n```",
    "    ```dev-review-record\n    {\"a\": 1}\n```",
    "\t```dev-review-record\n{\"a\": 1}\n```",
    "  ```dev-review-record\n{\"a\": 1}\n```",
    " \n```dev-review-record\n{\"a\": 1}\n```",
])
def test_only_a_comment_that_is_exactly_one_record_counts(body):
    assert ci.embedded_records(body, ci.RECORD_TAGS) == []


def test_a_record_comment_with_surrounding_blank_lines_is_read():
    assert ci.embedded_records("\n```dev-review-record\n{\"a\": 1}\n```\n", ci.RECORD_TAGS) == [{"a": 1}]


def test_an_unclosed_fence_is_not_a_record():
    assert ci.embedded_records("```dev-review-record\n{\"a\": 1}", ci.RECORD_TAGS) == []


def test_a_record_with_windows_line_ends_is_read():
    assert ci.embedded_records("```dev-review-record\r\n{\"a\": 1}\r\n```", ci.RECORD_TAGS) == [{"a": 1}]


def test_both_github_entry_points_run_the_renamed_gate():
    gates = Path(__file__).resolve().parents[1] / "gates"
    new = (gates / "gated-gh.cmd").read_bytes()
    assert new == (gates / "lss-gh.cmd").read_bytes()
    assert b'"%~dp0gated_gh.py"' in new and b"__DEVENV_GATE_PYTHON__" in new
