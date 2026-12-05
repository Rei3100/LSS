import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from scripts import idle_local_ai as subject
from scripts import land_local_patches as land

TEST = "def test_add():\n    from scripts.adder import add\n    assert add(2, 3) == 5\n"


def dev_job():
    return {"id": "dev-adder", "kind": "multi-file-change", "engine": "strata", "model": "coder",
            "input": {"prompt": "Write add(a, b) in scripts/adder.py.", "files": []},
            "outputs": ["scripts/adder.py"], "support": {"tests/test_adder.py": TEST},
            "land": {"title": "Add the adder", "tests": ["tests/test_adder.py"]},
            "check": {"argv": ["{python}", "-m", "pytest", "-q", "tests/test_adder.py"]}}


def test_development_jobs_carry_support_files_and_landing():
    subject.validate(dev_job())
    for change in ({"support": {"scripts/adder.py": "x"}}, {"support": {"../x.py": "x"}},
                   {"support": {"tests/t.py": 1}}, {"support": {"tests/t.py": "x" * (subject.SUPPORT_BYTES + 1)}},
                   {"land": {"title": "", "tests": ["tests/t.py"]}}, {"land": {"title": "T", "tests": []}},
                   {"land": {"title": "T", "tests": ["tests/t.py"], "extra": 1}}):
        with pytest.raises(ValueError):
            subject.validate(dict(dev_job(), **change))


def test_support_files_reach_the_copy_and_the_model_as_read_only(tmp_path):
    messages = subject.copy_inputs(dev_job(), tmp_path, subject.ROOT)
    assert (tmp_path / "copy" / "tests" / "test_adder.py").read_text(encoding="utf-8") == TEST
    content = json.loads(messages[1]["content"])
    assert content["inputs"] == [{"file": "tests/test_adder.py", "text": TEST, "read_only": True}]
    assert content["outputs"] == ["scripts/adder.py"]


def test_a_kept_change_becomes_a_branch_with_its_tests_and_a_pr_body(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is required")
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "keep.py").write_text("x = 1\n", encoding="utf-8")
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "base"]):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    work = tmp_path / "work"
    work.mkdir()
    job = dev_job()
    subject.copy_inputs(job, work, repo)
    adder = "def add(a, b):\n    return a + b\n"
    subject.write_candidate(work, job["outputs"], json.dumps({"files": {"scripts/adder.py": adder}}))
    state = tmp_path / "state"
    kept = dict(job, trial="dev-adder-1")
    record = {"model": "coder@1", "seconds": 42.0, "patch": (work / "candidate.patch").read_text(encoding="utf-8")}
    owner = SimpleNamespace(queue=SimpleNamespace(path=state / "queue.json"), log=lambda *a, **k: None)
    subject.Runner._keep_for_landing(owner, kept, record)
    assert [entry["status"] for entry in land.entries(state)] == ["waiting"]

    tree = tmp_path / "wt"
    entry = land.prepare(state, "dev-adder", tree, "HEAD", root=repo)
    assert entry["branch"] == "claude/local-dev-adder" and entry["status"] == "prepared"
    assert (tree / "scripts" / "adder.py").read_text(encoding="utf-8") == adder
    assert (tree / "tests" / "test_adder.py").read_text(encoding="utf-8") == TEST
    page = (state / land.LANDING / "dev-adder.body.md").read_text(encoding="utf-8")
    for heading in ("## Checked", "## Not checked", "## Rollback", "## Implementation engines\nclaude", "## Review"):
        assert heading in page
    with pytest.raises(SystemExit, match="prepared"):
        land.prepare(state, "dev-adder", tmp_path / "again", "HEAD", root=repo)
