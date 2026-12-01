"""Tracked git hooks (scripts/githooks): the English-subject rule."""
from __future__ import annotations

import importlib.util
import sys
import shutil
import subprocess
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1] / "scripts" / "githooks"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HOOKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


commit_msg = _load("commit_msg")

JA_STOP = "ストップゲート"  # katakana
JA_BODY = "本文は日本語"
JA_TITLE = "日本語の件名"
JA_NAME = "ソラト"
JA_FIX = "修正"


@pytest.mark.parametrize("message,bad", [
    ("Add stop gate\n\nbody", False),
    (f"Add stop gate\n\n{JA_BODY}", False),
    (JA_STOP, True),
    (f"Add gate for {JA_STOP}", True),
    (f"Fix title match for `{JA_NAME}` titles", False),
    (f'Name the target "{JA_NAME}" in the fixture', False),
    (f"Name '{JA_NAME}' and then {JA_FIX}", True),
    ("# comment first\nFix thing", False),
    (f"# comment first\n{JA_FIX}", True),
    ("", False),
])
def test_commit_message_subject_rule(message, bad):
    assert bool(commit_msg.violation(message)) is bad


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh (Git for Windows)")
def test_shell_wrapper_runs_commit_msg(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_GUARD_PYTHON", sys.executable)
    ok, bad = tmp_path / "ok.txt", tmp_path / "bad.txt"
    ok.write_text("Fine subject\n", encoding="utf-8")
    bad.write_text(JA_TITLE + "\n", encoding="utf-8")
    hook = HOOKS / "commit-msg"
    repo = HOOKS.parents[1]

    def run(f):
        return subprocess.run(["sh", str(hook), str(f)], cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace")

    assert run(ok).returncode == 0
    assert run(bad).returncode == 1
