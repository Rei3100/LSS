import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import storage_sweep


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo, worktree = tmp_path / "primary", tmp_path / "topic checkout"
    repo.mkdir()
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: ../primary/.git/worktrees/topic\n", encoding="utf-8")
    gitdir = repo / ".git" / "worktrees" / "topic"
    gitdir.mkdir(parents=True)
    (gitdir / "gitdir").write_bytes(os.fsencode(worktree / ".git") + b"\n")
    head = b"a" * 40
    listing = (b"worktree " + os.fsencode(repo) + b"\0HEAD " + head + b"\0branch refs/heads/main\0\0"
               b"worktree " + os.fsencode(worktree) + b"\0HEAD " + head + b"\0branch refs/heads/topic\0\0")
    mutations = []
    command = storage_sweep.retirement_command

    def fake_git(args, **kwargs):
        if args[0] != "git":
            return command(args, **kwargs)
        if any(action in args for action in ("move", "remove", "repair")):
            mutations.append(args)
            pytest.fail("An ineligible worktree must stay in place")
        outputs = {"worktree": listing, "status": b"", "merge-base": b"", "ls-files": b"target/\0.cache/\0",
                   "rev-parse": os.fsencode(gitdir) + b"\n"}
        if args[3] == "config":
            return SimpleNamespace(stdout=b"", returncode=1)
        if args[3:5] == ["rev-parse", "--show-toplevel"]:
            return SimpleNamespace(stdout=os.fsencode(args[2]) + b"\n", returncode=0)
        output = b"" if args[3:5] == ["ls-files", "-v"] else outputs[args[3]]
        return SimpleNamespace(stdout=output, returncode=0)

    monkeypatch.setattr(storage_sweep, "retirement_command", fake_git)
    monkeypatch.setattr(storage_sweep, "running_processes", list)
    return repo, worktree, mutations


@pytest.mark.parametrize("relative, directory", [("target/nested/.git", True), (".cache/nested/.git", False)])
def test_retire_keeps_nested_git_in_regenerable_output(checkout, relative, directory):
    repo, worktree, mutations = checkout
    marker = worktree / relative
    marker.parent.mkdir(parents=True)
    if directory:
        marker.mkdir()
    else:
        marker.write_text("gitdir: elsewhere\n", encoding="utf-8")

    result = storage_sweep.retire_worktree(worktree, repo=repo)

    assert (result["status"], result.get("reason")) == ("kept", "contains_nested_git")
    assert marker.exists() and not mutations


@pytest.mark.skipif(os.name != "nt", reason="Windows process path inspection")
@pytest.mark.parametrize("kind", ["cwd", "open_directory", "open_file", "open_named_stream"])
def test_retire_keeps_worktree_with_live_process_path(checkout, kind):
    repo, worktree, mutations = checkout
    output = worktree / "target"
    output.mkdir()
    data = output / "output.bin"
    data.write_bytes(b"keep")
    source = "import sys; print('ready', flush=True); sys.stdin.read()"
    args = [sys.executable, "-c", source]
    cwd = output
    if kind != "cwd":
        # Allow delete sharing, so a check for sharing violations alone would miss it.
        args[2] = """
import ctypes
from ctypes import wintypes
import sys

create_file = ctypes.WinDLL('kernel32', use_last_error=True).CreateFileW
create_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
create_file.restype = wintypes.HANDLE
handle = create_file(sys.argv[1], 0, 7, None, 3, 0x02000000, None)
if handle == ctypes.c_void_p(-1).value:
    raise ctypes.WinError(ctypes.get_last_error())
print('ready', flush=True)
sys.stdin.read()
"""
        cwd = repo.parent
        relative = str((output if kind == "open_directory" else data).relative_to(cwd))
        if kind == "open_named_stream":
            relative += ":metadata"
            (cwd / relative).write_bytes(b"keep stream")
        args.append(relative)
    with subprocess.Popen(args, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW) as child:
        try:
            assert child.stdout.readline().strip() == b"ready", child.communicate(timeout=5)[1]
            result = storage_sweep.retire_worktree(worktree, repo=repo)
            assert (result["status"], result.get("reason")) == ("kept", "in_use")
            assert data.read_bytes() == b"keep" and not mutations
        finally:
            child.communicate(timeout=5)

    result = storage_sweep.retire_worktree(worktree, repo=repo, check=True)
    assert result["status"] == "would_archive"


def test_retire_keeps_worktree_when_path_probe_times_out(checkout, monkeypatch):
    repo, worktree, mutations = checkout
    command = storage_sweep.retirement_command

    def timeout(args, **kwargs):
        if args[0] != "git":
            raise subprocess.TimeoutExpired(args, 30)
        return command(args, **kwargs)

    monkeypatch.setattr(storage_sweep, "retirement_command", timeout)
    result = storage_sweep.retire_worktree(worktree, repo=repo)

    assert (result["status"], result.get("reason")) == ("kept", "process_paths_unavailable")
    assert worktree.exists() and not mutations
