from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import storage_sweep, whatsnext


def test_reports_only_list_paths_and_reject_unrelated_folders(tmp_path):
    root = tmp_path / "reports"
    folder = root / "20261201-090000"
    second = root / "20261201-090000-001"
    outside = tmp_path / "20261201-090000"
    for path in (folder, second, outside, root / ".pending-123"):
        path.mkdir(parents=True, exist_ok=True)
    (folder / "note.txt").write_text("owner-only text", encoding="utf-8")
    result = whatsnext.unread_reports(root)
    assert result == {"unread_count": 2, "unread_folders": [str(folder), str(second)]}
    with pytest.raises(ValueError):
        whatsnext.mark_report_read(root, outside)
    assert whatsnext.mark_report_read(root, folder.name) == folder
    assert whatsnext.mark_report_read(root, folder) == folder
    assert whatsnext.unread_reports(root)["unread_folders"] == [str(second)]
    assert not (outside / "read.marker").exists()
    assert whatsnext.reports_root({"AN_REPORTS_DIR": str(root)}) == root


def sweep_rows(root, *, apply=False):
    return {row["path"]: row for row in storage_sweep.inventory(
        root=root, now=2_000_000_000, apply=apply)}


def make_output(root, relative, *, owned=False):
    output = root / relative
    output.mkdir(parents=True)
    data = output / "data"
    data.write_bytes(b"1234")
    marker = output / storage_sweep.OWNER_MARKER
    if owned:
        marker.write_bytes(storage_sweep.ownership_record(output))
    for path in (*output.iterdir(), output):
        os.utime(path, (1_900_000_000, 1_900_000_000))
    return output


def test_sweep_only_deletes_expired_owned_output(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_sweep, "registered_worktrees", set)
    old = make_output(tmp_path, "temp/pytest-owned-old", owned=True)
    recent = make_output(tmp_path, "temp/pytest-owned-recent", owned=True)
    os.utime(recent, (2_000_000_000, 2_000_000_000))
    copied = make_output(tmp_path, "temp/pytest-owned-copied")
    shutil.copyfile(old / storage_sweep.OWNER_MARKER, copied / storage_sweep.OWNER_MARKER)
    unowned = [
        copied,
        make_output(tmp_path, "temp/pytest-owned-unmarked"),
        make_output(tmp_path, "temp/pytest-of-example"),
        make_output(tmp_path, "cargo-target/debug/incremental/old"),
        make_output(tmp_path, "env-build/retired-worktrees/wt-example"),
    ]
    assert sweep_rows(tmp_path)[str(old)]["status"] == "would_delete"
    assert old.exists()
    rows = sweep_rows(tmp_path, apply=True)
    assert rows[str(old)]["status"] == "deleted"
    assert not old.exists()
    for folder in [recent, *unowned]:
        assert rows[str(folder)]["status"] == "kept"
        assert folder.is_dir()


@pytest.mark.parametrize("git_marker", ["file", "directory"])
def test_sweep_keeps_owned_output_with_nested_git_metadata(tmp_path, monkeypatch, git_marker):
    monkeypatch.setattr(storage_sweep, "registered_worktrees", set)
    candidate = make_output(tmp_path, "temp/pytest-owned-example", owned=True)
    marker = candidate / "nested/.git"
    marker.parent.mkdir()
    if git_marker == "file":
        marker.touch()
    else:
        marker.mkdir()
    assert sweep_rows(tmp_path, apply=True)[str(candidate)]["status"] == "kept"
    assert marker.exists()


def test_sweep_keeps_registered_worktree_and_parent(tmp_path, monkeypatch):
    direct = make_output(tmp_path, "temp/pytest-owned-direct", owned=True)
    parent = make_output(tmp_path, "temp/pytest-owned-parent", owned=True)
    nested = parent / "nested"
    nested.mkdir()
    common = tmp_path / "main checkout/.git"

    def read_git(command, **kwargs):
        args = command[3:]
        if args == ["rev-parse", "--path-format=absolute", "--git-common-dir"]:
            return SimpleNamespace(stdout=os.fsencode(common) + b"\n")
        assert args == ["--git-dir", str(common), "worktree", "list", "--porcelain", "-z"]
        return SimpleNamespace(stdout=b"".join(
            b"worktree " + os.fsencode(path) + b"\0HEAD 1234\0\0" for path in (direct, nested)
        ))

    monkeypatch.setattr(storage_sweep.subprocess, "run", read_git)
    rows = sweep_rows(tmp_path, apply=True)
    assert rows[str(direct)]["status"] == rows[str(parent)]["status"] == "kept"
    assert direct.is_dir() and nested.is_dir()


def test_pytest_generator_blocks_cleanup_and_marks_its_output(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_sweep, "registered_worktrees", set)
    old = make_output(tmp_path, "temp/pytest-owned-old", owned=True)

    def run(command, **kwargs):
        assert sweep_rows(tmp_path, apply=True)[str(old)]["status"] == "active"
        Path(command[-1]).mkdir()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(storage_sweep.subprocess, "run", run)
    assert storage_sweep.run_pytest(tmp_path, ["test_sample.py"]) == 0
    assert old.is_dir()
    output, = (path for path in old.parent.glob("pytest-owned-*") if path != old)
    assert storage_sweep.owned_output(old.parent, output)
    assert sweep_rows(tmp_path, apply=True)[str(old)]["status"] == "deleted"


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
def test_sweep_rechecks_parent_after_junction_swap(tmp_path, monkeypatch):
    import _winapi

    monkeypatch.setattr(storage_sweep, "registered_worktrees", set)
    original = make_output(tmp_path, "temp/pytest-owned-example", owned=True)
    outside = make_output(tmp_path, "outside/pytest-owned-example", owned=True)
    lock = storage_sweep.storage_lock

    @contextmanager
    def swap(parent):
        parent.rename(tmp_path / "original")
        _winapi.CreateJunction(str(outside.parent), str(parent))
        with lock(parent) as acquired:
            yield acquired

    monkeypatch.setattr(storage_sweep, "storage_lock", swap)
    assert sweep_rows(tmp_path, apply=True)[str(original)]["status"] == "error"
    assert (tmp_path / "original" / original.name / "data").is_file()
    assert (outside / "data").is_file()


def test_unread_reports_distinguishes_empty_from_unavailable(tmp_path):
    assert whatsnext.unread_reports(tmp_path / "missing")["unread_count"] == 0
    assert whatsnext.unread_reports(None)["status"] == "UNKNOWN"
    invalid = tmp_path / "file"
    invalid.touch()
    assert whatsnext.unread_reports(invalid)["status"] == "UNKNOWN"


def test_volume_warning_order_and_threshold(monkeypatch):
    c_drive, d_drive = "C:" + "/", chr(68) + ":/"
    free = {c_drive: 29 * 10**9, d_drive: 50 * 10**9}
    monkeypatch.setattr(storage_sweep.shutil, "disk_usage", lambda path: SimpleNamespace(free=free[path]))
    volumes, warnings = storage_sweep.space()
    assert list(volumes) == ["C", "D"]
    assert len(warnings) == 1 and warnings[0].startswith("C:")


def test_deploy_retention_preserves_previous_live_workers_models_and_link_target(tmp_path):
    shell = shutil.which("powershell") if os.name == "nt" else None
    if not shell:
        pytest.skip("requires Windows PowerShell")
    root = tmp_path / "deploy"
    env = dict(os.environ, TEST_DEPLOY=str(root),
               TEST_RETENTION=str(Path(__file__).resolve().parents[1] / "scripts/deploy_retention.ps1"))
    script = r'''
$env:AN_STATE_DIR = Join-Path $env:TEST_DEPLOY 'test-state'
$ErrorActionPreference = 'Stop'
. $env:TEST_RETENTION
$root = $env:TEST_DEPLOY
function Read-WorkerOverride {}
function Get-DeploymentProcesses {
    [pscustomobject]@{ Name = 'audio-next.exe'; ExecutablePath = (Join-Path $root 'releases\3333333\audio-next.exe'); CommandLine = '' }
}
$external = Join-Path (Split-Path $root) 'external'
New-Item -ItemType Directory -Force -Path $external | Out-Null
Set-Content -LiteralPath (Join-Path $external 'retain') -Value 'untouched'
foreach ($name in @('1111111', '2222222', '3333333', '4444444')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $root "releases\$name") | Out-Null
}
New-Item -ItemType Junction -Path (Join-Path $root 'releases\4444444\link') -Target $external | Out-Null
foreach ($name in @('worker-111111111111', 'worker-222222222222', 'worker-333333333333', 'worker-444444444444')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $root "runtime\$name") | Out-Null
}
New-Item -ItemType Directory -Force -Path (Join-Path $root 'models') | Out-Null
Set-Content -LiteralPath (Join-Path $root 'runtime\current.txt') -Value 'worker-111111111111'
Set-Content -LiteralPath (Join-Path $root 'releases\2222222\worker-runtime.txt') -Value 'worker-222222222222'
Set-Content -LiteralPath (Join-Path $root 'releases\3333333\worker-runtime.txt') -Value 'worker-333333333333'
Remove-OldDeployment $root '1111111' '2222222' 2
'''
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", script],
                            env=env, capture_output=True, timeout=30,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert b"Keeping active release" in result.stdout
    assert {path.name for path in (root / "releases").iterdir()} == {"1111111", "2222222", "3333333"}
    assert {path.name for path in (root / "runtime").iterdir()} == {
        "current.txt", "worker-111111111111", "worker-222222222222", "worker-333333333333",
    }
    assert (root / "models").is_dir()
    assert (tmp_path / "external" / "retain").read_text().strip() == "untouched"


@pytest.mark.parametrize(("source", "reason"), [
    ("Process", None),
    ("User", None),
    ("Machine", None),
    ("catalogue", None),
    ("default-catalogue", None),
    ("external", b"outside runtime"),
    ("external-catalogue", b"outside runtime"),
    ("unreadable-scope", b"Could not read AN_WORKER_PYTHON in User scope"),
    ("unreadable-catalogue", b"Could not read the worker setting from the application catalogue"),
])
def test_deploy_retention_checks_worker_overrides(tmp_path, source, reason):
    shell = shutil.which("powershell") if os.name == "nt" else None
    if not shell:
        pytest.skip("requires Windows PowerShell")
    root = tmp_path / "deployment with spaces"
    (root / "releases/1111111").mkdir(parents=True)
    runtime = root / "runtime"
    configured, unused = (runtime / f"worker-{digit * 12}" for digit in "12")
    configured.mkdir(parents=True)
    unused.mkdir()
    worker = configured / "python.exe"
    worker.touch()
    external = runtime.with_name("runtime-other") / "python.exe"
    appdata = tmp_path / "appdata"
    state = appdata / "local.audio-next" if source == "default-catalogue" else tmp_path / "state"
    if source.endswith("catalogue"):
        state.mkdir(parents=True)
        database = state / "catalogue.sqlite3"
        if source == "unreadable-catalogue":
            database.write_bytes(b"not a database")
        else:
            db = sqlite3.connect(database)
            try:
                with db:
                    db.execute("CREATE TABLE setting (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                    db.execute("INSERT INTO setting VALUES (?, ?)", (
                        "AN_WORKER_PYTHON", str(external if source == "external-catalogue" else worker),
                    ))
            finally:
                db.close()
    env = dict(os.environ, TEST_DEPLOY=str(root), TEST_SOURCE=source, TEST_WORKER=str(worker),
               TEST_RETENTION=str(Path(__file__).resolve().parents[1] / "scripts/deploy_retention.ps1"),
               AN_STATE_DIR="" if source == "default-catalogue" else str(state), APPDATA=str(appdata))
    env.pop("AN_WORKER_PYTHON", None)
    if source == "Process":
        env["AN_WORKER_PYTHON"] = str(worker)
    if source == "external":
        env["AN_WORKER_PYTHON"] = str(external)
    script = r"""
$ErrorActionPreference = 'Stop'
. $env:TEST_RETENTION
function Get-DeploymentProcesses {}
function Read-WorkerOverride([EnvironmentVariableTarget]$scope) {
    if ($scope -eq 'Process') {
        [Environment]::GetEnvironmentVariable('AN_WORKER_PYTHON', $scope)
    } elseif ($scope -eq $env:TEST_SOURCE) {
        $env:TEST_WORKER
    } elseif ($scope -eq 'User' -and $env:TEST_SOURCE -eq 'unreadable-scope') {
        throw 'Test read failure'
    }
}
Remove-OldDeployment $env:TEST_DEPLOY '1111111' '' 1
"""
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", script],
                            env=env, capture_output=True, timeout=30,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert worker.is_file()
    if reason is None:
        assert not unused.exists(), result.stdout.decode(errors="replace")
    else:
        assert unused.is_dir()
        assert reason in result.stdout


def test_inventory_does_not_follow_links(tmp_path):
    external = tmp_path / "outside"
    external.mkdir()
    (external / "untouched").write_bytes(b"outside")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    link = scratch / "link"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(external), str(link))
    else:
        link.symlink_to(external, target_is_directory=True)
    entries = {row["path"]: row for row in storage_sweep.inventory(root=tmp_path)}
    assert entries[str(link)]["contains_link"]
    assert entries[str(link)]["bytes"] == 0
    assert entries[str(link)]["status"] == "kept"
    assert whatsnext.unread_reports(link)["status"] == "UNKNOWN"


def test_deployment_has_separate_normal_and_diagnostic_shortcuts():
    script = Path(__file__).resolve().parents[1] / "scripts/deploy_local.ps1"
    source = script.read_text(encoding="utf-8-sig")
    suffix = "\u958b\u767a\u7248"
    diagnostic = "\u30fb\u8a3a\u65ad"
    assert f"({suffix}).lnk" in source
    assert f"({suffix}{diagnostic}).lnk" in source
    assert "Arguments = '--diagnostic'" in source


def test_whatsnext_prints_space_warnings_first_and_marks_with_the_cli(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "20261201-090000"
    folder.mkdir()
    (folder / "note.txt").write_text("do not print this", encoding="utf-8")
    monkeypatch.setenv("AN_REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(whatsnext, "inventory", lambda: iter(()))
    monkeypatch.setattr(whatsnext, "space", lambda: ({"C": {"free_bytes": 1}}, ["C: low"]))
    monkeypatch.setattr(whatsnext, "snapshot", lambda repo, github: {})
    monkeypatch.setattr(sys, "argv", ["whatsnext.py"])
    whatsnext.main()
    output = capsys.readouterr().out
    assert output.startswith('{"storage_warnings": ["C: low"]')
    assert json.loads(output)["reports"]["unread_count"] == 1
    assert "do not print this" not in output

    monkeypatch.setattr(sys, "argv", ["whatsnext.py", "--mark-report-read", str(folder)])
    whatsnext.main()
    assert json.loads(capsys.readouterr().out) == {"marked_read": str(folder)}
    assert (folder / "read.marker").is_file()
