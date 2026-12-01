import json
import os
from pathlib import Path
import shutil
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


def test_sweep_only_deletes_expired_allowlisted_directories(tmp_path, monkeypatch):
    now = 2_000_000_000
    incremental = tmp_path / "cargo-target/debug/incremental"
    worktree = tmp_path / "env-build/wt-kept"
    old = incremental / "old"
    recent = incremental / "recent"
    retired = tmp_path / "env-build/retired-worktrees/wt-regenerable"
    registered = retired.with_name("wt-registered")
    registered.mkdir(parents=True)
    (registered / ".git").touch()
    for folder in (old, recent, worktree, retired):
        folder.mkdir(parents=True)
        content = folder / "data"
        content.write_bytes(b"1234")
        for path in (folder, content):
            stamp = now - (31 if folder == retired else 15 if folder != recent else 2) * 86400
            os.utime(path, (stamp, stamp))
    monkeypatch.setattr(storage_sweep, "running_tools", lambda: [])
    dry = {row["path"]: row for row in storage_sweep.inventory(root=tmp_path, now=now)}
    assert dry[str(old)]["status"] == "would_delete"
    assert dry[str(old)]["bytes"] == 4
    assert dry[str(retired)]["status"] == "would_delete"
    assert dry[str(registered)]["status"] == "kept"
    assert dry[str(old)]["age_days"] == 15
    assert dry[str(recent)]["status"] == dry[str(worktree)]["status"] == "kept"
    assert old.is_dir()
    monkeypatch.setattr(storage_sweep, "running_tools", lambda: ["cargo.exe"])
    live = {row["path"]: row for row in storage_sweep.inventory(root=tmp_path, now=now, apply=True)}
    assert live[str(old)]["status"] == "active"
    assert old.is_dir()
    monkeypatch.setattr(storage_sweep, "running_tools", lambda: [])
    applied = {row["path"]: row for row in storage_sweep.inventory(root=tmp_path, now=now, apply=True)}
    assert applied[str(old)]["status"] == "deleted"
    assert not old.exists() and recent.exists() and worktree.exists()
    assert not retired.exists() and registered.exists()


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
$ErrorActionPreference = 'Stop'
. $env:TEST_RETENTION
$root = $env:TEST_DEPLOY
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
                            env=env, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert b"Keeping active release" in result.stdout
    assert {path.name for path in (root / "releases").iterdir()} == {"1111111", "2222222", "3333333"}
    assert {path.name for path in (root / "runtime").iterdir()} == {
        "current.txt", "worker-111111111111", "worker-222222222222", "worker-333333333333",
    }
    assert (root / "models").is_dir()
    assert (tmp_path / "external" / "retain").read_text().strip() == "untouched"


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
