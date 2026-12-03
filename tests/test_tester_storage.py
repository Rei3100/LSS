from contextlib import contextmanager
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


def sweep_rows(root, *, apply=False):
    return {row["path"]: row for row in storage_sweep.inventory(
        root=root, now=2_000_000_000, apply=apply)}


@pytest.mark.parametrize(("apply", "headless"), [(False, False), (True, False), (True, True)])
def test_sweep_cli_records_rows_and_summary(tmp_path, monkeypatch, capsys, apply, headless):
    monkeypatch.setenv("DEVENV_DEV_STATE", str(tmp_path))
    monkeypatch.delenv("LSS_DEV_STATE", raising=False)
    status = "error" if apply else "would_delete"
    rows = [{"path": "first", "status": "kept"}, {"path": "second", "status": status}]

    def inventory(*, apply):
        assert apply == (status == "error")
        yield from rows

    monkeypatch.setattr(storage_sweep, "inventory", inventory)
    with monkeypatch.context() as streams:
        if headless:
            streams.setattr(sys, "stdout", None)
            streams.setattr(sys, "stderr", None)
        assert storage_sweep.main(["--apply"] if apply else []) == int(apply)

    mode = "apply" if apply else "check"
    record, = (tmp_path / storage_sweep.RUN_RECORD_DIR).iterdir()
    assert storage_sweep.RUN_RECORD_NAME.fullmatch(record.name)[1] == mode
    assert [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()] == [
        *rows, {"type": "summary", "mode": mode, "counts": {"kept": 1, status: 1}, "exit_code": int(apply)},
    ]
    stdout = capsys.readouterr().out.splitlines()
    assert stdout == ([] if headless else [json.dumps(row) for row in rows])


def test_sweep_cli_records_exception_after_inventory_row(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVENV_DEV_STATE", str(tmp_path))
    monkeypatch.delenv("LSS_DEV_STATE", raising=False)

    def inventory(*, apply):
        yield {"path": "first", "status": "kept"}
        raise ValueError("Expected an absolute storage root")

    monkeypatch.setattr(storage_sweep, "inventory", inventory)
    assert storage_sweep.main(["--apply"]) == 1
    record, = storage_sweep.sweep_run_records(tmp_path)
    assert [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()] == [
        {"path": "first", "status": "kept"},
        {"status": "error", "error": "ValueError: Expected an absolute storage root"},
        {"type": "summary", "mode": "apply", "counts": {"kept": 1, "error": 1}, "exit_code": 1},
    ]


def test_sweep_cli_retains_newest_30_run_records_only(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVENV_DEV_STATE", str(tmp_path))
    monkeypatch.delenv("LSS_DEV_STATE", raising=False)
    monkeypatch.setattr(storage_sweep, "inventory", lambda **kwargs: iter(()))
    directory = tmp_path / storage_sweep.RUN_RECORD_DIR
    directory.mkdir()
    old_records = [directory / f"20200101T0000{second:02}.000000Z-apply-{'a' * 32}.jsonl" for second in range(31)]
    for record in old_records:
        record.touch()
    unrelated = directory / "storage-report.jsonl"
    unrelated.write_text("keep this", encoding="utf-8")
    matching_directory = directory / f"20190101T000000.000000Z-check-{'b' * 32}.jsonl"
    matching_directory.mkdir()

    assert storage_sweep.main([]) == 0
    current, *remaining = storage_sweep.sweep_run_records(tmp_path)
    assert current in storage_sweep.sweep_run_records(tmp_path, mode="check")
    assert remaining == list(reversed(old_records[2:]))
    assert unrelated.read_text(encoding="utf-8") == "keep this"
    assert matching_directory.is_dir()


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


@pytest.mark.parametrize("swap", [None, "restore", "occupied"])
def test_sweep_checks_renamed_identity_before_deleting(tmp_path, monkeypatch, swap):
    monkeypatch.setattr(storage_sweep, "registered_worktrees", set)
    original = make_output(tmp_path, "temp/pytest-owned-example", owned=True)
    record = storage_sweep.ownership_record(original)
    replacement = make_output(tmp_path, "replacement")
    shutil.copy2(original / storage_sweep.OWNER_MARKER, replacement / storage_sweep.OWNER_MARKER)
    os.utime(replacement, (1_900_000_000, 1_900_000_000))
    assert storage_sweep.measure(replacement) == storage_sweep.measure(original)
    rename, rmtree = Path.rename, shutil.rmtree
    renamed_paths, deleted = [], []

    def rename_candidate(source, destination):
        if source in renamed_paths:
            assert destination == original
            return rename(source, destination)
        assert source == original
        assert destination.parent == original.parent and destination != original
        with storage_sweep.storage_lock(original.parent) as acquired:
            assert not acquired
        if swap:
            rename(original, tmp_path / "original")
            rename(replacement, original)
        renamed_paths.append(destination)
        result = rename(source, destination)
        if swap == "occupied":
            original.mkdir()
            (original / "new").touch()
        return result

    def delete_candidate(path):
        assert renamed_paths == [path]
        assert not original.exists()
        assert storage_sweep.ownership_record(path) == record
        with storage_sweep.storage_lock(original.parent) as acquired:
            assert not acquired
        deleted.append(path)
        rmtree(path)

    monkeypatch.setattr(Path, "rename", rename_candidate)
    monkeypatch.setattr(shutil, "rmtree", delete_candidate)
    row = sweep_rows(tmp_path, apply=True)[str(original)]
    renamed, = renamed_paths
    if swap:
        assert row["status"] == "error"
        assert not deleted
        assert (tmp_path / "original" / "data").is_file()
        if swap == "occupied":
            assert row["renamed_path"] == str(renamed)
            assert (renamed / "data").is_file()
            assert (original / "new").is_file()
        else:
            assert "renamed_path" not in row
            assert "restored" in row["error"]
            assert (original / "data").is_file()
            assert not renamed.exists()
    else:
        assert row["status"] == "deleted" and deleted == [renamed]
        assert not renamed.exists()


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


def test_whatsnext_prints_space_warnings_first_and_marks_with_the_cli(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "20261201-090000"
    folder.mkdir()
    (folder / "note.txt").write_text("do not print this", encoding="utf-8")
    monkeypatch.setenv("AN_REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(whatsnext, "storage_report", lambda *args, **kwargs: {
        "storage_warnings": ["C: low"], "volumes": {"C": {"free_bytes": 1}}, "storage_leftovers": []})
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


def test_reports_location_comes_from_the_product_file(tmp_path):
    product = tmp_path / "product.json"
    product.write_text('{"testerReports": {"environment": "X_REPORTS", "localAppData": "x/reports"}}', encoding="utf-8")
    assert whatsnext.reports_root({"X_REPORTS": str(tmp_path)}, product) == tmp_path
    assert whatsnext.reports_root({"LOCALAPPDATA": str(tmp_path)}, product) == tmp_path / "x" / "reports"
    product.write_text('{"displayName": "other"}', encoding="utf-8")
    assert whatsnext.reports_root({"LOCALAPPDATA": str(tmp_path)}, product) is None


def test_product_file_matches_where_the_application_saves_reports():
    root = Path(__file__).resolve().parents[1]
    reports = json.loads((root / "product.json").read_text(encoding="utf-8"))["testerReports"]
    source = (root / "apps/desktop/src-tauri/src/diagnostics.rs").read_text(encoding="utf-8")
    assert f'env::var_os("{reports["environment"]}")' in source
    assert f'.join("{reports["localAppData"]}")' in source
