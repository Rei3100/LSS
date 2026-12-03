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


def git_in(path, *args):
    return subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "-C", str(path), *args],
        capture_output=True, check=True, timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    ).stdout


@pytest.fixture
def retirement_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setattr(storage_sweep, "running_processes", list)
    monkeypatch.setattr(storage_sweep, "worktree_paths_in_use", lambda path, *, env: False)

    command = storage_sweep.retirement_command

    def local_command(args, **kwargs):
        assert args[0] != "gh", "GitHub must be faked or disabled"
        return command(args, **kwargs)

    monkeypatch.setattr(storage_sweep, "retirement_command", local_command)
    repo, worktree = tmp_path / "primary", tmp_path / "topic checkout"
    repo.mkdir()
    git_in(repo, "init", "-b", "main")
    (repo / ".gitignore").write_text("target/\n.state/\n*.log\n", encoding="utf-8")
    git_in(repo, "add", ".gitignore")
    git_in(repo, "commit", "-m", "Initial commit")
    git_in(repo, "worktree", "add", "-b", "topic", str(worktree))
    return repo, worktree


def commit_topic(worktree):
    (worktree / "topic.txt").write_text("topic change", encoding="utf-8")
    git_in(worktree, "add", "topic.txt")
    git_in(worktree, "commit", "-m", "Topic change")
    return git_in(worktree, "rev-parse", "HEAD").decode().strip()


def test_retire_fast_forwarded_worktree_keeps_branch(retirement_repo, monkeypatch):
    repo, worktree = retirement_repo
    head = commit_topic(worktree)
    git_in(repo, "merge", "--ff-only", "topic")
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        monkeypatch.setenv(name, str(worktree / "invalid"))
    result = storage_sweep.retire_worktree(worktree, repo=repo, github=True)
    assert result["status"] == "archived", result
    assert result.pop("bytes") > 0
    archive = Path(result.pop("archive_path"))
    assert result == {"path": str(worktree), "status": "archived", "branch": "topic", "head": head}
    assert archive.parent == worktree.parent / ".retired"
    assert archive.name.startswith(f"{worktree.name}-") and archive.name.endswith("Z")
    assert (archive / "topic.txt").read_text(encoding="utf-8") == "topic change"
    assert not worktree.exists()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name)
    listing = git_in(repo, "worktree", "list", "--porcelain", "-z")
    assert storage_sweep.worktree_registration(archive, listing) == (("topic", head), None)
    assert storage_sweep.worktree_registration(worktree, listing) == (None, None)
    assert git_in(archive, "status", "--porcelain") == b""
    assert git_in(repo, "rev-parse", "refs/heads/topic").decode().strip() == head


@pytest.mark.parametrize("filename", ["untracked.txt", ".gitignore"])
def test_retire_keeps_dirty_worktree(retirement_repo, filename):
    repo, worktree = retirement_repo
    changed = worktree / filename
    changed.write_text("keep this", encoding="utf-8")
    assert storage_sweep.retire_worktree(worktree, repo=repo, github=True) == {
        "path": str(worktree), "status": "kept", "reason": "dirty",
    }
    assert changed.read_text(encoding="utf-8") == "keep this"


def test_retire_keeps_unmerged_branch_offline(retirement_repo):
    repo, worktree = retirement_repo
    commit_topic(worktree)
    assert storage_sweep.retire_worktree(worktree, repo=repo) == {
        "path": str(worktree), "status": "kept", "reason": "not_merged_or_unchecked",
    }
    assert worktree.is_dir()


@pytest.mark.parametrize("response", ["match", "different_head", "empty", "multiple", "unavailable"])
def test_retire_checks_exact_squash_merge_head(retirement_repo, monkeypatch, response):
    repo, worktree = retirement_repo
    head = commit_topic(worktree)
    git_in(repo, "merge", "--squash", "topic")
    git_in(repo, "commit", "-m", "Squash merge")
    if response == "different_head":
        (worktree / "topic.txt").write_text("after merge", encoding="utf-8")
        git_in(worktree, "commit", "-am", "After merge")
    command = storage_sweep.retirement_command
    github_calls = []

    def fake_gh(args, **kwargs):
        if args[0] != "gh":
            return command(args, **kwargs)
        assert args == ["gh", "pr", "list", "--state", "merged", "--head", "topic",
                        "--json", "number,headRefOid,headRefName", "--limit", "5"]
        assert kwargs["cwd"] == repo
        github_calls.append(args)
        pull = {"number": 1, "headRefOid": head, "headRefName": "topic"}
        if response == "unavailable":
            raise subprocess.TimeoutExpired(args, 30)
        pulls = [] if response == "empty" else [pull]
        if response == "multiple":
            pulls.append({**pull, "number": 2})
        return SimpleNamespace(stdout=json.dumps(pulls).encode())

    monkeypatch.setattr(storage_sweep, "retirement_command", fake_gh)
    assert storage_sweep.retire_worktree(worktree, repo=repo)["reason"] == "not_merged_or_unchecked"
    assert not github_calls
    result = storage_sweep.retire_worktree(worktree, repo=repo, github=True)
    assert len(github_calls) == 1
    if response == "match":
        assert result["status"] == "archived" and result["head"] == head
        assert not worktree.exists()
    else:
        assert result["reason"] == "not_merged_or_unchecked"
        assert worktree.exists()


@pytest.mark.parametrize("relative", ["target/output", ".state/output", "private.log"])
def test_retire_only_archives_regenerable_ignored_content(retirement_repo, relative):
    repo, worktree = retirement_repo
    ignored = worktree / relative
    ignored.parent.mkdir(exist_ok=True)
    ignored.write_text("ignored", encoding="utf-8")
    result = storage_sweep.retire_worktree(worktree, repo=repo)
    if relative.startswith("target/"):
        assert result["status"] == "archived"
        assert not worktree.exists()
        assert (Path(result["archive_path"]) / relative).read_text(encoding="utf-8") == "ignored"
    else:
        assert result["reason"] == "ignored_content"
        assert result["items"] == [".state/" if "/" in relative else relative]
        assert ignored.read_text(encoding="utf-8") == "ignored"


def test_retire_keeps_bare_repository_in_ignored_output(retirement_repo):
    repo, worktree = retirement_repo
    backup = worktree / "target" / "backup.git"
    backup.mkdir(parents=True)
    git_in(backup, "init", "--bare")

    result = storage_sweep.retire_worktree(worktree, repo=repo)

    assert (result["status"], result.get("reason")) == ("kept", "contains_nested_git")
    assert git_in(backup, "rev-parse", "--is-bare-repository").strip() == b"true"


def test_retire_keeps_ignored_file_created_after_first_checks(retirement_repo, monkeypatch):
    repo, worktree = retirement_repo
    original_listing = git_in(repo, "worktree", "list", "--porcelain")
    late_file = worktree / "private.log"
    probes = []

    def write_after_first_checks(path, *, env):
        probes.append(path)
        late_file.write_text("keep this", encoding="utf-8")
        return False

    monkeypatch.setattr(storage_sweep, "worktree_paths_in_use", write_after_first_checks)
    result = storage_sweep.retire_worktree(worktree, repo=repo)

    assert (result["status"], result.get("reason")) == ("kept", "ignored_content")
    assert probes == [worktree]
    assert result["items"] == ["private.log"]
    assert late_file.read_text(encoding="utf-8") == "keep this"
    assert git_in(repo, "worktree", "list", "--porcelain") == original_listing
    assert git_in(worktree, "status", "--porcelain") == b""


def test_retire_keeps_worktree_with_link(retirement_repo):
    repo, worktree = retirement_repo
    outside = repo.parent / "outside"
    outside.mkdir()
    data = outside / "data.txt"
    data.write_bytes(b"outside")
    target = worktree / "target"
    target.mkdir()
    link = target / "link"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(link))
    else:
        os.symlink(outside, link, target_is_directory=True)
    assert storage_sweep.retire_worktree(worktree, repo=repo)["reason"] == "contains_link"
    assert link.is_dir()
    assert data.read_bytes() == b"outside"


@pytest.mark.parametrize("field", ["ExecutablePath", "CommandLine", None])
def test_retire_checks_processes(retirement_repo, monkeypatch, field):
    repo, worktree = retirement_repo

    def processes():
        if field is None:
            raise OSError("process list unavailable")
        row = {"ProcessId": os.getpid() + 1, "ExecutablePath": None, "CommandLine": None}
        row[field] = f'"{str(worktree).upper()}"'
        return [row]

    monkeypatch.setattr(storage_sweep, "running_processes", processes)
    result = storage_sweep.retire_worktree(worktree, repo=repo)
    assert result["reason"] == ("in_use" if field else "process_list_unavailable")
    assert worktree.is_dir()


@pytest.mark.parametrize("case", ["detached", "locked", "main_worktree", "unregistered", "current_directory"])
def test_retire_only_accepts_removable_registrations(retirement_repo, monkeypatch, case):
    repo, worktree = retirement_repo
    path = worktree
    if case == "detached":
        git_in(worktree, "checkout", "--detach")
    elif case == "locked":
        git_in(repo, "worktree", "lock", str(worktree))
    elif case == "main_worktree":
        path = repo
    elif case == "unregistered":
        path = repo.parent / "unregistered"
        path.mkdir()
    elif case == "current_directory":
        child = worktree / "target"
        child.mkdir()
        monkeypatch.chdir(child)
    result = storage_sweep.retire_worktree(path, repo=repo)
    assert result["status"] == "kept" and result["reason"] == "not_registered"
    assert result.get("detail") == (None if case == "unregistered" else case)
    assert path.is_dir()


def test_retire_check_keeps_checkout_and_ignores_own_command_line(retirement_repo, monkeypatch):
    repo, worktree = retirement_repo
    monkeypatch.setattr(storage_sweep, "running_processes", lambda: [
        {"ProcessId": os.getpid(), "ExecutablePath": None, "CommandLine": f"--retire-worktree {worktree}"},
    ])
    result = storage_sweep.retire_worktree(worktree, repo=repo, check=True)
    assert result["status"] == "would_archive" and result["bytes"] > 0
    assert worktree.is_dir()
    assert b"refs/heads/topic" in git_in(repo, "worktree", "list", "--porcelain")


@pytest.mark.parametrize("fail", [False, True])
def test_retire_cli_failed_move_keeps_checkout_and_registration(retirement_repo, monkeypatch, capsys, fail):
    repo, worktree = retirement_repo
    original_listing = git_in(repo, "worktree", "list", "--porcelain")
    monkeypatch.setattr(storage_sweep, "__file__", str(repo / "scripts/storage_sweep.py"))
    command = storage_sweep.retirement_command

    def run(args, **kwargs):
        assert all(action not in args for action in ("remove", "repair"))
        if args[3:5] == ["worktree", "move"]:
            assert fail
            assert args[:-1] == ["git", "-C", str(repo), "worktree", "move", str(worktree)]
            assert Path(args[-1]).parent == worktree.parent / ".retired"
            assert worktree.is_dir() and not Path(args[-1]).exists()
            raise subprocess.CalledProcessError(1, args, stderr=b"fatal: move refused\nDetails\n")
        return command(args, **kwargs)

    monkeypatch.setattr(storage_sweep, "retirement_command", run)
    args = ["--retire-worktree", str(worktree), "--retire-worktree", str(repo)]
    assert storage_sweep.main(args if fail else [*args, "--check"]) == 0
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    if fail:
        assert first == {"path": str(worktree), "status": "kept", "reason": "archive_move_failed",
                         "detail": "fatal: move refused"}
    else:
        assert first["status"] == "would_archive"
    assert second["reason"] == "not_registered"
    assert worktree.is_dir()
    assert (worktree / ".gitignore").read_text(encoding="utf-8") == "target/\n.state/\n*.log\n"
    assert git_in(repo, "worktree", "list", "--porcelain") == original_listing


def archive_worktree(repo, worktree):
    result = storage_sweep.retire_worktree(worktree, repo=repo)
    assert result["status"] == "archived", result
    return Path(result["archive_path"])


def age_archive(monkeypatch, archive, *, days):
    record = json.loads(storage_sweep.archive_receipt(archive).read_text(encoding="utf-8"))
    now = record["archived_at_ns"] + days * 86_400 * 10**9
    monkeypatch.setattr(storage_sweep.time, "time_ns", lambda: now)
    return now


def test_purge_cli_removes_only_archives_older_than_policy(retirement_repo, monkeypatch, capsys):
    repo, worktree = retirement_repo
    old = archive_worktree(repo, worktree)
    git_in(repo, "worktree", "add", "-b", "recent", str(worktree))
    recent = archive_worktree(repo, worktree)
    git_in(repo, "worktree", "add", "-b", "active", str(worktree))
    monkeypatch.setitem(storage_sweep.POLICY, "retired_worktree_days", 2)
    age_archive(monkeypatch, old, days=2)
    assert storage_sweep.purge_retired_worktree(old, repo=repo)["reason"] == "archive_too_recent"
    now = age_archive(monkeypatch, old, days=2) + 1
    monkeypatch.setattr(storage_sweep.time, "time_ns", lambda: now)
    monkeypatch.setattr(storage_sweep, "__file__", str(repo / "scripts/storage_sweep.py"))
    args = [arg for path in (old, recent, worktree) for arg in ("--purge-retired-worktree", str(path))]

    assert storage_sweep.main([*args, "--check"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0]["status"] == "would_remove" and old.is_dir()
    assert storage_sweep.main(args) == 0
    old_row, recent_row, active_row = map(json.loads, capsys.readouterr().out.splitlines())
    assert old_row["status"] == "removed" and not old.exists()
    assert recent_row["reason"] == "archive_too_recent" and recent.is_dir()
    assert active_row["reason"] == "not_archived" and worktree.is_dir()
    assert not storage_sweep.archive_receipt(old).exists()
    assert git_in(repo, "branch", "--list", "topic").strip() == b"topic"


@pytest.mark.parametrize("change", ["added_backdated", "newer_mtime", "late_addition"])
def test_purge_keeps_changed_archive(retirement_repo, monkeypatch, change):
    repo, worktree = retirement_repo
    (worktree / "target").mkdir()
    archive = archive_worktree(repo, worktree)
    now = age_archive(monkeypatch, archive, days=8)
    output = archive / "target" / "new.bin"

    def add_backdated_file():
        parent = output.parent.stat()
        output.write_bytes(b"keep")
        os.utime(output, ns=(parent.st_atime_ns, parent.st_mtime_ns))
        os.utime(output.parent, ns=(parent.st_atime_ns, parent.st_mtime_ns))

    if change == "added_backdated":
        add_backdated_file()
    elif change == "newer_mtime":
        os.utime(archive, ns=(now, now))
    else:
        def write_during_use_check(path, *, env):
            assert path == archive
            add_backdated_file()
            return False

        monkeypatch.setattr(storage_sweep, "worktree_paths_in_use", write_during_use_check)

    result = storage_sweep.purge_retired_worktree(archive, repo=repo)

    assert result == {"path": str(archive), "status": "kept", "reason": "archive_changed"}
    assert archive.is_dir()
    if change != "newer_mtime":
        assert output.read_bytes() == b"keep"


def test_purge_reports_partial_failure_without_repair(retirement_repo, monkeypatch, capsys):
    repo, worktree = retirement_repo
    archive = archive_worktree(repo, worktree)
    age_archive(monkeypatch, archive, days=8)
    command = storage_sweep.retirement_command

    def fail_during_removal(args, **kwargs):
        assert "repair" not in args
        if "remove" in args:
            assert args[-3:] == ["worktree", "remove", str(archive)]
            (archive / ".gitignore").unlink()
            (archive / ".git").unlink()
            git_in(repo, "worktree", "prune", "--expire=now")
            raise subprocess.CalledProcessError(1, args, stderr=b"fatal: could not remove worktree\n")
        return command(args, **kwargs)

    monkeypatch.setattr(storage_sweep, "retirement_command", fail_during_removal)
    monkeypatch.setattr(storage_sweep, "__file__", str(repo / "scripts/storage_sweep.py"))
    assert storage_sweep.main(["--purge-retired-worktree", str(archive)]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "path": str(archive), "status": "error", "remaining_path": str(archive),
        "error": "fatal: could not remove worktree",
    }
    assert archive.is_dir() and not (archive / ".git").exists()
    assert b"refs/heads/topic" not in git_in(repo, "worktree", "list", "--porcelain")


@pytest.mark.parametrize("args", [
    ["--apply", "--retire-worktree", "tree"],
    ["--retire-worktree", "tree", "--run-pytest"],
    ["--run-pytest", "--retire-worktree", "tree"],
    ["--retire-worktree", "tree", "--purge-retired-worktree", "archive"],
    ["--apply", "--purge-retired-worktree", "archive"],
    ["--run-pytest", "--purge-retired-worktree", "archive"],
])
def test_retire_cli_rejects_conflicting_modes(args):
    with pytest.raises(SystemExit) as error:
        storage_sweep.main(args)
    assert error.value.code == 2
