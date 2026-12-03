"""whatsnext storage report: free-space floors, leftover places, time limits; it never deletes."""
import json
import os
from pathlib import Path
import subprocess
from threading import Event
from types import SimpleNamespace

import pytest

from scripts import machine_config, whatsnext

POLICY = Path(whatsnext.__file__).with_name("storage_policy.json")


def files_under(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def usage(free):
    def read(drive):
        letter = drive.removesuffix(":/")
        if drive == letter or letter not in free:
            raise OSError("no drive")
        return SimpleNamespace(free=free[letter])
    return read


def test_free_space_warns_below_floor_and_drops_null():
    volumes, warnings = whatsnext.free_space({"C": 30, "D": 50, "E": None, "F": 1},
                                             usage({"C": 10 * 10**9, "D": 60 * 10**9}))
    assert volumes == {"C": {"free_bytes": 10 * 10**9, "free_floor_gb": 30},
                       "D": {"free_bytes": 60 * 10**9, "free_floor_gb": 50},
                       "F": {"free_bytes": "UNKNOWN", "free_floor_gb": 1}}
    assert warnings == ["C: free space 10.0 GB is below 30 GB"]
    with pytest.raises(ValueError):
        whatsnext.free_space({"C:/x": 1}, usage({}))


def section(places, **extra):
    return {"whatsnext_storage": {"free_floor_gb": {}, "time_limit_seconds": 5,
                                  "total_time_limit_seconds": 20, "places": places, **extra}}


def test_places_are_measured_listed_and_left_in_place(tmp_path):
    work = tmp_path / "work"
    (work / "cargo-target" / "debug").mkdir(parents=True)
    (work / "cargo-target" / "debug" / "a.bin").write_bytes(b"x" * 100)
    (work / "cargo-target" / "b.bin").write_bytes(b"x" * 20)
    (work / "temp" / "pytest-1").mkdir(parents=True)
    (work / "temp" / "pytest-1" / "f").write_bytes(b"x" * 7)
    (work / "temp" / "other").mkdir()
    accepted = tmp_path / "acceptance"
    (accepted / "copy-1").mkdir(parents=True)
    (accepted / "copy-1" / "app.exe").write_bytes(b"x" * 3)
    before = files_under(tmp_path)
    places = {
        "cargo_target": {"kind": "size", "root_env": "WORK_ROOT", "path": "cargo-target"},
        "pytest_temp": {"kind": "entries", "root_env": "WORK_ROOT", "path": "temp", "pattern": "pytest-.*"},
        "acceptance": {"kind": "entries", "path": str(accepted)},
        "missing": {"kind": "size", "root_env": "WORK_ROOT", "path": "nothing-here"},
        "unset": {"kind": "size", "root_env": "C_WORK_ROOT", "path": "x"},
        "dropped": None,
        "broken": {"kind": "other", "path": "x"},
    }
    report = whatsnext.storage_report(section(places), {"DEVENV_WORK_ROOT": str(work)}, repo=tmp_path)
    rows = {row["name"]: row for row in report["storage_leftovers"]}
    assert rows["cargo_target"]["bytes"] == 120 and rows["cargo_target"]["status"] == "PRESENT"
    assert rows["pytest_temp"]["entries"] == [{"path": str(work / "temp" / "pytest-1"), "bytes": 7}]
    assert rows["acceptance"]["entries"] == [{"path": str(accepted / "copy-1"), "bytes": 3}]
    assert rows["missing"]["status"] == "ABSENT"
    assert rows["unset"]["status"] == "UNKNOWN" and "C_WORK_ROOT" in rows["unset"]["reason"]
    assert rows["broken"]["status"] == "UNKNOWN"
    assert "dropped" not in rows
    assert files_under(tmp_path) == before


def test_relative_place_cannot_leave_its_root(tmp_path):
    report = whatsnext.storage_report(section({"up": {"kind": "size", "root_env": "WORK_ROOT", "path": "../x"}}),
                                      {"DEVENV_WORK_ROOT": str(tmp_path)}, repo=tmp_path)
    assert report["storage_leftovers"][0]["status"] == "UNKNOWN"


def test_size_over_the_time_limit_is_unknown(tmp_path):
    for index in range(3):
        (tmp_path / "big" / str(index)).mkdir(parents=True)
    ticks = iter(range(0, 1000, 10))
    report = whatsnext.storage_report(section({"big": {"kind": "size", "path": str(tmp_path / "big")}}),
                                      {}, repo=tmp_path, clock=lambda: next(ticks))
    row = report["storage_leftovers"][0]
    assert row["bytes"] == "UNKNOWN" and row["reason"] == "time limit exceeded"


def test_storage_report_returns_while_size_read_is_blocked(tmp_path, monkeypatch):
    entered, release, finished = Event(), Event(), Event()

    def blocked(*args):
        entered.set()
        release.wait(3)
        finished.set()

    monkeypatch.setattr(whatsnext, "tree_size", blocked)
    config = section({"slow": {"kind": "size", "path": str(tmp_path)}}, time_limit_seconds=0.1)
    try:
        [row] = whatsnext.storage_report(config)["storage_leftovers"]
        assert entered.is_set()
        assert not finished.is_set()
        assert row["bytes"] == "UNKNOWN" and row["reason"] == "time limit exceeded"
    finally:
        release.set()


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                   creationflags=whatsnext.NO_WINDOW)


def commit(repo, name, text):
    (repo / name).write_text(text, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", name)


def test_merged_worktrees_cover_ancestor_and_squash_merges(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    commit(repo, "base.txt", "base\n")
    for branch in ("merged", "squashed", "open"):
        git(repo, "worktree", "add", "-q", "-b", branch, str(tmp_path / f"wt-{branch}"))
    commit(tmp_path / "wt-merged", "m.txt", "m\n")
    commit(tmp_path / "wt-squashed", "s1.txt", "s1\n")
    commit(tmp_path / "wt-squashed", "s2.txt", "s2\n")
    commit(tmp_path / "wt-open", "o.txt", "o\n")
    git(repo, "config", "branch.open.remote", ".")
    git(repo, "config", "branch.open.merge", "refs/heads/deleted-upstream")
    git(repo, "merge", "-q", "--ff-only", "merged")
    git(repo, "merge", "-q", "--squash", "squashed")
    git(repo, "commit", "-q", "-m", "squash")
    before = files_under(tmp_path)
    places = {"merged_worktrees": {"kind": "merged_worktrees", "base_ref": "main"}}
    row = whatsnext.storage_report(section(places), {}, repo=repo)["storage_leftovers"][0]
    found = {entry["branch"]: entry for entry in row["entries"]}
    assert {name: entry["merged"] for name, entry in found.items()} == {"merged": "ancestor", "squashed": "squash"}
    assert found["merged"]["bytes"] > 0
    assert files_under(tmp_path) == before
    places["merged_worktrees"]["base_ref"] = "origin/main"
    row = whatsnext.storage_report(section(places), {}, repo=repo)["storage_leftovers"][0]
    assert row["status"] == "UNKNOWN" and "origin/main" in row["reason"]


def test_squash_checks_batch_distinct_worktree_tips(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    commit(repo, "base.txt", "base\n")
    for index in range(10):
        branch = f"branch-{index}"
        worktree = tmp_path / branch
        git(repo, "worktree", "add", "-q", "-b", branch, str(worktree))
        commit(worktree, f"file {index}.txt", f"change {index}\n")
    git(repo, "merge", "-q", "--squash", "branch-9")
    git(repo, "commit", "-q", "-m", "land branch 9")

    real_git = whatsnext._git
    calls = []

    def count_git(*args):
        calls.append(args[1][0])
        return real_git(*args)

    monkeypatch.setattr(whatsnext, "_git", count_git)
    places = {"merged_worktrees": {"kind": "merged_worktrees", "base_ref": "main"}}
    [row] = whatsnext.storage_report(section(places, time_limit_seconds=10), {}, repo=repo)["storage_leftovers"]
    assert row["unchecked_worktrees"] == 0
    assert [(entry["branch"], entry["merged"]) for entry in row["entries"]] == [("branch-9", "squash")]
    assert len(calls) <= 8, calls


def test_squash_with_different_whitespace_is_not_a_match(tmp_path):
    repo, worktree = tmp_path / "repo", tmp_path / "worktree"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    commit(repo, "text.txt", "word\n")
    git(repo, "worktree", "add", "-q", "-b", "different-spacing", str(worktree))
    commit(worktree, "text.txt", " word\n")
    commit(repo, "text.txt", "  word\n")

    places = {"merged_worktrees": {"kind": "merged_worktrees", "base_ref": "main"}}
    [row] = whatsnext.storage_report(section(places), {}, repo=repo)["storage_leftovers"]
    assert row["unchecked_worktrees"] == 0
    assert row["entries"] == []


def paths_in(value):
    if isinstance(value, dict):
        return [item for child in value.values() for item in paths_in(child)]
    if isinstance(value, list):
        return [item for child in value for item in paths_in(child)]
    return [value] if isinstance(value, str) else []


def test_public_defaults_name_no_absolute_path_and_overlay_adds_places(tmp_path, monkeypatch):
    public = json.loads(POLICY.read_text(encoding="utf-8"))["whatsnext_storage"]
    for place in public["places"].values():
        assert not Path(place.get("path", "")).is_absolute()
        assert not Path(place.get("path", "")).anchor
    assert not any(os.path.isabs(text) or ":\\" in text for text in paths_in(public["places"]))
    overlay = tmp_path / "config" / "storage_policy.local.json"
    overlay.parent.mkdir()
    accepted = tmp_path / "acceptance"
    overlay.write_text(json.dumps({"whatsnext_storage": {
        "free_floor_gb": {"D": None, "E": 5},
        "places": {"acceptance": {"kind": "entries", "path": str(accepted)}}}}), encoding="utf-8")
    monkeypatch.setenv("DEVENV_PRIVATE_ROOT", str(tmp_path))
    monkeypatch.delenv("LSS_PRIVATE_ROOT", raising=False)
    monkeypatch.delenv("DEVENV_TEST_MODE", raising=False)
    monkeypatch.delenv("LSS_TEST_MODE", raising=False)
    merged = machine_config.load_config(POLICY)["whatsnext_storage"]
    assert merged["free_floor_gb"] == {"C": 30, "D": None, "E": 5}
    assert merged["places"]["acceptance"]["path"] == str(accepted)
    assert "cargo_target" in merged["places"]


def test_existing_machine_scratch_globs_and_cargo_target_are_used(tmp_path):
    config = json.loads(POLICY.read_text(encoding="utf-8"))
    config["whatsnext_storage"]["places"] = {
        key: config["whatsnext_storage"]["places"][key] for key in ("acceptance_copies", "cargo_target")
    }
    config["whatsnext_storage"]["free_floor_gb"] = {}
    config["scratch_runs"]["globs"] = [str(tmp_path / "acceptance-*")]
    accepted, target = tmp_path / "acceptance-1", tmp_path / "target-override"
    for path, size in ((accepted, 3), (target, 7)):
        path.mkdir()
        (path / "file").write_bytes(b"x" * size)

    report = whatsnext.storage_report(config, {"CARGO_TARGET_DIR": str(target)})
    acceptance_row, target_row = report["storage_leftovers"]
    assert acceptance_row["entries"] == [{"path": str(accepted), "bytes": 3}]
    assert (target_row["path"], target_row["bytes"]) == (str(target), 7)


def test_unreadable_acceptance_parent_is_unknown(tmp_path, monkeypatch):
    parent = tmp_path / "runs-1"
    (parent / "acceptance-1").mkdir(parents=True)
    scan = os.scandir

    def deny_parent(path):
        if Path(path) == parent:
            raise PermissionError("test directory is unreadable")
        return scan(path)

    monkeypatch.setattr(os, "scandir", deny_parent)
    config = section({"acceptance_copies": {"kind": "scratch_runs"}})
    config["scratch_runs"] = {"globs": [str(tmp_path / "runs-*" / "acceptance-*")]}
    [row] = whatsnext.storage_report(config, {}, repo=tmp_path)["storage_leftovers"]
    assert row["status"] == "UNKNOWN" and "PermissionError" in row["reason"]


def test_configured_cargo_target_junction_is_reported_as_a_link(tmp_path):
    target, junction = tmp_path / "target", tmp_path / "cargo-target"
    target.mkdir()
    (target / "artifact").write_bytes(b"cargo")
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(junction))
    else:
        junction.symlink_to(target, target_is_directory=True)
    places = {"cargo_target": {"kind": "size", "path_env": "CARGO_TARGET_DIR", "path": "cargo-target"}}
    [row] = whatsnext.storage_report(section(places), {"CARGO_TARGET_DIR": str(junction)},
                                    repo=tmp_path)["storage_leftovers"]
    assert row["path"] == str(junction) and row["status"] == "LINK" and row["bytes"] == "UNKNOWN"
