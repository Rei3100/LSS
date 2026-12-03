"""Exercise the freeze and deployment gate with synthetic local artifacts."""

from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import env_check

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "a" * 40
TIP = "b" * 40
WORKER_DIGEST = "c" * 64
WORKER = "worker-" + WORKER_DIGEST[:12]

spec = importlib.util.spec_from_file_location("freeze_candidate", ROOT / "scripts/freeze_candidate.py")
freeze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(freeze)
gate = freeze.gate
checkout_git = gate.git
LAYOUT_BYTES = (ROOT / gate.LAYOUT_PATH).read_bytes()
LAYOUT = gate.parse_layout(LAYOUT_BYTES)
CATALOG = LAYOUT["models"]["catalog"]


def layout_entry(contents):
    blob = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
    return blob, f"100644 blob {blob}\t{gate.LAYOUT_PATH}\n".encode()


LAYOUT_BLOB, LAYOUT_ENTRY = layout_entry(LAYOUT_BYTES)


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def tool_records(home):
    records = {}
    for name in ("git", "gh"):
        path = home / (name + (".exe" if os.name == "nt" else ""))
        path.write_bytes(f"recorded {name}".encode())
        path.chmod(0o755)
        records[name] = {"path": str(path), "sha256": gate.sha(path)}
    return records


@pytest.fixture
def candidate(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    root = tmp_path / "candidate with spaces"
    worker = root / "runtime" / WORKER
    worker.mkdir(parents=True)
    models = root / "models"
    models.mkdir()
    exe = root / "audio-next.exe"
    exe.write_bytes(b"synthetic application")
    python = worker / "python.exe"
    python.write_bytes(b"synthetic runtime")
    write_json(worker / "manifest.json", {
        "name": WORKER, "runtime_sha256": WORKER_DIGEST,
        "sha256": {"python.exe": gate.sha(python)},
    })
    for name in ("model.bin", "config.yaml", "tokenizer.json"):
        (models / name).write_bytes(name.encode())
    catalog = f'''
[models.fake]
path = "model.bin"
sha256 = "{gate.sha(models / 'model.bin')}"
config = {{ path = "config.yaml", sha256 = "{gate.sha(models / 'config.yaml')}" }}
assets = {{ tokenizer = {{ path = "tokenizer.json", sha256 = "{gate.sha(models / 'tokenizer.json')}" }} }}
'''
    commands = []

    def git(path, *args):
        assert path == repo
        commands.append(args)
        if args == ("merge-base", "--is-ancestor", COMMIT, TIP):
            return b""
        if args == ("rev-parse", "--path-format=absolute", "--git-common-dir"):
            return str(repo).encode()
        if args == ("rev-parse", "--verify", "refs/heads/main^{commit}"):
            return TIP.encode()
        if args[0] == "rev-parse" and args[1] == "--verify":
            return args[2].split("^", 1)[0].encode()
        if args == ("ls-tree", COMMIT, "--", gate.LAYOUT_PATH):
            return LAYOUT_ENTRY
        if args == ("cat-file", "blob", LAYOUT_BLOB):
            return LAYOUT_BYTES
        if args == ("show", f"{COMMIT}:{CATALOG}"):
            return catalog.encode()
        pytest.fail(f"Unexpected git command: {args}")

    monkeypatch.setattr(gate, "git", git)
    deploy_root = tmp_path / "deployment"
    deploy_root.mkdir()
    home = tmp_path / "gate"
    home.mkdir()
    (home / "deploy-layout.json").write_bytes(LAYOUT_BYTES)
    monkeypatch.setattr(gate, "__file__", str(home / "deploy_gated.py"))
    installation = {
        "schema_version": 2, "source_commit": TIP, "repository_git_dir": str(repo),
        "deploy_root": str(deploy_root), "approved_receipts": {}, "tools": tool_records(home),
    }
    freeze.freeze(repo, root, COMMIT, WORKER, None)
    approve(repo, root, installation)
    write_json(home / "gates-manifest.json", installation)
    capsys.readouterr()
    return repo, root, deploy_root, commands


def approve(repo, root, installation):
    manifest = gate.load(root / gate.MANIFEST)
    identity = gate.bundle_id(manifest)
    stages = {name: {"status": "PASS"} for name in LAYOUT["acceptance"]["stages"]}
    stages["build_version"]["details"] = {"revision": COMMIT[:7]}
    stages["drop"] = {"status": "UNVERIFIED", "reason": LAYOUT["acceptance"]["allowed_unverified"]["drop"]}
    write_json(root / gate.RECEIPT, {
        "bundle_id": identity, "exe_sha256": manifest["exe_sha256"],
        "complete": True, "exitCode": 0, "stages": stages,
    })
    freeze.record_acceptance(repo, root)
    installation["approved_receipts"][identity] = {
        "source_commit": COMMIT, "acceptance_sha256": gate.sha(root / gate.RECEIPT),
        "independent_review": True,
    }
    return identity


def run(candidate, *args):
    repo, root, _, _ = candidate
    return gate.main(["--installed", "--repo", str(repo), "--candidate", str(root), *args])


def test_installed_deploy_uses_recorded_git_and_checkout_uses_path(candidate, tmp_path, monkeypatch):
    installation = gate.load(Path(gate.__file__).with_name("gates-manifest.json"))
    fake_bin = tmp_path / "caller path"
    fake_bin.mkdir()
    fake_tools = tool_records(fake_bin)
    monkeypatch.setenv("PATH", str(fake_bin), prepend=os.pathsep)
    git_reply = gate.git
    programs = []

    def run_git(argv, **kwargs):
        programs.append(argv[0])
        return SimpleNamespace(stdout=git_reply(Path(argv[3]), *argv[4:]))

    monkeypatch.setattr(gate, "git", checkout_git)
    monkeypatch.setattr(gate.subprocess, "run", run_git)
    assert run(candidate, "--check-only") == 0
    assert programs and set(programs) == {installation["tools"]["git"]["path"]}
    gate.git(candidate[0], "rev-parse", "--path-format=absolute", "--git-common-dir")
    assert programs[-1] == fake_tools["git"]["path"]


@pytest.mark.parametrize("damage, reason", [
    ("manifest", "gates-manifest.json"),
    ("entry", "Missing or invalid git entry"),
    ("hash", "Recorded git executable SHA-256 mismatch"),
])
def test_installed_deploy_refuses_unverified_tools(candidate, monkeypatch, capsys, damage, reason):
    path = Path(gate.__file__).with_name("gates-manifest.json")
    installation = gate.load(path)
    if damage == "manifest":
        path.unlink()
    elif damage == "entry":
        del installation["tools"]["git"]
        write_json(path, installation)
    else:
        Path(installation["tools"]["git"]["path"]).write_bytes(b"changed executable")

    def unexpected_git(*args):
        pytest.fail("Git must not run before executable verification")

    monkeypatch.setattr(gate, "git", unexpected_git)
    assert run(candidate, "--check-only") == 1
    assert reason in json.loads(capsys.readouterr().out)["reason"]


def next_candidate(candidate, tmp_path, name):
    repo, source, deployed, commands = candidate
    root = tmp_path / name
    shutil.copytree(source, root, ignore=shutil.ignore_patterns(gate.MANIFEST, gate.RECEIPT))
    (root / "audio-next.exe").write_bytes(name.encode())
    installation_path = Path(gate.__file__).with_name("gates-manifest.json")
    installation = gate.load(installation_path)
    freeze.freeze(repo, root, COMMIT, WORKER, gate.current(deployed))
    identity = approve(repo, root, installation)
    write_json(installation_path, installation)
    return (repo, root, deployed, commands), identity


@pytest.mark.skipif(os.name != "nt", reason="Windows process image lookup")
def test_running_executables_uses_windows_process_images(monkeypatch, tmp_path):
    def unexpected_subprocess(*args, **kwargs):
        pytest.fail("Process image lookup must not start a subprocess")

    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setattr(gate.subprocess, "Popen", unexpected_subprocess)
    monkeypatch.setattr(gate.subprocess, "run", unexpected_subprocess)
    monkeypatch.setattr(gate.subprocess, "check_output", unexpected_subprocess)

    # A virtual environment's Python launcher runs the base interpreter.
    expected = Path(sys._base_executable).resolve()
    images = gate.running_executables(os.getpid())
    assert [path.resolve() for path in images] == [expected]
    assert images[0] in gate.running_executables()
    assert gate.running_executables(0) == []


def test_launch_does_not_read_models(candidate, monkeypatch):
    assert run(candidate) == 0
    original = Path.open

    def no_model_reads(path, *args, **kwargs):
        assert "models" not in path.parts
        return original(path, *args, **kwargs)

    def launch(command, *, cwd):
        assert Path(command[0]) == cwd / "audio-next.exe"
        assert_locked()
        launched.append(command)
        return SimpleNamespace(pid=123, poll=lambda: None)

    def assert_locked():
        with pytest.raises(OSError), gate.deployment_lock(candidate[2]):
            pytest.fail("Launch released the deployment lock too early")

    def current(root):
        assert_locked()
        return read_current(root)

    def enumerate_process(pid):
        assert pid == 123
        assert_locked()
        visibility.append(pid)
        return [Path(launched[0][0])] if len(visibility) == 2 else []

    launched = []
    visibility = []
    read_current = gate.current
    monkeypatch.setattr(Path, "open", no_model_reads)
    monkeypatch.setattr(gate, "current", current)
    monkeypatch.setattr(gate, "running_executables", enumerate_process)
    monkeypatch.setattr(gate.subprocess, "Popen", launch)
    assert gate.main(["--installed", "--launch"]) == 0
    assert len(launched) == 1
    assert len(visibility) == 2
    with gate.deployment_lock(candidate[2]):
        pass


def test_launch_starts_after_a_tool_update_and_never_runs_git(candidate, monkeypatch):
    assert run(candidate) == 0
    installation = gate.load(Path(gate.__file__).with_name("gates-manifest.json"))
    Path(installation["tools"]["git"]["path"]).write_bytes(b"updated executable")
    launched = []

    def launch(command, *, cwd):
        launched.append(command)
        return SimpleNamespace(pid=123, poll=lambda: None)

    def unexpected_git(*args):
        pytest.fail("Launch must not run Git")

    monkeypatch.setattr(gate, "git", unexpected_git)
    monkeypatch.setattr(gate, "running_executables", lambda pid: [Path(launched[0][0])])
    monkeypatch.setattr(gate.subprocess, "Popen", launch)
    assert gate.main(["--installed", "--launch"]) == 0
    assert len(launched) == 1
    # Operations that do run Git still refuse the changed tool.
    assert run(candidate, "--check-only") == 1


@pytest.mark.parametrize("release_lock", [True, False])
def test_launch_retries_busy_deployment_lock(candidate, monkeypatch, capsys, release_lock):
    assert run(candidate) == 0
    capsys.readouterr()
    root = candidate[2]
    elapsed = 0

    with ExitStack() as held:
        held.enter_context(gate.deployment_lock(root))

        def sleep(delay):
            nonlocal elapsed
            elapsed += delay
            if release_lock:
                held.close()

        monkeypatch.setattr(gate.time, "monotonic", lambda: elapsed)
        monkeypatch.setattr(gate.time, "sleep", sleep)
        assert gate.main(["--installed", "--launch", "--check-only"]) == int(not release_lock)
    verdict = json.loads(capsys.readouterr().out)
    if release_lock:
        assert 0 < elapsed < 2
        assert verdict["bundle_id"] == gate.current(root)
    else:
        assert elapsed == 2
        assert "Deployment is in progress; try launching again shortly" in verdict["reason"]


def test_rollback_hashes_model_even_when_launch_accepts_its_size(candidate, capsys):
    assert run(candidate) == 0
    root = candidate[2]
    identity = gate.current(root)
    model = root / "releases" / identity / "models" / "model.bin"
    model.write_bytes(b"x" * model.stat().st_size)
    assert gate.main(["--installed", "--launch", "--check-only"]) == 0
    capsys.readouterr()
    assert gate.main(["--installed", "--rollback", identity]) == 1
    assert "SHA-256" in json.loads(capsys.readouterr().out)["reason"]


def test_launch_detects_changed_deployment_record(candidate, capsys):
    assert run(candidate) == 0
    root = candidate[2]
    marker = root / "releases" / gate.current(root) / gate.BUNDLE
    record = gate.load(marker)
    record["deployment"]["recovery"] = True
    write_json(marker, record)
    capsys.readouterr()
    assert gate.main(["--installed", "--launch", "--check-only"]) == 1
    assert "Deployment record SHA-256" in json.loads(capsys.readouterr().out)["reason"]


def test_unavailable_hard_links_block_before_selection(candidate, monkeypatch, capsys):
    def unsupported(*args):
        raise OSError("unsupported")

    monkeypatch.setattr(gate.os, "link", unsupported)
    assert run(candidate) == 1
    assert gate.current(candidate[2]) is None
    assert "must support model hard links" in json.loads(capsys.readouterr().out)["reason"]


def test_deploy_reuses_shared_models_without_copying(candidate, monkeypatch, tmp_path):
    assert run(candidate) == 0
    deployed = candidate[2]
    first = gate.current(deployed)
    second, second_id = next_candidate(candidate, tmp_path, "second")
    original = gate.copy_file

    def reject_model_copy(source, target):
        assert "models" not in source.parts
        original(source, target)

    monkeypatch.setattr(gate, "copy_file", reject_model_copy)
    assert run(second) == 0
    manifest = gate.load(second[1] / gate.MANIFEST)
    assert {path.name for path in (deployed / "models").iterdir()} == set(manifest["models"].values())
    for name, digest in manifest["models"].items():
        for identity in (first, second_id):
            assert (deployed / "releases" / identity / "models" / name).samefile(
                deployed / "models" / digest)


def test_deploy_and_rollback_prune_unretained_files(candidate, tmp_path):
    assert run(candidate) == 0
    deployed = candidate[2]
    first = gate.current(deployed)
    second, second_id = next_candidate(candidate, tmp_path, "second")
    assert run(second) == 0
    third, third_id = next_candidate(candidate, tmp_path, "third")
    releases = deployed / "releases"
    store = deployed / "models"

    def make_leftovers():
        orphan = store / ("0" * 64)
        orphan.write_bytes(b"orphaned asset")
        for parent in (store, releases):
            pending = parent / ".pending-interrupted"
            pending.mkdir()
            (pending / "partial").write_bytes(b"partial")
        return orphan

    orphan = make_leftovers()
    assert run(third) == 0
    assert not (releases / first).exists()
    assert not orphan.exists()
    assert {path.name for path in releases.iterdir()} == {second_id, third_id}
    assert not list(store.glob(".pending-*"))
    orphan = make_leftovers()
    assert gate.main(["--installed", "--rollback", second_id]) == 0
    assert gate.current(deployed) == second_id
    assert not orphan.exists()
    assert not list(store.glob(".pending-*"))
    assert {path.name for path in releases.iterdir()} == {second_id, third_id}


def test_retention_does_not_follow_pending_directory_link(candidate, tmp_path, capsys):
    root = candidate[2]
    releases = root / "releases"
    releases.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep"
    sentinel.write_bytes(b"outside deployment")
    pending = releases / ".pending-link"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(pending))
    else:
        pending.symlink_to(outside, target_is_directory=True)
    stale = releases / ".pending-stale"
    stale.mkdir()
    assert run(candidate) == 0
    assert "reparse point" in json.loads(capsys.readouterr().out)["retention_warning"]
    assert sentinel.read_bytes() == b"outside deployment"
    assert os.path.lexists(pending)
    assert not stale.exists()


def test_deploy_cleans_pending_before_copy(candidate, monkeypatch):
    root = candidate[2]
    pending = [root / parent / ".pending-interrupted" for parent in ("releases", "models")]
    for path in pending:
        path.mkdir(parents=True)
        (path / "partial").write_bytes(b"partial copy")

    assert run(candidate, "--check-only") == 0
    assert all(path.is_dir() for path in pending)

    def copy_fails(*args, **kwargs):
        assert all(not path.exists() for path in pending)
        raise OSError("copy interrupted")

    monkeypatch.setattr(gate, "copy_artifacts", copy_fails)
    assert run(candidate) == 1
    assert gate.current(root) is None


@pytest.mark.parametrize("executable", ["audio-next.exe", f"runtime/{WORKER}/python.exe"])
def test_deploy_retains_running_release_until_next_deploy(
        candidate, tmp_path, monkeypatch, capsys, executable):
    assert run(candidate) == 0
    root = candidate[2]
    first = root / "releases" / gate.current(root)
    before = {name: gate.sha(path) for name, path in gate.tree_files(first, shared=True)}
    running = [first / executable]
    monkeypatch.setattr(gate, "running_executables", lambda: running)
    second, _ = next_candidate(candidate, tmp_path, "second")
    assert run(second) == 0
    third, _ = next_candidate(candidate, tmp_path, "third")
    capsys.readouterr()
    assert run(third) == 0
    assert "Retained running release" in json.loads(capsys.readouterr().out)["retention_warning"]
    assert {name: gate.sha(path) for name, path in gate.tree_files(first, shared=True)} == before
    running.clear()
    fourth, _ = next_candidate(candidate, tmp_path, "fourth")
    assert run(fourth) == 0
    assert not first.exists()


@pytest.mark.parametrize("options", [(), ("--check-only",)])
def test_recover_requires_failed_current_verification(candidate, tmp_path, capsys, options):
    root = candidate[2]
    assert run(candidate, "--recover", *options) == 1
    assert gate.current(root) is None
    assert run(candidate) == 0
    first = gate.current(root)
    release = root / "releases" / first
    before = {name: gate.sha(path) for name, path in gate.tree_files(release, shared=True)}
    second, _ = next_candidate(candidate, tmp_path, "second")
    capsys.readouterr()
    assert run(second, "--recover", *options) == 1
    assert "use normal deployment" in json.loads(capsys.readouterr().out)["reason"]
    assert gate.current(root) == first
    assert {name: gate.sha(path) for name, path in gate.tree_files(release, shared=True)} == before
    assert run(second, *options) == 0


def test_recover_replaces_corrupt_current_and_repairs_shared_model(candidate, tmp_path, capsys):
    assert run(candidate) == 0
    _, source, deployed, _ = candidate
    first = gate.current(deployed)
    second, second_id = next_candidate(candidate, tmp_path, "second")
    digest = gate.load(source / gate.MANIFEST)["models"]["model.bin"]
    asset = deployed / "models" / digest
    asset.write_bytes(b"corrupted")
    assert run(second) == 1
    assert gate.current(deployed) == first
    assert run(second, "--recover", "--check-only") == 0
    capsys.readouterr()
    assert run(second, "--recover") == 0
    assert json.loads(capsys.readouterr().out)["deployment"] == "RECOVERED"
    assert gate.current(deployed) == second_id
    release = deployed / "releases" / second_id
    assert gate.load(release / gate.BUNDLE)["deployment"]["recovery"] is True
    assert gate.sha(asset) == digest
    # Recovery keeps the previously selected release.
    assert (release.parent / first).is_dir()
    assert gate.main(["--installed", "--launch", "--check-only"]) == 0


def test_recover_preserves_stopped_rollback_release(candidate, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(gate, "running_executables", lambda: [])
    assert run(candidate) == 0
    root = candidate[2]
    rollback_id = gate.current(root)
    current, current_id = next_candidate(candidate, tmp_path, "current")
    assert run(current) == 0
    recovery, recovery_id = next_candidate(candidate, tmp_path, "recovery")
    releases = root / "releases"
    (releases / current_id / "audio-next.exe").write_bytes(b"corrupted")

    capsys.readouterr()
    assert run(recovery, "--recover") == 0
    assert (releases / rollback_id).is_dir()
    assert gate.current(root) == recovery_id
    result = json.loads(capsys.readouterr().out)
    assert result["retention_warning"] == "Retention skipped: the current release failed verification"
    assert gate.main(["--installed", "--rollback", rollback_id, "--check-only"]) == 0

    update, update_id = next_candidate(candidate, tmp_path, "update")
    assert run(update) == 0
    assert {path.name for path in releases.iterdir()} == {recovery_id, update_id}


@pytest.mark.parametrize(("contents", "reason"), [
    (b"", "current.txt contains an invalid release ID"),
    (b"invalid identity", "current.txt contains an invalid release ID"),
    (b"\xff", "current.txt could not be decoded as UTF-8"),
    (b"0" * 64, "the current release failed verification"),
])
def test_recover_replaces_invalid_current_pointer(candidate, tmp_path, capsys, contents, reason):
    assert run(candidate) == 0
    root = candidate[2]
    second, second_id = next_candidate(candidate, tmp_path, "second")
    pointer = root / "current.txt"
    pointer.write_bytes(contents)
    capsys.readouterr()
    for options in (("--check-only",), ()):
        assert run(second, *options) == 1
        assert "use --recover" in json.loads(capsys.readouterr().out)["reason"]
    assert run(second, "--recover", "--check-only") == 0
    assert pointer.read_bytes() == contents
    capsys.readouterr()
    assert run(second, "--recover") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["deployment"] == "RECOVERED"
    assert result["retention_warning"] == f"Retention skipped: {reason}"
    assert gate.current(root) == second_id
    # Nothing was known to be safe to remove, so the first release stays.
    first = gate.bundle_id(gate.load(candidate[1] / gate.MANIFEST))
    assert (root / "releases" / first).is_dir()


def test_unreadable_current_pointer_stops_recovery(candidate, tmp_path, capsys, monkeypatch):
    assert run(candidate) == 0
    root = candidate[2]
    first = gate.current(root)
    second, _ = next_candidate(candidate, tmp_path, "second")
    original = Path.read_bytes

    def locked(path):
        if path.name == "current.txt":
            raise PermissionError(32, "The file is being used by another process")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", locked)
    capsys.readouterr()
    for options in (("--check-only",), ()):
        assert run(second, "--recover", *options) == 1
        assert "Could not read current.txt; retry later" in json.loads(capsys.readouterr().out)["reason"]
    monkeypatch.setattr(Path, "read_bytes", original)
    assert gate.current(root) == first
    assert (root / "releases" / first).is_dir()


def test_check_only_is_read_only_and_success_switches_once(candidate, capsys):
    _, root, deploy_root, commands = candidate
    manifest = gate.load(root / gate.MANIFEST)
    identity = gate.bundle_id(manifest)
    assert set(manifest["models"]) == {"model.bin", "config.yaml", "tokenizer.json"}
    before = gate.tree_hashes(root)
    capsys.readouterr()
    assert run(candidate, "--check-only") == 0
    assert json.loads(capsys.readouterr().out) == {"result": "PASS", "bundle_id": identity}
    assert not list(deploy_root.iterdir())
    assert gate.tree_hashes(root) == before
    assert ("merge-base", "--is-ancestor", COMMIT, TIP) in commands
    assert run(candidate) == 0
    assert json.loads(capsys.readouterr().out)["deployment"] == "INSTALLED"
    assert gate.current(deploy_root) == identity
    assert gate.verify_release(deploy_root, identity).is_file()


@pytest.mark.parametrize("relative, reason", [
    ("audio-next.exe", "Executable SHA-256"),
    (f"runtime/{WORKER}/python.exe", "Worker files or SHA-256"),
    (f"runtime/{WORKER}/manifest.json", "Worker manifest SHA-256"),
    ("models/model.bin", "Model files or SHA-256"),
    ("models/config.yaml", "Model files or SHA-256"),
    ("models/tokenizer.json", "Model files or SHA-256"),
    (gate.RECEIPT, "Acceptance receipt differs"),
])
def test_changed_artifact_blocks_install(candidate, capsys, relative, reason):
    _, root, _, _ = candidate
    path = root / relative
    with path.open("ab") as stream:
        stream.write(b" ")
    assert run(candidate) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["result"] == "BLOCK"
    assert reason in verdict["reason"]


@pytest.mark.parametrize("relative", [gate.MANIFEST, gate.RECEIPT, "audio-next.exe",
                                      f"runtime/{WORKER}/manifest.json", "models/model.bin"])
def test_missing_file_blocks(candidate, capsys, relative):
    _, root, _, _ = candidate
    (root / relative).unlink()
    assert run(candidate, "--check-only") == 1
    assert json.loads(capsys.readouterr().out)["reason"]


@pytest.mark.parametrize("change, reason", [
    ({"exe_sha256": "0" * 64}, "Acceptance EXE SHA-256"),
    ({"complete": False}, "did not complete"),
    ({"exitCode": 1}, "failed"),
    ({"stages": {}}, "stages are missing"),
])
def test_invalid_acceptance_summary(candidate, capsys, change, reason):
    _, root, _, _ = candidate
    receipt = root / gate.RECEIPT
    write_json(receipt, gate.load(receipt) | change)
    assert run(candidate, "--check-only") == 1
    assert reason in json.loads(capsys.readouterr().out)["reason"]


@pytest.mark.parametrize("status, reason, expected", [
    ("FAIL", "Playback failed", "is FAIL"),
    ("UNVERIFIED", "", "is UNVERIFIED"),
    ("UNVERIFIED", "Stage interrupted", "is UNVERIFIED"),
])
def test_failed_or_unexplained_stage_blocks(candidate, capsys, status, reason, expected):
    _, root, _, _ = candidate
    receipt = root / gate.RECEIPT
    data = gate.load(receipt)
    data["stages"]["playback"] = {"status": status, "reason": reason}
    write_json(receipt, data)
    assert run(candidate, "--check-only") == 1
    assert expected in json.loads(capsys.readouterr().out)["reason"]


def test_commit_outside_recorded_main_blocks(candidate, monkeypatch, capsys):
    original = gate.git

    def git(repo, *args):
        if args[0] == "merge-base":
            raise subprocess.CalledProcessError(1, args)
        return original(repo, *args)

    monkeypatch.setattr(gate, "git", git)
    assert run(candidate, "--check-only") == 1
    assert "ancestor of the recorded main" in json.loads(capsys.readouterr().out)["reason"]
    repo, root, _, _ = candidate
    with pytest.raises(ValueError, match="ancestor of the recorded main"):
        freeze.freeze(repo, root, COMMIT, WORKER, None)


@pytest.mark.parametrize("rollback", [None, "1" * 64])
def test_freeze_checks_first_deployment(candidate, rollback):
    repo, root, deployed, _ = candidate
    manifest_path = root / gate.MANIFEST
    manifest_path.unlink()
    if rollback is None:
        freeze.freeze(repo, root, COMMIT, WORKER, rollback, deploy_root=deployed)
        assert gate.load(manifest_path)["rollback_version"] is None
    else:
        with pytest.raises(ValueError, match="First deployment: omit --rollback"):
            freeze.freeze(repo, root, COMMIT, WORKER, rollback, deploy_root=deployed)
        assert not manifest_path.exists()


def test_freeze_checks_update_without_writing_to_deployment(candidate, tmp_path):
    assert run(candidate) == 0
    repo, source, deployed, _ = candidate
    identity = gate.current(deployed)
    root = tmp_path / "next candidate"
    shutil.copytree(source, root, ignore=shutil.ignore_patterns(gate.MANIFEST, gate.RECEIPT))
    (root / "audio-next.exe").write_bytes(b"next executable")
    manifest_path = root / gate.MANIFEST

    before = {path: path.stat().st_mtime_ns for path in deployed.rglob("*")}
    for rollback in (None, "1" * 64):
        with pytest.raises(ValueError, match=f"Update: pass --rollback {identity}"):
            freeze.freeze(repo, root, COMMIT, WORKER, rollback, deploy_root=deployed)
        assert not manifest_path.exists()
    freeze.freeze(repo, root, COMMIT, WORKER, identity, deploy_root=deployed)
    assert gate.load(manifest_path)["rollback_version"] == identity
    assert {path: path.stat().st_mtime_ns for path in deployed.rglob("*")} == before


@pytest.mark.parametrize("identity", [COMMIT[:7], "2" * 64])
@pytest.mark.parametrize("rollback", [None, "2" * 64])
def test_freeze_rejects_current_without_bundle(candidate, identity, rollback):
    repo, root, deployed, _ = candidate
    manifest_path = root / gate.MANIFEST
    manifest_path.unlink()
    (deployed / "current.txt").write_text(identity, encoding="utf-8")
    release = deployed / "releases" / identity
    release.mkdir(parents=True)
    (release / "audio-next.exe").write_bytes(b"synthetic application")
    with pytest.raises(ValueError, match="fresh deployment root"):
        freeze.freeze(repo, root, COMMIT, WORKER, rollback, deploy_root=deployed)
    assert not manifest_path.exists()


def test_freeze_rejects_hardlinked_current(candidate, tmp_path):
    repo, root, deployed, _ = candidate
    external = tmp_path / "external-current.txt"
    external.write_text("1" * 64, encoding="utf-8")
    (deployed / "current.txt").hardlink_to(external)
    with pytest.raises(ValueError, match="Expected regular independent file: .*current\\.txt"):
        freeze.freeze(repo, root, COMMIT, WORKER, None, deploy_root=deployed)


@pytest.mark.parametrize("action", [("--record-acceptance",), ("--prepare-acceptance", "copy")])
def test_freeze_deploy_root_is_only_for_freezing(monkeypatch, tmp_path, capsys, action):
    monkeypatch.setattr(sys, "argv", ["freeze_candidate.py", "--candidate", str(tmp_path),
                                     *action, "--deploy-root", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        freeze.main()
    assert error.value.code == 2
    assert "Supply freeze identities or one acceptance action" in capsys.readouterr().err


def test_freeze_uses_source_commit_layout(candidate, tmp_path, monkeypatch):
    repo, root, _, commands = candidate
    checkout_layout = Path(gate.__file__).with_name("deploy-layout.json")
    checkout_layout.write_text("invalid worktree layout", encoding="utf-8")
    other = tmp_path / "different layout"
    shutil.copytree(root, other, ignore=shutil.ignore_patterns(gate.MANIFEST, gate.RECEIPT))
    layout = json.loads(LAYOUT_BYTES)
    layout["executable"] = "other.exe"
    contents = json.dumps(layout).encode()
    blob, entry = layout_entry(contents)
    (other / "audio-next.exe").rename(other / "other.exe")
    original = gate.git

    def git(path, *args):
        if args == ("ls-tree", COMMIT, "--", gate.LAYOUT_PATH):
            commands.append(args)
            return entry
        if args == ("cat-file", "blob", blob):
            return contents
        return original(path, *args)

    monkeypatch.setattr(gate, "git", git)
    freeze.freeze(repo, other, COMMIT, WORKER, None)
    assert b"\r\n" not in (other / gate.MANIFEST).read_bytes()
    manifest = gate.load(other / gate.MANIFEST)
    assert manifest["deploy_layout_blob"] == blob
    assert manifest["exe_sha256"] == gate.sha(other / "other.exe")
    assert ("ls-tree", COMMIT, "--", gate.LAYOUT_PATH) in commands
    assert gate.bundle_id(manifest) != gate.bundle_id(manifest | {"deploy_layout_blob": "0" * 40})
    destination = tmp_path / "acceptance copy"
    destination.mkdir()
    freeze.prepare_acceptance(repo, other, destination)
    assert (destination / "releases" / gate.bundle_id(manifest) / "other.exe").is_file()


@pytest.mark.parametrize("blob", [None, "0" * 40])
def test_deploy_rejects_missing_or_different_layout_blob(candidate, capsys, blob):
    path = candidate[1] / gate.MANIFEST
    manifest = gate.load(path)
    if blob is None:
        manifest.pop("deploy_layout_blob")
    else:
        manifest["deploy_layout_blob"] = blob
    write_json(path, manifest)
    assert run(candidate, "--check-only") == 1
    assert "Deployment layout blob differs" in json.loads(capsys.readouterr().out)["reason"]
    assert not list(candidate[2].iterdir())


def test_rollback_checks_layout_blob_against_approved_commit(candidate, tmp_path, monkeypatch, capsys):
    assert run(candidate) == 0
    _, _, root, _ = candidate
    first = gate.current(root)
    second, second_id = next_candidate(candidate, tmp_path, "second")
    assert run(second) == 0
    assert gate.load(root / "releases" / first / gate.BUNDLE)["deploy_layout_blob"] == LAYOUT_BLOB
    capsys.readouterr()
    original = gate.git

    def git(path, *args):
        if args == ("ls-tree", COMMIT, "--", gate.LAYOUT_PATH):
            return original(path, *args).replace(LAYOUT_BLOB.encode(), b"0" * 40)
        return original(path, *args)

    monkeypatch.setattr(gate, "git", git)
    for options in (["--check-only"], []):
        assert gate.main(["--installed", "--rollback", first, *options]) == 1
        assert "Deployment layout blob differs" in json.loads(capsys.readouterr().out)["reason"]
        assert gate.current(root) == second_id
    monkeypatch.setattr(gate, "git", original)
    assert gate.main(["--installed", "--rollback", first]) == 0
    assert gate.current(root) == first


def test_a_release_without_the_installed_layout_cannot_launch_or_be_selected(candidate, capsys):
    assert run(candidate) == 0
    _, _, root, _ = candidate
    identity = gate.current(root)
    release = root / "releases" / identity
    marker = gate.load(release / gate.BUNDLE)
    marker["deploy_layout_blob"] = "0" * 40
    write_json(release / gate.BUNDLE, marker)
    (release / gate.BUNDLE_HASH).write_text(gate.sha(release / gate.BUNDLE), encoding="ascii")
    for arguments in (["--launch", "--check-only"], ["--rollback", identity, "--check-only"]):
        assert gate.main(["--installed", *arguments]) == 1
        capsys.readouterr()
    del marker["deploy_layout_blob"]
    write_json(release / gate.BUNDLE, marker)
    (release / gate.BUNDLE_HASH).write_text(gate.sha(release / gate.BUNDLE), encoding="ascii")
    assert gate.main(["--installed", "--launch", "--check-only"]) == 1


def test_a_candidate_frozen_with_another_layout_is_refused(candidate, capsys):
    home = Path(gate.__file__).parent
    layout = json.loads(LAYOUT_BYTES)
    layout["executable"] = "renamed.exe"
    (home / "deploy-layout.json").write_text(json.dumps(layout), encoding="utf-8")
    assert run(candidate) == 1
    assert "other than the installed gate" in json.loads(capsys.readouterr().out)["reason"]


def test_candidate_cannot_replace_catalog_or_reference_external_acceptance(candidate, capsys):
    _, root, _, _ = candidate
    path = root / gate.MANIFEST
    original = gate.load(path)
    write_json(path, original | {"models": {}})
    assert run(candidate, "--check-only") == 1
    assert "source catalog" in json.loads(capsys.readouterr().out)["reason"]
    original["acceptance"]["path"] = "../outside.json"
    write_json(path, original)
    assert run(candidate, "--check-only") == 1
    assert "Acceptance receipt differs" in json.loads(capsys.readouterr().out)["reason"]


@pytest.mark.parametrize("name", ["audio-next.exe", "models/model.bin"])
def test_candidate_rejects_external_hardlink(candidate, tmp_path, capsys, name):
    _, root, _, _ = candidate
    path = root / name
    outside = tmp_path / "external"
    path.replace(outside)
    path.hardlink_to(outside)
    assert run(candidate, "--check-only") == 1
    reason = json.loads(capsys.readouterr().out)["reason"]
    assert "independent file" in reason
    assert "2 hard links" in reason
    assert "copy it instead of linking" in reason


def test_freeze_rejects_external_model_hardlink(candidate, tmp_path):
    repo, root, _, _ = candidate
    path = root / "models" / "model.bin"
    outside = path.replace(tmp_path / "external")
    path.hardlink_to(outside)
    (root / gate.MANIFEST).unlink()
    with pytest.raises(ValueError, match="hard links"):
        freeze.freeze(repo, root, COMMIT, WORKER, None)


def test_candidate_junction_rejected(candidate, tmp_path, capsys):
    _, root, _, _ = candidate
    models = root / "models"
    outside = models.replace(tmp_path / "external-models")
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(outside), str(models))
    else:
        models.symlink_to(outside, target_is_directory=True)
    assert run(candidate, "--check-only") == 1
    assert "reparse point" in json.loads(capsys.readouterr().out)["reason"]


def test_installed_gate_binds_checkout(candidate, capsys):
    path = Path(gate.__file__).with_name("gates-manifest.json")
    installation = gate.load(path)
    installation["repository_git_dir"] = str(path.parent)
    write_json(path, installation)
    assert run(candidate, "--check-only") == 1
    assert "does not belong" in json.loads(capsys.readouterr().out)["reason"]


def test_unrecorded_acceptance_cannot_deploy(candidate, capsys):
    _, root, _, _ = candidate
    path = root / gate.MANIFEST
    manifest = gate.load(path)
    manifest["acceptance"] = {"path": gate.RECEIPT, "result": "PENDING"}
    write_json(path, manifest)
    assert run(candidate, "--check-only") == 1
    assert "Acceptance receipt differs" in json.loads(capsys.readouterr().out)["reason"]


@pytest.fixture
def pending_acceptance(candidate):
    _, root, _, _ = candidate
    manifest = gate.load(root / gate.MANIFEST)
    manifest["acceptance"] = {"path": gate.RECEIPT, "result": "PENDING"}
    write_json(root / gate.MANIFEST, manifest)
    return gate.bundle_id(manifest)


@pytest.fixture
def acceptance_copy(candidate, pending_acceptance, tmp_path, monkeypatch):
    repo, root, _, _ = candidate
    destination = tmp_path / "acceptance"
    destination.mkdir()
    freeze.prepare_acceptance(repo, root, destination)
    monkeypatch.setattr(gate, "running_executables", lambda: [])
    return destination


def discard(candidate, copy, *arguments):
    repo, root, _, _ = candidate
    freeze.main(["--repo", str(repo), "--candidate", str(root),
                 "--discard-acceptance-copy", str(copy), *arguments])


def copy_contents(path):
    return {entry.relative_to(path): None if entry.is_dir() else entry.read_bytes()
            for entry in path.rglob("*")}


def test_prepare_acceptance_uses_the_same_bundle_layout(candidate, pending_acceptance, acceptance_copy, capsys):
    _, root, _, _ = candidate
    marker = gate.load(acceptance_copy / freeze.STORAGE_OWNER)
    assert marker.pop("created_at").endswith("+00:00")
    assert marker == {"schema": 1, "kind": "regenerable", "owner": "freeze_candidate",
                      "purpose": "acceptance_copy", "bundle_id": pending_acceptance, "candidate": str(root)}
    exe = gate.verify_release(acceptance_copy, pending_acceptance)
    assert capsys.readouterr().out.strip() == str(exe)
    assert not (exe.parent / gate.RECEIPT).exists()


def test_prepare_acceptance_rejects_nonempty_copy(candidate, pending_acceptance, tmp_path):
    repo, root, _, _ = candidate
    destination = tmp_path / "acceptance"
    destination.mkdir()
    (destination / "existing").write_bytes(b"keep")
    before = copy_contents(destination)
    with pytest.raises(ValueError, match="empty directory"):
        freeze.prepare_acceptance(repo, root, destination)
    assert copy_contents(destination) == before


def test_record_acceptance_then_discards_copy(candidate, pending_acceptance, acceptance_copy, capsys):
    _, root, _, _ = candidate
    receipt = (root / gate.RECEIPT).read_bytes()
    size = sum(len(data) for data in copy_contents(acceptance_copy).values() if data is not None)
    capsys.readouterr()
    discard(candidate, acceptance_copy, "--record-acceptance")
    recorded, discarded = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert recorded["acceptance_sha256"] == hashlib.sha256(receipt).hexdigest()
    assert discarded == {"discarded": str(acceptance_copy), "bundle_id": pending_acceptance, "bytes": size}
    assert not acceptance_copy.exists()
    assert gate.load(root / gate.MANIFEST)["acceptance"]["result"] == "PASS"
    assert (root / gate.RECEIPT).read_bytes() == receipt


def test_record_acceptance_failure_leaves_copy(candidate, acceptance_copy, capsys):
    _, root, _, _ = candidate
    receipt = gate.load(root / gate.RECEIPT)
    receipt["bundle_id"] = "0" * 64
    write_json(root / gate.RECEIPT, receipt)
    manifest = (root / gate.MANIFEST).read_bytes()
    before = copy_contents(acceptance_copy)
    with pytest.raises(SystemExit) as error:
        discard(candidate, acceptance_copy, "--record-acceptance")
    assert error.value.code == 1
    assert "Acceptance bundle differs" in capsys.readouterr().err
    assert copy_contents(acceptance_copy) == before
    assert (root / gate.MANIFEST).read_bytes() == manifest


def test_interrupted_discard_keeps_marker_and_can_be_retried(candidate, pending_acceptance, acceptance_copy,
                                                             monkeypatch):
    removed = freeze.shutil.rmtree

    def locked(path, *args, **kwargs):
        # Remove part of the copy first, as a real removal does before it reaches a locked file.
        next(file for file in Path(path).rglob("*") if file.is_file()).unlink()
        raise PermissionError("locked by another process")

    monkeypatch.setattr(freeze.shutil, "rmtree", locked)
    with pytest.raises(SystemExit):
        discard(candidate, acceptance_copy)
    assert (acceptance_copy / freeze.STORAGE_OWNER).is_file()
    monkeypatch.setattr(freeze.shutil, "rmtree", removed)
    discard(candidate, acceptance_copy)
    assert not acceptance_copy.exists()


def test_discard_pending_copy_keeps_failed_acceptance_evidence(candidate, acceptance_copy, tmp_path):
    _, root, _, _ = candidate
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    result = evidence / "result.json"
    failure = b'{"complete": true, "exitCode": 1}'
    result.write_bytes(failure)
    manifest = (root / gate.MANIFEST).read_bytes()
    discard(candidate, acceptance_copy)
    assert not acceptance_copy.exists()
    assert (root / gate.MANIFEST).read_bytes() == manifest
    assert result.read_bytes() == failure


@pytest.mark.parametrize("create_releases", [False, True])
def test_discard_copy_after_preparation_failure(candidate, pending_acceptance, tmp_path, monkeypatch,
                                               create_releases):
    repo, root, _, _ = candidate
    destination = tmp_path / "acceptance"
    destination.mkdir()
    mkdir = Path.mkdir

    def fail_mkdir(path, *args, **kwargs):
        if path == destination / "releases" / pending_acceptance or (
                not create_releases and path == destination / "releases"):
            raise OSError("copy interrupted")
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    with pytest.raises(OSError, match="copy interrupted"):
        freeze.prepare_acceptance(repo, root, destination)
    assert (destination / freeze.STORAGE_OWNER).is_file()
    assert (destination / "releases").exists() == create_releases
    monkeypatch.setattr(gate, "running_executables", lambda: [])
    discard(candidate, destination)
    assert not destination.exists()


@pytest.mark.parametrize(("change", "message"), [
    ("missing marker", ".storage-owner.json"),
    ("wrong bundle", "ownership does not match"),
    ("wrong candidate", "ownership does not match"),
    ("extra file", "Unexpected entries"),
    ("extra release", "Unexpected release"),
    ("running executable", "executable is running"),
    ("process list unavailable", "cannot list processes"),
])
def test_discard_refuses_unverified_copy(candidate, pending_acceptance, acceptance_copy, monkeypatch,
                                         capsys, change, message):
    marker = acceptance_copy / freeze.STORAGE_OWNER
    if change == "missing marker":
        marker.unlink()
    elif change in {"wrong bundle", "wrong candidate"}:
        owner = gate.load(marker)
        key = "bundle_id" if change == "wrong bundle" else "candidate"
        owner[key] = "different"
        write_json(marker, owner)
    elif change == "extra file":
        (acceptance_copy / "result.json").write_bytes(b"unrelated evidence")
    elif change == "extra release":
        (acceptance_copy / "releases" / ("0" * 64)).mkdir()
    elif change == "running executable":
        exe = acceptance_copy / "releases" / pending_acceptance / LAYOUT["executable"]
        if os.name == "nt":
            exe = Path("\\\\?\\" + str(exe))
        monkeypatch.setattr(gate, "running_executables", lambda: [exe])
    else:
        def fail():
            raise OSError("cannot list processes")

        monkeypatch.setattr(gate, "running_executables", fail)

    before = copy_contents(acceptance_copy)
    with pytest.raises(SystemExit) as error:
        discard(candidate, acceptance_copy)
    assert error.value.code == 1
    assert message in capsys.readouterr().err
    assert acceptance_copy.is_dir()
    assert copy_contents(acceptance_copy) == before


def test_discard_refuses_link_inside_copy(candidate, pending_acceptance, acceptance_copy, tmp_path, capsys):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep"
    sentinel.write_bytes(b"outside acceptance copy")
    release = acceptance_copy / "releases" / pending_acceptance
    link = release / "link"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(link))
    else:
        os.symlink(outside, link, target_is_directory=True)
    with pytest.raises(SystemExit) as error:
        discard(candidate, acceptance_copy)
    assert error.value.code == 1
    assert "reparse point" in capsys.readouterr().err
    assert os.path.lexists(link)
    assert (release / LAYOUT["executable"]).is_file()
    assert sentinel.read_bytes() == b"outside acceptance copy"


def test_discard_refuses_checkout_and_candidate_paths(candidate, tmp_path, capsys):
    repo, root, _, _ = candidate
    for parent in (repo, root):
        child = parent / "child"
        child.mkdir()
        for path in (parent, child, tmp_path):
            with pytest.raises(SystemExit) as error:
                discard(candidate, path)
            assert error.value.code == 1
            assert "separate from the frozen candidate and checkout" in capsys.readouterr().err
            assert child.is_dir()


@pytest.mark.parametrize("arguments", [["--commit", COMMIT], ["--prepare-acceptance", "unused"]])
def test_discard_refuses_incompatible_actions(candidate, acceptance_copy, arguments):
    with pytest.raises(SystemExit) as error:
        discard(candidate, acceptance_copy, *arguments)
    assert error.value.code == 2
    assert acceptance_copy.is_dir()


@pytest.mark.skipif(os.name != "nt", reason="Windows deployment entry point")
def test_powershell_deploy_blocks_changed_bundle_and_rolls_back(candidate, tmp_path, capsys):
    repo, first, deployed, _ = candidate
    private = tmp_path / "private gates"
    home = private / "bin"
    home.mkdir(parents=True)
    shutil.copyfile(ROOT / "gates/deploy_gated.py", home / "gate.py")
    shutil.copyfile(ROOT / "gates/public_guard.py", home / "public_guard.py")
    shutil.copyfile(ROOT / "gates/protected_env.py", home / "protected_env.py")
    # The request variable's name is read from the installed layout, which must be the candidate's.
    (home / "deploy-layout.json").write_bytes(LAYOUT_BYTES)
    installation = gate.load(Path(gate.__file__).with_name("gates-manifest.json"))
    protected = home / "gates-manifest.json"
    write_json(protected, installation)
    catalog = gate.git(repo, "show", f"{COMMIT}:{CATALOG}")
    # Replace only Git responses and inject faults at the copy and pointer boundaries.
    # The real CMD, PowerShell, gate and filesystem operations run in the child.
    (home / "deploy_gated.py").write_text(f"""
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
import gate

def git(repo, *args):
    if args == ("show", {f"{COMMIT}:{CATALOG}"!r}):
        return {catalog!r}
    if args == ("ls-tree", {COMMIT!r}, "--", {gate.LAYOUT_PATH!r}):
        return {LAYOUT_ENTRY!r}
    if args == ("cat-file", "blob", {LAYOUT_BLOB!r}):
        return {LAYOUT_BYTES!r}
    if args[0] == "merge-base":
        assert args[2:] == ({COMMIT!r}, {TIP!r})
        return b""
    if args[1] == "--verify":
        return args[2].split("^")[0].encode()
    return str(repo).encode()

gate.git = git
fault = os.environ.get("TEST_FAULT")
if fault == "swap":
    copy = gate.copy_artifacts
    def changed(source, staging, manifest, layout, **kwargs):
        (source / "runtime" / manifest["worker"]["name"] / "python.exe").write_bytes(b"changed")
        copy(source, staging, manifest, layout, **kwargs)
    gate.copy_artifacts = changed
elif fault == "switch":
    switch = gate.switch
    def denied(root, identity):
        # A normal Windows file handle denies replacement until it is closed.
        with (root / "current.txt").open("rb"):
            switch(root, identity)
    gate.switch = denied
raise SystemExit(gate.main())
""", encoding="utf-8")
    launcher = home / "deploy-gated.cmd"
    launcher.write_text((ROOT / "gates/deploy-gated.cmd").read_text().replace(
        "__DEVENV_GATE_PYTHON__", sys.executable), encoding="utf-8")
    shell = shutil.which("powershell")
    script = ROOT / "scripts/deploy_local.ps1"

    def invoke(*arguments, fault="", expected="PASS", settings="old"):
        env = dict(os.environ, TEST_FAULT=fault)
        env.pop("DEVENV_DEPLOY_GATE_HOME", None)
        env.pop("LSS_DEPLOY_GATE_HOME", None)
        if settings in ("new", "both"):
            env["DEVENV_DEPLOY_GATE_HOME"] = str(home)
        if settings in ("old", "both"):
            env["LSS_DEPLOY_GATE_HOME"] = home.as_posix().upper() + "/" if settings == "both" else str(home)
        result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                 "-File", str(script), *arguments],
                                env=env, capture_output=True, timeout=30,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        assert result.returncode == int(expected == "BLOCK"), (result.stdout, result.stderr)
        verdict = json.loads(result.stdout)
        assert verdict["result"] == expected
        return verdict

    def install(root, **kwargs):
        return invoke("-Candidate", str(root), "-Repository", str(repo), **kwargs)

    first_id = install(first)["bundle_id"]
    first_release = deployed / "releases" / first_id
    def release_hashes(release):
        return {name: gate.sha(path) for name, path in gate.tree_files(release, shared=True)}

    original = release_hashes(first_release)
    second = tmp_path / "next & candidate"
    shutil.copytree(first, second, ignore=shutil.ignore_patterns(gate.MANIFEST, gate.RECEIPT))
    (second / "audio-next.exe").write_bytes(b"next executable")
    next_worker_digest = "d" * 64
    next_worker = "worker-" + next_worker_digest[:12]
    runtime = (second / "runtime" / WORKER).rename(second / "runtime" / next_worker)
    python = runtime / "python.exe"
    python.write_bytes(b"next worker")
    worker_manifest = runtime / "manifest.json"
    worker_record = gate.load(worker_manifest)
    worker_record.update(name=next_worker, runtime_sha256=next_worker_digest)
    worker_record["sha256"]["python.exe"] = gate.sha(python)
    write_json(worker_manifest, worker_record)
    freeze.freeze(repo, second, COMMIT, next_worker, first_id)
    frozen = gate.load(second / gate.MANIFEST)
    second_id = approve(repo, second, installation)
    capsys.readouterr()

    assert "protected" in install(second, expected="BLOCK")["reason"]
    write_json(protected, installation)
    receipt = (second / gate.RECEIPT).read_bytes()
    shutil.copyfile(first / gate.RECEIPT, second / gate.RECEIPT)
    assert "Acceptance bundle differs" in install(second, expected="BLOCK")["reason"]
    (second / gate.RECEIPT).write_bytes(receipt)
    assert "Worker files" in install(second, fault="swap", expected="BLOCK")["reason"]
    assert not (deployed / "releases" / second_id).exists()
    python.write_bytes(b"next worker")
    assert "WinError" in install(second, fault="switch", expected="BLOCK")["reason"]
    assert gate.current(deployed) == first_id
    assert release_hashes(first_release) == original
    assert gate.bundle_id(frozen) == second_id
    assert install(second)["bundle_id"] == second_id
    assert gate.current(deployed) == second_id
    assert invoke("-Launch", "-CheckOnly", settings="new")["bundle_id"] == second_id

    rollback = invoke("-Rollback", first_id)
    assert rollback["result"] == "PASS"
    assert gate.current(deployed) == first_id
    assert invoke("-Launch", "-Diagnostic", "-CheckOnly", settings="both")["bundle_id"] == first_id
    assert release_hashes(first_release) == original
    assert gate.verify_release(deployed, first_id) == first_release / "audio-next.exe"
    assert gate.verify_release(deployed, second_id).is_file()
    (first_release / "models/model.bin").write_bytes(b"changed after selection")
    assert "Model files" in invoke("-Launch", "-CheckOnly", expected="BLOCK")["reason"]


@pytest.mark.skipif(os.name != "nt", reason="Windows gate installer")
@pytest.mark.parametrize("refuse_git", [False, True])
def test_installer_uses_layout_from_verified_trusted_main(tmp_path, refuse_git):
    installer = tmp_path / "install_gates.ps1"
    shutil.copyfile(ROOT / "gates/install_gates.ps1", installer)
    shutil.copyfile(ROOT / "gates/protected_env.ps1", tmp_path / "protected_env.ps1")
    write_json(tmp_path / "deploy-layout.json", {"environment": {"deploy_root": "TEST_WORKTREE_ROOT"}})
    git = tmp_path / "verified-git.ps1"
    git.write_text("""
$global:LASTEXITCODE = 0
switch ($args[3]) {
    'rev-parse' {
        if ($args[4] -cne '--verify' -or $args[5] -cne "$TrustedMain`^{commit}") {
            throw 'Unexpected commit verification'
        }
        if ($TrustedMain -eq $env:TEST_COMMIT) { $env:TEST_COMMIT } else { $global:LASTEXITCODE = 1 }
    }
    'cat-file' {
        if ($args[4] -cne 'blob' -or $args[5] -cne "${TrustedMain}:gates/deploy-layout.json") {
            throw 'Unexpected layout source'
        }
        '{"environment":{"deploy_root":"TEST_TRUSTED_ROOT"}}'
    }
    default { throw 'Unexpected Git command' }
}
""", encoding="utf-8")
    gh = tmp_path / "gh.exe"
    gh.write_bytes(b"test gh")
    driver = tmp_path / "driver.ps1"
    driver.write_text("""
param($TrustedMain, $DeployRoot, [switch]$RefuseGit)
$ErrorActionPreference = 'Stop'
$gitFile = Join-Path $PSScriptRoot 'verified-git.ps1'
$mockToolPaths = @{'git.exe'=$gitFile; 'gh.exe'=(Join-Path $PSScriptRoot 'gh.exe')}
function Get-Command($Name, $CommandType, $ErrorAction) {
    if (-not $mockToolPaths.ContainsKey($Name)) { throw 'Unexpected tool lookup' }
    $path = $mockToolPaths[$Name]
    $mockToolPaths.Remove($Name)
    @{Path=$path}
}
function Get-Acl($LiteralPath) {
    $owner = if ($RefuseGit -and $LiteralPath -eq $gitFile) { 'S-1-5-32-545' } else { 'S-1-5-32-544' }
    [pscustomobject]@{OwnerSid=$owner} |
        Add-Member ScriptMethod GetOwner { @{Value=$this.OwnerSid} } -PassThru |
        Add-Member ScriptMethod GetAccessRules { @() } -PassThru
}
function git { throw 'Git was invoked without its verified path' }
& (Join-Path $PSScriptRoot 'install_gates.ps1') -TrustedMain $TrustedMain -DeployRoot $DeployRoot `
    -Repository $PSScriptRoot -Target (Join-Path $PSScriptRoot 'target') -WhatIf
""", encoding="utf-8")
    trusted = str(tmp_path / "trusted")
    worktree = str(tmp_path / "worktree")
    env = dict(os.environ, TEST_COMMIT=TIP, TEST_TRUSTED_ROOT=trusted, TEST_WORKTREE_ROOT=worktree)
    command = ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(driver)]

    def invoke(commit, *args):
        return subprocess.run([*command, commit, *args], env=env, capture_output=True, timeout=30,
                              creationflags=subprocess.CREATE_NO_WINDOW)

    if refuse_git:
        result = invoke(TIP, "-RefuseGit")
        assert result.returncode != 0
        assert b"Path requires administrator ownership" in result.stderr
        assert not (tmp_path / "target").exists()
        return

    result = invoke(TIP)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["deploy_root"] == trusted
    assert plan["tools"]["git"]["path"] == str(git)
    assert plan["tools"]["gh"]["path"] == str(gh)
    result = invoke(TIP, worktree)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["deploy_root"] == worktree
    result = invoke(COMMIT)
    assert result.returncode != 0
    assert b"Trusted main commit is unavailable" in result.stderr
    assert not (tmp_path / "target").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows gate entry points")
@pytest.mark.parametrize(("new", "old"), [
    (None, "target"),
    ("target", None),
    ("TARGET", "target"),
    ("./target", "target"),
    ("target", ""),
    ("", "target"),
    ("", ""),
    ("target", "different-target"),
])
def test_gate_home_installer_and_launcher_agree(tmp_path, new, old):
    env = dict(os.environ)
    for prefix, value in (("DEVENV_", new), ("LSS_", old)):
        name = prefix + "DEPLOY_GATE_HOME"
        env.pop(name, None)
        if value is not None:
            env[name] = str(tmp_path / value) if value else ""
    if new == "TARGET":
        env["LSS_DEPLOY_GATE_HOME"] = (tmp_path / old).as_posix() + "/./"
    if new == "./target":
        env["DEVENV_DEPLOY_GATE_HOME"] = new
    shell = ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]

    def invoke(script, *args):
        return subprocess.run([*shell, str(ROOT / script), *args], cwd=tmp_path, env=env, capture_output=True,
                              timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)

    if old == "different-target":
        for script, args in (("gates/install_gates.ps1", ("-WhatIf", "-Target", str(tmp_path / "explicit"))),
                             ("scripts/deploy_local.ps1", ("-Launch", "-CheckOnly"))):
            result = invoke(script, *args)
            assert result.returncode != 0
            assert b"DEVENV_DEPLOY_GATE_HOME and LSS_DEPLOY_GATE_HOME" in result.stderr
            assert b"different-target" not in result.stderr and not result.stdout
        return

    result = invoke("gates/install_gates.ps1", "-WhatIf")
    assert result.returncode == 0, result.stderr
    target = Path(json.loads(result.stdout)["target"])
    if not (new or old):
        assert target == Path(env_check.GATE_HOME)
        return
    assert target == tmp_path / "target"
    target.mkdir()
    (target / "deploy-gated.cmd").write_text("@exit /b 0\n", encoding="ascii")
    write_json(target / "deploy-layout.json", {"environment": {"request": "TEST_DEPLOY_REQUEST"}})
    result = invoke("scripts/deploy_local.ps1", "-Launch", "-CheckOnly")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(executable="../x.exe"), "plain file or directory names"),
    (lambda d: d["runtime"].update(directory="a/b"), "plain file or directory names"),
    (lambda d: d["runtime"].update(prefix="worker"), "end with a hyphen"),
    (lambda d: d["acceptance"].update(revision_stage="missing"), "inconsistent"),
    (lambda d: d["acceptance"]["allowed_unverified"].update(other="x"), "inconsistent"),
    (lambda d: d["acceptance"]["allowed_unverified"].update(real_extraction="Missing audio"),
     "cannot be allowed UNVERIFIED"),
    (lambda d: d.update(schema_version=2), "plain file or directory names"),
])
def test_release_layout_refuses_unsafe_or_inconsistent_values(tmp_path, change, message):
    data = json.loads((ROOT / "gates/deploy-layout.json").read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "deploy-layout.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        gate.load_layout(path)


def test_release_layout_matches_the_acceptance_harness():
    source = (ROOT / "tests/acceptance/run_acceptance.py").read_text(encoding="utf-8")
    # Stage names are partly built at run time (dpi_<scale>), so only the fixed reason is compared.
    assert LAYOUT["acceptance"]["allowed_unverified"]["drop"] in source
    assert f'"{LAYOUT["acceptance"]["revision_stage"]}"' in source
