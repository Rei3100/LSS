"""Assemble a candidate from synthetic build outputs in temporary directories."""

import importlib.util
import json
import os
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
WORKER_DIGEST = "c" * 64
WORKER = "worker-" + WORKER_DIGEST[:12]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


assemble = load("assemble_candidate")
freeze = load("freeze_candidate")
gate = assemble.gate
LAYOUT_BYTES = (ROOT / gate.LAYOUT_PATH).read_bytes()
CATALOG = gate.parse_layout(LAYOUT_BYTES)["models"]["catalog"]


def commit_tree(repo, tree, message, *parents):
    return gate.git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "-c", "commit.gpgsign=false", "commit-tree", tree, *parents,
                    "-m", message).decode().strip()


@pytest.fixture
def inputs(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    build = tmp_path / "build"
    build.mkdir()
    exe = build / "built-app.exe"
    exe.write_bytes(b"synthetic application")
    worker = tmp_path / "worker build"
    (worker / "Lib").mkdir(parents=True)
    (worker / "python.exe").write_bytes(b"synthetic runtime")
    (worker / "Lib" / "site.py").write_bytes(b"synthetic module")
    manifest = {"name": WORKER, "runtime_sha256": WORKER_DIGEST,
                "sha256": {name: gate.sha(worker / name) for name in ("python.exe", "Lib/site.py")}}
    (worker / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    models = tmp_path / "models"
    (models / "fake").mkdir(parents=True)
    for name in ("fake/model.bin", "fake/config.yaml", "tokenizer.json", "unlisted.bin"):
        (models / name).write_bytes(name.encode())
    # A shared source file is allowed; the candidate copy must still be independent.
    os.link(models / "fake/model.bin", tmp_path / "model-link.bin")
    catalog = f'''
[models.fake]
path = "fake/model.bin"
sha256 = "{gate.sha(models / 'fake/model.bin')}"
config = {{ path = "fake/config.yaml", sha256 = "{gate.sha(models / 'fake/config.yaml')}" }}
assets = {{ tokenizer = {{ path = "tokenizer.json", sha256 = "{gate.sha(models / 'tokenizer.json')}" }} }}
'''

    gate.git(repo, "init", "--template=", "--object-format=sha1", "-b", "main")
    for path, contents in ((gate.LAYOUT_PATH, LAYOUT_BYTES), (CATALOG, catalog.encode())):
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    gate.git(repo, "add", "--", gate.LAYOUT_PATH, CATALOG)
    tree = gate.git(repo, "write-tree").decode().strip()
    commit = commit_tree(repo, tree, "Source")
    tip = commit_tree(repo, tree, "Main tip", "-p", commit)
    gate.git(repo, "update-ref", "refs/heads/main", tip)
    return repo, exe, worker, models, tmp_path / "out" / "candidate", commit


def run(inputs, output=None, *, source=None):
    repo, exe, worker, models, default, commit = inputs
    return assemble.assemble(repo, source or commit, exe, worker, models, output or default)


def test_assembles_a_candidate_that_freezes(inputs, capsys):
    repo, exe, worker, models, output, commit = inputs
    assemble.main(["--repo", str(repo), "--commit", commit, "--exe", str(exe),
                   "--worker", str(worker), "--models", str(models), "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    assert result["worker"] == WORKER
    assert (output / "audio-next.exe").read_bytes() == exe.read_bytes()
    runtime = output / "runtime" / WORKER
    assert sorted(p.relative_to(runtime).as_posix() for p in runtime.rglob("*") if p.is_file()) == [
        "Lib/site.py", "manifest.json", "python.exe"]
    model = output / "models" / "fake" / "model.bin"
    assert model.stat().st_nlink == 1
    freeze.freeze(repo, output, commit, WORKER, None)
    assert gate.load(output / gate.MANIFEST)["worker"]["name"] == WORKER


def test_unintegrated_commit_is_refused_before_creating_output(inputs):
    repo, _, _, _, output, commit = inputs
    tree = gate.git(repo, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    unintegrated = commit_tree(repo, tree, "Unintegrated", "-p", commit)
    with pytest.raises(ValueError, match="ancestor of the recorded main"):
        run(inputs, source=unintegrated)
    assert not output.parent.exists()


def test_unlisted_models_are_not_copied(inputs):
    output = inputs[4]
    run(inputs)
    copied = sorted(p.relative_to(output / "models").as_posix()
                    for p in (output / "models").rglob("*") if p.is_file())
    assert copied == ["fake/config.yaml", "fake/model.bin", "tokenizer.json"]


def test_empty_output_is_accepted(inputs, tmp_path):
    output = tmp_path / "empty"
    output.mkdir()
    run(inputs, output)
    assert (output / "audio-next.exe").is_file()


def test_non_empty_output_is_refused(inputs, tmp_path):
    output = tmp_path / "used"
    output.mkdir()
    (output / "keep.txt").write_bytes(b"existing")
    with pytest.raises(ValueError, match="not empty"):
        run(inputs, output)
    assert [p.name for p in output.iterdir()] == ["keep.txt"]


def test_competing_assembly_cannot_remove_the_candidate(inputs, monkeypatch):
    output = inputs[4]
    output.mkdir(parents=True)
    copy_new = assemble.copy_new
    refusals = []

    def copy_with_competitor(original, target):
        monkeypatch.setattr(assemble, "copy_new", copy_new)
        try:
            run(inputs)
        except ValueError as error:
            refusals.append(str(error))
        copy_new(original, target)

    monkeypatch.setattr(assemble, "copy_new", copy_with_competitor)
    run(inputs)
    assert len(refusals) == 1
    assert (output / "audio-next.exe").read_bytes() == inputs[1].read_bytes()
    assert (output / "models" / "tokenizer.json").is_file()
    assert sorted(path.name for path in output.iterdir()) == ["audio-next.exe", "models", "runtime"]


def test_nested_assembly_cannot_remove_the_enclosing_candidate(inputs, monkeypatch):
    output = inputs[4]
    nested = output / "nested"
    copy_new = assemble.copy_new
    refusals = []

    def copy_with_nested(original, target):
        monkeypatch.setattr(assemble, "copy_new", copy_new)
        try:
            run(inputs, nested)
        except ValueError as error:
            refusals.append(str(error))
        copy_new(original, target)

    monkeypatch.setattr(assemble, "copy_new", copy_with_nested)
    run(inputs)
    assert len(refusals) == 1 and "Another assembly is running" in refusals[0]
    assert not nested.exists()
    assert sorted(path.name for path in output.iterdir()) == ["audio-next.exe", "models", "runtime"]


def test_output_inside_a_finished_candidate_is_refused(inputs):
    output = inputs[4]
    run(inputs)
    with pytest.raises(ValueError, match="another reserved output"):
        run(inputs, output / "models" / "nested")
    assert not (output / "models" / "nested").exists()


def test_nested_run_that_created_models_first_does_not_break_the_enclosing_run(inputs, monkeypatch):
    output = inputs[4]
    copy_new = assemble.copy_new

    def copy_after_nested_parent(original, target):
        monkeypatch.setattr(assemble, "copy_new", copy_new)
        # A nested run passed its first check before the reservation and created its parent directory.
        (output / "models").mkdir()
        copy_new(original, target)

    monkeypatch.setattr(assemble, "copy_new", copy_after_nested_parent)
    run(inputs)
    assert sorted(path.name for path in output.iterdir()) == ["audio-next.exe", "models", "runtime"]


def test_repo_subdirectory_still_keeps_candidates_outside_the_checkout(inputs, capsys):
    repo, exe, worker, models, _, commit = inputs
    (repo / "scripts").mkdir()
    output = repo / "candidate"
    with pytest.raises(SystemExit):
        assemble.main(["--repo", str(repo / "scripts"), "--commit", commit, "--exe", str(exe),
                       "--worker", str(worker), "--models", str(models), "--output", str(output)])
    assert "outside the checkout" in capsys.readouterr().err
    assert not output.exists()


def test_output_inside_worker_build_is_refused_before_copying(inputs, monkeypatch):
    output = inputs[2] / "nested" / "candidate"

    def copy_new(*args):
        pytest.fail("Assembly began copying into the worker build")

    monkeypatch.setattr(assemble, "copy_new", copy_new)
    with pytest.raises(ValueError, match="inside the worker build"):
        run(inputs, output)
    assert not output.parent.exists()


def test_output_under_junction_is_refused_before_mkdir(inputs, tmp_path, monkeypatch):
    target = tmp_path / "junction-target"
    target.mkdir()
    link = tmp_path / "junction"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    mkdir = Path.mkdir
    created = []

    def record_mkdir(path, *args, **kwargs):
        created.append(path)
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", record_mkdir)
    with pytest.raises(ValueError, match="Link or reparse point"):
        run(inputs, link / "new-parent" / "candidate")
    assert (created, list(target.iterdir())) == ([], [])


def test_worker_name_mismatch_is_refused(inputs):
    worker, output = inputs[2], inputs[4]
    path = worker / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["name"] = "worker-" + "d" * 12
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Worker manifest name"):
        run(inputs)
    assert not output.exists()


@pytest.mark.parametrize("existing", [False, True])
def test_changed_model_is_refused_and_output_cleaned(inputs, existing):
    models, output = inputs[3], inputs[4]
    if existing:
        output.mkdir(parents=True)
    (models / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        run(inputs)
    if existing:
        assert list(output.iterdir()) == []
    else:
        assert not output.parent.exists()
