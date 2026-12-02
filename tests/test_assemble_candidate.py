"""Assemble a candidate from synthetic build outputs in temporary directories."""

import importlib.util
import json
import os
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a" * 40
TIP = "b" * 40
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
LAYOUT_BLOB = gate.git_blob_id(LAYOUT_BYTES)
CATALOG = gate.parse_layout(LAYOUT_BYTES)["models"]["catalog"]


@pytest.fixture
def inputs(tmp_path, monkeypatch):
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

    def git(path, *args):
        assert path == repo
        if args == ("ls-tree", COMMIT, "--", gate.LAYOUT_PATH):
            return f"100644 blob {LAYOUT_BLOB}\t{gate.LAYOUT_PATH}\n".encode()
        if args == ("cat-file", "blob", LAYOUT_BLOB):
            return LAYOUT_BYTES
        if args == ("show", f"{COMMIT}:{CATALOG}"):
            return catalog.encode()
        if args == ("rev-parse", "--verify", "refs/heads/main^{commit}"):
            return TIP.encode()
        if args[:2] == ("rev-parse", "--verify"):
            return args[2].split("^", 1)[0].encode()
        if args == ("merge-base", "--is-ancestor", COMMIT, TIP):
            return b""
        pytest.fail(f"Unexpected git command: {args}")

    monkeypatch.setattr(gate, "git", git)
    return repo, exe, worker, models, tmp_path / "out" / "candidate"


def run(inputs, output=None):
    repo, exe, worker, models, default = inputs
    return assemble.assemble(repo, COMMIT, exe, worker, models, output or default)


def test_assembles_a_candidate_that_freezes(inputs):
    repo, exe, worker, _, output = inputs
    result = run(inputs)
    assert result["worker"] == WORKER
    assert (output / "audio-next.exe").read_bytes() == exe.read_bytes()
    runtime = output / "runtime" / WORKER
    assert sorted(p.relative_to(runtime).as_posix() for p in runtime.rglob("*") if p.is_file()) == [
        "Lib/site.py", "manifest.json", "python.exe"]
    model = output / "models" / "fake" / "model.bin"
    assert model.stat().st_nlink == 1
    freeze.freeze(repo, output, COMMIT, WORKER, None)
    assert gate.load(output / gate.MANIFEST)["worker"]["name"] == WORKER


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


def test_worker_name_mismatch_is_refused(inputs):
    worker, output = inputs[2], inputs[4]
    path = worker / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["name"] = "worker-" + "d" * 12
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Worker manifest name"):
        run(inputs)
    assert not output.exists()


def test_changed_model_is_refused_and_output_removed(inputs):
    models, output = inputs[3], inputs[4]
    (models / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        run(inputs)
    assert not output.exists()
