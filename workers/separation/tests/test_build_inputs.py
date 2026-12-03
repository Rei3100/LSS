import hashlib
import json
from pathlib import Path
import re
import zipfile

from scripts import fetch_vendor, verify_build_inputs


ROOT = Path(__file__).resolve().parents[1]


def test_build_installs_only_hash_locked_dependencies():
    script = (ROOT.parents[1] / "scripts/build_worker_runtime.ps1").read_text(encoding="utf-8")
    commands = script.replace("`\n", "").splitlines()
    assert "pip compile" not in script
    assert "'requirements-win-x64.lock'" in script
    install, build = [line for line in commands if "Invoke-Uv pip install " in line]
    assert "--no-deps" in install
    assert "--require-hashes --requirement $lock" in install
    assert "--only-binary ':all:'" in install
    assert "--no-deps" in build and "--no-build-isolation $project" in build
    assert re.search(r"verification = \$verification\s", script)


def test_build_verification_records_all_pinned_inputs(tmp_path, monkeypatch):
    project = tmp_path / "project"
    runtime = tmp_path / "runtime"
    tools = tmp_path / "ffmpeg"
    for folder in (project / "an_separation", runtime, tools):
        folder.mkdir(parents=True)
    lock = runtime / "requirements-win-x64.lock"
    lock.write_bytes(b"requirements fixture")
    pins = json.loads((ROOT / "an_separation/runtime_pins.json").read_text(encoding="utf-8"))
    for relative in pins["ffmpeg"]["executables"]:
        name = Path(relative).name
        data = name.encode()
        (tools / name).write_bytes(data)
        pins["ffmpeg"]["executables"][relative] = hashlib.sha256(data).hexdigest()
    (project / "an_separation/runtime_pins.json").write_text(json.dumps(pins), encoding="utf-8")
    contents = b"# pinned upstream source\n"
    blobs = {"fixture.py": fetch_vendor.blob_id(contents)}
    monkeypatch.setattr(fetch_vendor, "MANIFEST", blobs)
    archive = tmp_path / "msst.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr(fetch_vendor.PREFIX + "fixture.py", contents)

    sha = "a" * 40
    record = verify_build_inputs.verify_build_inputs(project, runtime, tools, sha, archive)

    assert record == {
        "candidate_sha": sha,
        "python": pins["python"],
        "dependency_lock": {"path": lock.name, "sha256": hashlib.sha256(lock.read_bytes()).hexdigest()},
        "ffmpeg": pins["ffmpeg"],
        "msst": {"commit": fetch_vendor.COMMIT, "source": fetch_vendor.ARCHIVE_URL, "blob_oids": blobs},
    }
    assert (project / "vendor/msst/models/fixture.py").read_bytes() == contents
    for relative, expected in record["ffmpeg"]["executables"].items():
        assert hashlib.sha256((runtime / relative).read_bytes()).hexdigest() == expected
