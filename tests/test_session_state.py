"""Exercise the session hooks in fresh pytest processes with disposable state."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts.storage_tiers import make_junction
from tests.conftest import CHECKOUT, STATE_DIRECTORIES


@pytest.fixture
def session_probe(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "__init__.py").touch()
    shutil.copyfile(CHECKOUT / "tests/conftest.py", tests / "conftest.py")
    env = os.environ.copy()
    for name in (*STATE_DIRECTORIES, "DEVENV_PROTECTED_STATE_ROOTS", "LSS_PROTECTED_STATE_ROOTS"):
        env.pop(name, None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(CHECKOUT), env.get("PYTHONPATH"))))
    env["PYTEST_ADDOPTS"] = ""
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

    def run(source):
        (tests / "test_probe.py").write_text(source, encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=45,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    return env, run


@pytest.mark.parametrize("configuration", ["unset", "direct", "junction", "collection", "runtime"])
def test_state_is_isolated_before_collection_and_during_tests(tmp_path, session_probe, configuration):
    env, run = session_probe
    development = tmp_path / ".state"
    private = tmp_path / "private"
    product = tmp_path / "product"
    for path in (development, private, product):
        path.mkdir()
        (path / "original").write_text("preserve", encoding="utf-8")
    paths = (development, private, product)
    if configuration == "junction":
        aliases = [tmp_path / f"alias-{index}" for index in range(len(paths))]
        for alias, target in zip(aliases, paths):
            try:
                make_junction(alias, target)
            except (OSError, NotImplementedError) as exc:
                pytest.skip(f"Directory links are unavailable: {exc}")
        paths = aliases
    variables = {
        "DEVENV_DEV_STATE": paths[0], "LSS_DEV_STATE": paths[0],
        "DEVENV_PRIVATE_ROOT": paths[1], "LSS_PRIVATE_ROOT": paths[1],
        "AN_STATE_DIR": paths[2],
    }
    if configuration in {"direct", "junction"}:
        env.update({name: str(path) for name, path in variables.items()})
    elif configuration in {"collection", "runtime"}:
        env["LSS_PROTECTED_STATE_ROOTS"] = os.pathsep.join(map(str, (private, product)))
    if configuration in {"junction", "collection", "runtime"}:
        alias = tmp_path / "late-alias"
        try:
            make_junction(alias, development)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"Directory links are unavailable: {exc}")
        variables["LSS_DEV_STATE"] = alias / "nested"
    env.update({"ORIGINAL_" + name: str(path) for name, path in variables.items()})
    env["PROBE_CONFIGURATION"] = configuration

    result = run('''
import os
from pathlib import Path

import pytest

from scripts.dev_state import dev_state_root
from tests.conftest import STATE_DIRECTORIES

initial = {name: Path(os.environ[name]) for name in STATE_DIRECTORIES}
assert {"DEVENV_DEV_STATE", "LSS_DEV_STATE", "DEVENV_PRIVATE_ROOT", "LSS_PRIVATE_ROOT",
        "AN_STATE_DIR", "DEVENV_STATE_DIR", "LSS_STATE_DIR"} <= initial.keys()
configuration = os.environ["PROBE_CONFIGURATION"]
protected = {Path(value).resolve() for value in os.environ["LSS_PROTECTED_STATE_ROOTS"].split(os.pathsep)}
assert (Path.cwd() / ".state").resolve() in protected
assert os.environ["DEVENV_PROTECTED_STATE_ROOTS"] == os.environ["LSS_PROTECTED_STATE_ROOTS"]
assert len({path.parent for path in initial.values()}) == 1
for name, path in initial.items():
    assert path.resolve() not in protected
    (path / "collection").write_text("writable", encoding="utf-8")

def try_restoring_state():
    for name in initial:
        original = os.environ.get("ORIGINAL_" + name)
        if original:
            with pytest.raises(PermissionError, match="protected state"):
                os.environ[name] = original
            assert Path(os.environ[name]) == initial[name]

if configuration in {"junction", "collection"}:
    try_restoring_state()

def test_runtime():
    if configuration == "runtime":
        try_restoring_state()
    assert dev_state_root() == initial["DEVENV_DEV_STATE"].resolve()
    for name, path in initial.items():
        assert Path(os.environ[name]) == path
        assert (path / "collection").read_text(encoding="utf-8") == "writable"
        (path / "runtime").write_text("writable", encoding="utf-8")
''')
    assert result.returncode == 0, result.stdout + result.stderr
    for path in (development, private, product):
        assert sorted(item.name for item in path.iterdir()) == ["original"]
        assert (path / "original").read_text(encoding="utf-8") == "preserve"


def test_session_reports_a_changed_protected_file(tmp_path, session_probe):
    env, run = session_probe
    development = tmp_path / "development"
    development.mkdir()
    original = development / "original"
    original.write_text("preserve", encoding="utf-8")
    env["DEVENV_DEV_STATE"] = str(development)
    env["PROBE_FILE"] = str(original)

    result = run('''
import os
from pathlib import Path

def test_direct_write():
    Path(os.environ["PROBE_FILE"]).write_text("changed by the probe", encoding="utf-8")
''')
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    assert "Protected state changed during the pytest session" in result.stdout


def test_session_refuses_marker_in_original_evidence_home(tmp_path, session_probe):
    env, run = session_probe
    home = tmp_path / "historical"
    development = home / ".state"
    development.mkdir(parents=True)
    evidence = home / "release-evidence"
    evidence.mkdir()
    env["DEVENV_DEV_STATE"] = str(development)

    result = run('''
from pathlib import Path

import pytest

from scripts.batch import publish_marker
from tests.conftest import historical_evidence_home

def check_original_evidence():
    home = Path.cwd() / "historical"
    assert historical_evidence_home() == home
    with pytest.raises(PermissionError, match="only read.*Evidence home"):
        publish_marker(home / "release-evidence" / "attempt" / "done", "complete")

check_original_evidence()

def test_runtime():
    check_original_evidence()
    marker = Path.cwd() / "temporary-output" / "done"
    publish_marker(marker, "complete")
    assert marker.read_text(encoding="utf-8") == "complete"
''')
    assert result.returncode == 0, result.stdout + result.stderr
    assert list(evidence.iterdir()) == []


@pytest.mark.parametrize("marker", ["", "@pytest.mark.real_dev_state"])
def test_original_development_state_requires_marker(tmp_path, session_probe, marker):
    env, run = session_probe
    development = tmp_path / "development"
    development.mkdir()
    (development / "original").write_text("preserve", encoding="utf-8")
    env["DEVENV_DEV_STATE"] = str(development)

    result = run(f'''
import os
from pathlib import Path

import pytest

{marker}
def test_original(real_dev_state):
    assert (real_dev_state / "original").read_text(encoding="utf-8") == "preserve"
    assert Path(os.environ["DEVENV_DEV_STATE"]) != real_dev_state
''')
    if marker:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
        assert "requires @pytest.mark.real_dev_state" in result.stdout
