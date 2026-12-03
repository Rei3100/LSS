"""Keep pytest's state separate from the owner's state before collection."""

import os
from pathlib import Path
import stat
import tempfile

import pytest

from scripts import devenv_vars


STATE_DIRECTORIES = {
    "DEVENV_DEV_STATE": "development",
    "LSS_DEV_STATE": "development",
    "DEVENV_PRIVATE_ROOT": "private",
    "LSS_PRIVATE_ROOT": "private",
    "DEVENV_STATE_DIR": "product",
    "LSS_STATE_DIR": "product",
    "AN_STATE_DIR": "product",
    "AN_REPORTS_DIR": "reports",
    "AN_EVIDENCE_DIR": "evidence",
}
CHECKOUT = Path(__file__).resolve().parents[1]
ORIGINAL_DEV_STATE = pytest.StashKey[dict[str, str]]()
STATE_CONTROLS = {"DEVENV_TEST_MODE", "DEVENV_PROTECTED_STATE_ROOTS"}
_original_evidence_home = CHECKOUT


def historical_evidence_home():
    """Read existing Evidence from beside the original development state."""
    return _original_evidence_home


def _path_spellings(value):
    return Path(os.path.abspath(value)), Path(os.path.realpath(value))


def _protected_roots():
    values = [os.environ[name] for name in STATE_DIRECTORIES if os.environ.get(name)]
    for name in ("DEVENV_PROTECTED_STATE_ROOTS", "LSS_PROTECTED_STATE_ROOTS"):
        values.extend(path.strip() for path in os.environ.get(name, "").split(os.pathsep) if path.strip())
    values.append(CHECKOUT / ".state")
    if os.name == "nt":
        for variable, folder in (("APPDATA", "local.audio-next"), ("LOCALAPPDATA", "audio-next")):
            if os.environ.get(variable):
                values.append(Path(os.environ[variable]) / folder)
    return frozenset(path for value in values for path in _path_spellings(value))


def _inside_protected(value, roots):
    return any(path.is_relative_to(root) for path in _path_spellings(value) for root in roots)


def _listing(root):
    """Compare names and metadata without opening files or following directory links."""
    entries = {}
    pending = [root]
    while pending:
        path = pending.pop()
        try:
            info = path.lstat()
            entries[path] = (info.st_mode, info.st_size, info.st_mtime_ns, info.st_ino)
            if (stat.S_ISDIR(info.st_mode)
                    and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                pending.extend(path.iterdir())
        except FileNotFoundError:
            continue
        except PermissionError:
            entries[path] = "inaccessible"
    return entries


class _ProtectedState:
    def __init__(self, roots, listed):
        self.roots = roots
        # Background jobs of the development environment keep writing to the original state while tests run,
        # so a changed listing is reported, not failed; the environment redirection and the putenv guard are
        # what keep tests out of protected state. The private root is too large to list on every session.
        self.before = {root: _listing(root) for root in listed}
        self.putenv = os.putenv

    def guarded_putenv(self, key, value):
        # os.environ and direct os.putenv calls share this path in Python.
        if os.fsdecode(key).upper() in STATE_DIRECTORIES and value:
            if _inside_protected(os.fsdecode(value), self.roots):
                raise PermissionError("Tests cannot set a state directory inside protected state")
        self.putenv(key, value)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session):
        changed = [root for root, before in self.before.items() if _listing(root) != before]
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if changed and reporter is not None:
            reporter.write_line("Protected state changed during the pytest session (a test or another process): "
                                + ", ".join(map(str, changed)), yellow=True)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    global _original_evidence_home

    config.addinivalue_line(
        "markers", "real_dev_state: allow the real_dev_state fixture to read the original development state"
    )
    original = {name: os.environ[name] for name in ("DEVENV_DEV_STATE", "LSS_DEV_STATE") if name in os.environ}
    config.stash[ORIGINAL_DEV_STATE] = original
    state = original.get("DEVENV_DEV_STATE", original.get("LSS_DEV_STATE"))
    _original_evidence_home = Path(state).parent.absolute() if state else CHECKOUT

    private = frozenset(path for name in ("DEVENV_PRIVATE_ROOT", "LSS_PRIVATE_ROOT") if os.environ.get(name)
                        for path in _path_spellings(os.environ[name]))
    state_roots = _protected_roots()
    roots = state_roots.union(_path_spellings(historical_evidence_home()))
    temp_base = tempfile.gettempdir()
    if _inside_protected(temp_base, roots):
        raise pytest.UsageError("The pytest state directory must be outside protected state")
    guard = _ProtectedState(roots, state_roots - private)
    temporary = tempfile.TemporaryDirectory(prefix="pytest-state-", dir=temp_base)
    config.add_cleanup(temporary.cleanup)
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    for name, directory in STATE_DIRECTORIES.items():
        path = Path(temporary.name) / directory
        path.mkdir(exist_ok=True)
        patch.setenv(name, str(path))
    for prefix in ("DEVENV_", "LSS_"):
        patch.setenv(prefix + "TEST_MODE", "1")
        patch.setenv(prefix + "PROTECTED_STATE_ROOTS", os.pathsep.join(map(str, sorted(roots))))
    patch.setattr(os, "putenv", guard.guarded_putenv)
    config.pluginmanager.register(guard)


@pytest.fixture
def real_dev_state(request):
    if request.node.get_closest_marker("real_dev_state") is None:
        pytest.fail("The real_dev_state fixture requires @pytest.mark.real_dev_state")
    original = devenv_vars.get("DEV_STATE", request.config.stash[ORIGINAL_DEV_STATE])
    return Path(original).resolve() if original else CHECKOUT / ".state"


@pytest.fixture(autouse=True)
def _former_variable_names_only(monkeypatch):
    """Tests set and clear the former LSS_ names; inherited DEVENV_ copies would disagree.

    Development launchers give their children every environment variable under
    both names. A test that replaces only the former name would otherwise meet
    the parent's value under the new name and stop on the disagreement check.
    Tests of the new names set them explicitly after this runs.
    """
    for name in list(os.environ):
        if name.startswith("DEVENV_") and name not in STATE_DIRECTORIES and name not in STATE_CONTROLS:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def former_state_names_only(monkeypatch):
    """Allow tests of legacy callers to override just the former state names."""
    for name in (*STATE_DIRECTORIES, *STATE_CONTROLS):
        if name.startswith("DEVENV_"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def unconfigured_dev_state(monkeypatch):
    """Let a test-supplied checkout use its own .state fallback."""
    for name in ("DEVENV_DEV_STATE", "LSS_DEV_STATE"):
        monkeypatch.delenv(name, raising=False)
