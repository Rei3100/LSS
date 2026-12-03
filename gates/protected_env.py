"""Resolve protection settings shared by the installed gates and checkout tools."""

import os
from pathlib import Path

NAMES = frozenset({
    "DEPLOY_GATE_HOME", "PRIVATE_ROOT", "PUBLISH_DENYLIST", "REPO_ROOT", "COOKIE_ROOT", "CI_REPO",
    "GITHUB_REPOSITORY",
})


class ConflictError(ValueError):
    """Both names of a protected setting are configured inconsistently."""


def _normal(name, value):
    if name == "GITHUB_REPOSITORY":
        return value.lower()
    if os.name == "nt":
        # The extended/device namespaces do not follow ordinary Win32 path normalization.
        if value.replace("/", "\\").startswith(("\\\\?\\", "\\\\.\\")):
            return value
        path = os.path.normcase(os.path.abspath(value)).rstrip("\\")
    else:
        # On POSIX, resolving '..' lexically could hide a different path through a symlink.
        path = str(Path(value).absolute())
    # A consumer that expands "~" can distinguish it from a literal directory named "~".
    return path, value.startswith("~")


def get(name, env=None, default=None):
    """Compare nonempty aliases without exposing their values; preserve the chosen spelling."""
    if name not in NAMES:
        raise KeyError(name)
    source = os.environ if env is None else env
    new_name, old_name = "DEVENV_" + name, "LSS_" + name
    new, old = source.get(new_name), source.get(old_name)
    if new and old and new != old:
        try:
            same = _normal(name, new) == _normal(name, old)
        except (OSError, ValueError):
            raise ConflictError(f"Cannot compare {new_name} and {old_name}") from None
        if not same:
            raise ConflictError(f"{new_name} and {old_name} name different values; "
                                "set only one of them or give both the same value")
    return new or old or default
