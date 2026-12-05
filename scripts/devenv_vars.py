"""Read development-environment variables under their new and former names.

The development environment is shared by more than one product, so its
variables move from the ``LSS_`` prefix to ``DEVENV_``. During the transition
both names are read: the new name first, then the former one. When both are
set to different values, a variable that decides where protected state lives
stops the caller instead of picking one; the others use the new name.
Processes started by the environment receive both names.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gates import protected_env
from gates.protected_env import ConflictError

NEW_PREFIX = "DEVENV_"
OLD_PREFIX = "LSS_"

NAMES = frozenset({
    "PRIVATE_ROOT", "DEV_STATE", "STATE_DIR", "TEST_MODE", "PROTECTED_STATE_ROOTS",
    "WORK_ROOT", "C_WORK_ROOT", "STRATA_API_KEY", "STRATA_PROFILE", "STRATA_PIN",
    "OWNED_PROCESS_JOB", "DEVMEM_RERANK_SUPERVISED",
    "BATCH_POLL", "MIN_COMMIT_HEADROOM_GB", "MIN_FREE_RAM_GB", "QUIET_CPU_ONE_CORE_DUTY",
    "STORAGE_RESERVATION", "STORAGE_POLICY", "STORAGE_POLICY_JSON", "DEV_UNCAP_IDLE_CPU",
    "DEV_STORAGE_JOB", "IN_PROCESS_JOB_WATCH_TIMEOUT_SECONDS", "GPU_RUN_BASE_INTERPRETER",
    "DEPLOY_GATE_HOME", "FREE_SEARCH_MCP",
})
PROTECTED = frozenset({
    "PRIVATE_ROOT", "DEV_STATE", "STATE_DIR", "TEST_MODE", "PROTECTED_STATE_ROOTS",
    "WORK_ROOT", "C_WORK_ROOT", "STORAGE_RESERVATION", "STORAGE_POLICY", "STORAGE_POLICY_JSON",
    "DEPLOY_GATE_HOME",
    # These two decide which Windows Job or supervisor a local-AI worker trusts.
    "OWNED_PROCESS_JOB", "DEVMEM_RERANK_SUPERVISED",
})
PATH_LISTS = frozenset({"PROTECTED_STATE_ROOTS"})
PATHS = frozenset({
    "PRIVATE_ROOT", "DEV_STATE", "STATE_DIR", "WORK_ROOT", "C_WORK_ROOT", "STORAGE_POLICY",
    "DEPLOY_GATE_HOME", "FREE_SEARCH_MCP",
})


def label(name: str) -> str:
    """The name to show in messages: the new name with the former one."""
    _check(name)
    return f"{NEW_PREFIX}{name} ({OLD_PREFIX}{name})"


def get(name: str, env: Mapping[str, str] | None = None, default: str | None = None) -> str | None:
    _check(name)
    if name in protected_env.NAMES:
        return protected_env.get(name, env, default)
    source = os.environ if env is None else env
    new = source.get(NEW_PREFIX + name)
    old = source.get(OLD_PREFIX + name)
    if new is not None and old is not None and name in PROTECTED and _normal(name, new) != _normal(name, old):
        # The values are not shown: they may be private paths.
        raise ConflictError(f"{NEW_PREFIX}{name} and {OLD_PREFIX}{name} name different values; "
                            "set only one of them or give both the same value")
    if new is not None:
        return new
    if old is not None:
        return old
    return default


def contains(name: str, env: Mapping[str, str] | None = None) -> bool:
    return get(name, env) is not None


def set_both(env: MutableMapping[str, str], name: str, value: str) -> MutableMapping[str, str]:
    """Give a child process the value under both names."""
    _check(name)
    env[NEW_PREFIX + name] = value
    env[OLD_PREFIX + name] = value
    return env


def pop_both(env: MutableMapping[str, str], name: str) -> None:
    _check(name)
    env.pop(NEW_PREFIX + name, None)
    env.pop(OLD_PREFIX + name, None)


def mirror(env: MutableMapping[str, str]) -> MutableMapping[str, str]:
    """Give every variable set under one name the same value under the other.

    A protected variable whose two names disagree stops here, before a child
    process could see either value.
    """
    for name in sorted(NAMES):
        value = get(name, env)
        if value is not None:
            set_both(env, name, value)
    return env


def child_env(base: Mapping[str, str] | None = None, **values: str) -> dict[str, str]:
    env = mirror(dict(os.environ if base is None else base))
    for name, value in values.items():
        set_both(env, name, value)
    return env


def _check(name: str) -> None:
    if name not in NAMES:
        raise KeyError(f"Not a development-environment variable: {name}")


def _normal(name: str, value: str) -> object:
    if name in PATHS:
        return _path(value)
    if name in PATH_LISTS:
        # Readers strip each item of a list, so the comparison does too.
        return tuple(_path(item.strip()) for item in value.split(os.pathsep) if item.strip())
    return value


def _path(value: str) -> str:
    # Surrounding spaces are kept: callers use the value as given, so a value
    # that differs only by spaces is a different path.
    return os.path.normcase(os.path.normpath(value)) if value else ""


def main(argv=None) -> int:
    """Print a variable's value, for procedures that need it before Python runs."""
    import sys
    args = sys.argv[1:] if argv is None else argv
    # Only locations are printed; keys and job identities stay inside the processes that use them.
    if len(args) != 1 or args[0] not in PATHS:
        print("usage: devenv_vars.py NAME, where NAME is one of " + ", ".join(sorted(PATHS)), file=sys.stderr)
        return 2
    try:
        value = get(args[0])
    except ConflictError as exc:
        print(exc, file=sys.stderr)
        return 3
    if value is None:
        print(f"{label(args[0])} is not set", file=sys.stderr)
        return 1
    print(value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
