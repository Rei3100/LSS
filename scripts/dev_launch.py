"""Shared CPU policy for development launchers."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import subprocess

try:
    from . import devenv_vars, pc_state
except ImportError:
    import devenv_vars
    import pc_state


@dataclass(frozen=True)
class CpuPolicy:
    priority: int = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000)
    parallel_divisor: int = 2
    uncap_when_clear: bool = devenv_vars.get("DEV_UNCAP_IDLE_CPU") == "1"


CPU = CpuPolicy()


def creation_flags():
    return (subprocess.CREATE_NO_WINDOW | CPU.priority) if os.name == "nt" else 0


def parallel_limit():
    if CPU.uncap_when_clear:
        load = pc_state.observe_load()
        # Only lift the limit on a known clear reading. An elevated reading
        # keeps the cap while it is being classified or after it is sustained.
        if (load.get("cpu") is not None and "cpu" not in getattr(load, "incomplete", ())
                and load["cpu"] <= pc_state.RESOURCES["cpu"].threshold):
            return None
    return max(1, (os.cpu_count() or 1) // CPU.parallel_divisor)


def prepare(command, environment):
    env = dict(environment)
    limit = parallel_limit()
    if limit is None:
        return list(command), env
    cargo_jobs = env.get("CARGO_BUILD_JOBS", "")
    env["CARGO_BUILD_JOBS"] = str(min(int(cargo_jobs), limit) if cargo_jobs.isdecimal()
                                 and int(cargo_jobs) > 0 else limit)
    auto_workers = env.get("PYTEST_XDIST_AUTO_NUM_WORKERS", "")
    auto_limit = min(int(auto_workers), limit) if auto_workers.isdecimal() and int(auto_workers) > 0 else limit
    env["PYTEST_XDIST_AUTO_NUM_WORKERS"] = str(auto_limit)
    addopts = env.get("PYTEST_ADDOPTS", "")
    if addopts:
        try:
            options = shlex.split(addopts)
        except ValueError:
            options = []
        updated = options.copy()
        clamp_options(updated, 0, ("-n", "--numprocesses"), limit, auto_limit)
        if updated != options:
            env["PYTEST_ADDOPTS"] = shlex.join(updated)
    args = list(command)
    executable = Path(args[0]).stem.lower()
    if executable == "cargo":
        clamp_options(args, 1, ("-j", "--jobs"), limit)
    elif executable == "pytest":
        clamp_options(args, 1, ("-n", "--numprocesses"), limit, auto_limit)
    elif re.fullmatch(r"python(?:w|[0-9.]*)?|py", executable):
        for index, arg in enumerate(args[1:], 1):
            if arg in ("-c", "--"):
                break
            if arg == "-m":
                if args[index + 1:index + 2] == ["pytest"]:
                    clamp_options(args, index + 2, ("-n", "--numprocesses"), limit, auto_limit)
                break
            if not arg.startswith("-"):
                break
    return args, env


def clamp_options(args, start, options, limit, auto_limit=None):
    pattern = re.compile(r"(" + "|".join(map(re.escape, options)) + r")(=?)(.*)")
    for index in range(start, len(args)):
        if args[index] == "--":
            break
        match = pattern.fullmatch(args[index])
        if not match:
            continue
        flag, equals, value = match.groups()
        if value and flag.startswith("--") and not equals:
            continue
        target = index if value else index + 1
        if target >= len(args):
            continue
        value = value or args[target]
        replacement = auto_limit if value == "auto" and auto_limit is not None else limit
        if value in {"auto", "logical"} or (value.lstrip("-").isdecimal()
                                            and (int(value) > limit or int(value) < 0)):
            args[target] = f"{flag}{equals}{replacement}" if target == index else str(replacement)


@contextmanager
def in_process_policy(environment):
    """Apply the launch policy during a GPU job using the current interpreter."""
    previous = {name: os.environ.get(name) for name in ("CARGO_BUILD_JOBS", "PYTEST_XDIST_AUTO_NUM_WORKERS", "PYTEST_ADDOPTS")}
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetPriorityClass.argtypes = [ctypes.c_void_p]
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        handle = kernel.GetCurrentProcess()
        priority = kernel.GetPriorityClass(handle)
        if not priority or not kernel.SetPriorityClass(handle, CPU.priority):
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        for name in previous.keys() & environment.keys():
            os.environ[name] = environment[name]
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if os.name == "nt":
            kernel.SetPriorityClass(handle, priority)
