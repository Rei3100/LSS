"""Inspect approved development storage and optionally remove expired caches."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

try:
    from . import devenv_vars
    from .dev_state import dev_state_root
except ImportError:
    import devenv_vars
    from dev_state import dev_state_root

POLICY = json.loads(Path(__file__).with_name("storage_policy.json").read_text(encoding="utf-8"))["development_sweep"]
RUN_RECORD_DIR = "storage-sweep-runs"
RUN_RECORD_LIMIT = 30
RUN_RECORD_NAME = re.compile(r"\d{8}T\d{6}\.\d{6}Z-(apply|check)-[0-9a-f]{32}\.jsonl", re.ASCII)


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def real_directory(path):
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            return False
        if linked(info) or not stat.S_ISDIR(info.st_mode):
            return False
    return True


def measure(path):
    info = path.lstat()
    has_git = path.name.casefold() == ".git"
    if linked(info):
        return 0, info.st_mtime, True, has_git
    if not stat.S_ISDIR(info.st_mode):
        return info.st_size, info.st_mtime, False, has_git
    size, newest, has_link = 0, info.st_mtime, False
    for child in path.iterdir():
        count, modified, child_link, child_git = measure(child)
        size += count
        newest = max(newest, modified)
        has_link |= child_link
        has_git |= child_git
    return size, newest, has_link, has_git


def registered_worktrees():
    repo = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        env.pop(name, None)

    def read_git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, check=True,
            timeout=30, env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        ).stdout

    common = os.fsdecode(read_git("rev-parse", "--path-format=absolute", "--git-common-dir").rstrip(b"\r\n"))
    if not Path(common).is_absolute():
        raise ValueError("Git did not return an absolute common directory")
    fields = read_git("--git-dir", common, "worktree", "list", "--porcelain", "-z").split(b"\0")
    paths = [Path(os.fsdecode(field[len(b"worktree "):])) for field in fields if field.startswith(b"worktree ")]
    if not paths or any(not path.is_absolute() for path in paths):
        raise ValueError("Git did not return absolute worktree paths")
    protected = set()
    for path in paths:
        resolved = path.resolve()
        protected.update((path, *path.parents, resolved, *resolved.parents))
    return protected


OWNER_MARKER = ".storage-owner"
OWNED_PATTERN = r"pytest-owned-[a-z0-9_]+"
PYTEST_PARENT = Path("temp")


@contextmanager
def pinned_directory(path):
    """On Windows keep each validated ancestor open without delete sharing."""
    if os.name != "nt":
        if not real_directory(path):
            raise ValueError("Expected a real directory")
        yield
        return

    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_directory = kernel.CreateFileW
    open_directory.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                               wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                               wintypes.HANDLE)
    open_directory.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    invalid = ctypes.c_void_p(-1).value
    handles = []
    try:
        for part in (*reversed(path.parents), path):
            # Share read/write, open existing, directory support + open reparse point.
            handle = open_directory(str(part), 1, 3, None, 3, 0x02200000, None)
            if handle == invalid:
                raise ctypes.WinError(ctypes.get_last_error())
            handles.append(handle)
            info = part.lstat()
            if linked(info) or not stat.S_ISDIR(info.st_mode):
                raise ValueError("Expected a real directory")
        yield
    finally:
        for handle in reversed(handles):
            kernel.CloseHandle(handle)


@contextmanager
def storage_lock(parent):
    with pinned_directory(parent):
        lock = parent / ".storage.lock"
        try:
            info = lock.lstat()
        except FileNotFoundError:
            pass
        else:
            if linked(info) or not stat.S_ISREG(info.st_mode):
                raise ValueError("Invalid storage lock file")
        with lock.open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    if error.errno != 13:
                        raise
                    yield False
                else:
                    yield True
            else:
                import fcntl
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    yield False
                else:
                    yield True


def ownership_identity(info):
    return f"pytest-basetemp-v1 {info.st_dev} {info.st_ino}\n".encode("ascii")


def ownership_record(path):
    return ownership_identity(path.lstat())


def verified_owner(parent, path):
    if parent.name != PYTEST_PARENT.name or not re.fullmatch(OWNED_PATTERN, path.name):
        return None
    marker = path / OWNER_MARKER
    try:
        info = marker.lstat()
    except FileNotFoundError:
        return None
    if linked(info) or not stat.S_ISREG(info.st_mode) or info.st_size > 128:
        return None
    record = marker.read_bytes()
    return record if record == ownership_record(path) else None


def owned_output(parent, path):
    return verified_owner(parent, path) is not None


def run_pytest(root, args):
    with pinned_directory(root):
        parent = root / PYTEST_PARENT
        parent.mkdir(exist_ok=True)
        with storage_lock(parent) as acquired:
            if not acquired:
                raise ValueError("Test output storage is busy; retry")
            output = Path(tempfile.mkdtemp(prefix="pytest-owned-", dir=parent))
            result = subprocess.run(
                [sys.executable, "-m", "pytest", *args, "--basetemp", str(output / "pytest")],
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if result.returncode == 0 and real_directory(output / "pytest"):
                with (output / OWNER_MARKER).open("xb") as marker:
                    marker.write(ownership_record(output))
            return result.returncode


def delete_owned(parent, path, snapshot):
    with storage_lock(parent) as acquired:
        if not acquired:
            return {"status": "active"}
        if not real_directory(path) or path.resolve() in registered_worktrees():
            return {"status": "changed"}
        record = verified_owner(parent, path)
        if record is None or measure(path) != snapshot:
            return {"status": "changed"}

        renamed = parent / f".storage-delete-{uuid4().hex}"
        path.rename(renamed)
        try:
            info = renamed.lstat()
            verified = (not linked(info) and stat.S_ISDIR(info.st_mode)
                        and ownership_identity(info) == record and measure(renamed) == snapshot)
        except OSError:
            verified = False
        if not verified:
            try:
                try:
                    path.lstat()
                except FileNotFoundError:
                    renamed.rename(path)
                else:
                    raise FileExistsError(path)
            except OSError:
                return {"status": "error", "error": "Could not verify or restore renamed output",
                        "renamed_path": str(renamed)}
            return {"status": "error", "error": "Renamed output could not be verified and was restored"}
        try:
            shutil.rmtree(renamed)
        except OSError:
            return {"status": "error", "error": "Could not remove renamed output",
                    "renamed_path": str(renamed)}
        return {"status": "deleted"}


def inventory(*, root=None, now=None, apply=False):
    configured = root is None
    if configured:
        value = devenv_vars.get(POLICY["root_env"], default="")
        if not value:
            yield {"path": devenv_vars.label(POLICY["root_env"]), "status": "error" if apply else "unavailable",
                   "reason": f"{devenv_vars.label(POLICY['root_env'])} is not set"}
            return
        root = Path(value)
    if configured and os.name != "nt":
        yield {"path": str(root), "status": "error" if apply else "unavailable",
               "reason": "The configured development volumes are available only on Windows"}
        return
    if configured and root.drive.upper() != "D:":
        raise ValueError("The sweep is limited to drive D:")
    if ".." in root.parts or not root.is_absolute():
        raise ValueError("Expected an absolute storage root")
    try:
        protected = registered_worktrees()
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        yield {"path": str(root), "status": "error", "error": "Could not check registered Git worktrees"}
        return
    now = time.time() if now is None else now
    for rule in POLICY["locations"]:
        relative = Path(rule["path"])
        if relative.anchor or ".." in relative.parts:
            raise ValueError(f"Storage location must stay under the configured root: {relative}")
        parent = root / relative
        try:
            if not real_directory(parent):
                yield {"path": str(parent), "status": "missing_or_link"}
                continue
            for path in sorted(parent.iterdir()):
                if "pattern" in rule and not re.fullmatch(rule["pattern"], path.name):
                    continue
                try:
                    size, newest, has_link, has_git = measure(path)
                    age = max(0, (now - newest) / 86400)
                    eligible = (rule.get("owned") == "pytest" and rule.get("days") is not None
                                and age >= rule["days"] and not has_link and not has_git
                                and real_directory(path) and path.resolve() not in protected
                                and owned_output(parent, path))
                    result = {"status": "would_delete" if eligible else "kept"}
                    if eligible and apply:
                        result = delete_owned(parent, path, (size, newest, False, False))
                    yield {"path": str(path), "bytes": size, "age_days": round(age, 2),
                           "contains_link": has_link, **result}
                except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
                    yield {"path": str(path), "status": "error", "error": "Could not inspect or remove output"}
        except OSError:
            yield {"path": str(parent), "status": "error", "error": "Could not inspect storage location"}


def space():
    rows, warnings = {}, []
    for drive, minimum in POLICY["minimum_free_gb"].items():
        try:
            free = shutil.disk_usage(f"{drive}:/").free
        except OSError:
            free = None
        rows[drive] = {"free_bytes": free, "minimum_free_gb": minimum}
        if free is not None and free < minimum * 10**9:
            warnings.append(f"{drive}: free space {free / 10**9:.1f} GB is below {minimum} GB")
    return rows, warnings


def sweep_run_records(state_root, *, mode=None):
    """List sweep records newest first without following links in the record directory."""
    directory = Path(state_root).resolve() / RUN_RECORD_DIR
    if not real_directory(directory):
        return []
    records = []
    for path in directory.iterdir():
        match = RUN_RECORD_NAME.fullmatch(path.name)
        if not match or (mode is not None and mode != match[1]):
            continue
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode) and not linked(info):
            records.append(path)
    return sorted(records, reverse=True)


def run_sweep(*, apply):
    mode = "apply" if apply else "check"
    state_root = dev_state_root().resolve()
    directory = state_root / RUN_RECORD_DIR
    directory.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"{started}-{mode}-{uuid4().hex}.jsonl"
    counts = Counter()
    with pinned_directory(directory), path.open("x", encoding="utf-8", buffering=1, newline="\n") as record:
        def save(row):
            line = json.dumps(row)
            record.write(line + "\n")
            counts[row["status"]] += 1
            return line

        try:
            for row in inventory(apply=apply):
                line = save(row)
                if sys.stdout is not None:
                    print(line)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            save({"status": "error", "error": message})
            if sys.stderr is not None:
                print(message, file=sys.stderr)

        try:
            for expired in sweep_run_records(state_root)[RUN_RECORD_LIMIT:]:
                if expired != path:
                    expired.unlink(missing_ok=True)
        except OSError as error:
            save({"path": str(directory), "status": "error", "error": f"Could not prune sweep records: {error}"})

        exit_code = int(counts["error"] > 0)
        record.write(json.dumps({"type": "summary", "mode": mode, "counts": dict(counts),
                                 "exit_code": exit_code}) + "\n")
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--run-pytest", nargs=argparse.REMAINDER, metavar="PYTEST_ARGS",
                      help="Run pytest with its own temporary output under the development root")
    args = parser.parse_args(argv)
    if args.run_pytest is not None:
        root = Path(devenv_vars.get(POLICY["root_env"], default=""))
        if os.name != "nt" or root.drive.upper() != "D:" or not root.is_absolute() or ".." in root.parts:
            parser.error("An absolute development root on drive D: is required")
        try:
            return run_pytest(root, args.run_pytest)
        except (OSError, ValueError) as error:
            parser.error(error.strerror if isinstance(error, OSError) else str(error))
    return run_sweep(apply=args.apply)


if __name__ == "__main__":
    raise SystemExit(main())
