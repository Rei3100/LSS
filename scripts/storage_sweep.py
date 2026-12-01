"""Inspect approved development storage and optionally remove expired caches."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time

POLICY = json.loads(Path(__file__).with_name("storage_policy.json").read_text(encoding="utf-8"))["development_sweep"]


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


def running_tools():
    if os.name != "nt":
        return []
    command = (
        "$ErrorActionPreference = 'Stop'; "
        "Get-CimInstance Win32_Process -Property Name, CommandLine, ProcessId | "
        "Where-Object { $_.Name -match '^(cargo|rustc|pytest)\\.exe$' -or "
        "($_.ProcessId -ne $PID -and $_.CommandLine -match '\\bpytest\\b') } | "
        "Select-Object -ExpandProperty Name"
    )
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, check=True, timeout=30,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    return result.stdout.splitlines()


def inventory(*, root=None, now=None, apply=False):
    configured = root is None
    if configured:
        value = os.environ.get(POLICY["root_env"], "")
        if not value:
            yield {"path": POLICY["root_env"], "status": "error" if apply else "unavailable",
                   "reason": f"{POLICY['root_env']} is not set"}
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
    tools = []
    if apply:
        try:
            tools = running_tools()
        except (OSError, subprocess.SubprocessError):
            yield {"path": str(root), "status": "error", "error": "Could not check running development tools"}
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
                    eligible = (rule.get("days") is not None and age >= rule["days"]
                                and not has_link and not has_git and real_directory(path)
                                and path.resolve() not in protected)
                    status = "would_delete" if eligible else "kept"
                    if eligible and apply and tools:
                        status = "active"
                    elif eligible and apply:
                        # Recheck the candidate and its ancestors before removing it.
                        if (not real_directory(path)
                                or path.resolve() in registered_worktrees()
                                or measure(path) != (size, newest, False, False)):
                            status = "changed"
                        elif running_tools():
                            status = "active"
                        elif not real_directory(path):
                            status = "changed"
                        else:
                            shutil.rmtree(path)
                            status = "deleted"
                    yield {"path": str(path), "bytes": size, "age_days": round(age, 2),
                           "contains_link": has_link, "status": status}
                except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
                    yield {"path": str(path), "status": "error", "error": str(exc)}
        except OSError as exc:
            yield {"path": str(parent), "status": "error", "error": str(exc)}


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    failed = False
    for row in inventory(apply=args.apply):
        print(json.dumps(row))
        failed |= row["status"] == "error"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
