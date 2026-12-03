"""Inspect approved development storage and optionally remove expired caches."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
except ImportError:
    import devenv_vars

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


def measure(path, *, allow_root_gitfile=False):
    def visit(directory, info, allow_gitfile=False):
        has_git = directory.name.casefold() == ".git"
        if linked(info):
            return 0, info.st_mtime, True, has_git
        if not stat.S_ISDIR(info.st_mode):
            return info.st_size, info.st_mtime, False, has_git
        size, newest, has_link = 0, info.st_mtime, False
        bare_entries = set()
        for child in directory.iterdir():
            child_info = child.lstat()
            name = os.path.normcase(child.name)
            regular = stat.S_ISREG(child_info.st_mode)
            if name == os.path.normcase("HEAD") and regular:
                bare_entries.add("HEAD")
            elif name in ("objects", "refs") and stat.S_ISDIR(child_info.st_mode):
                bare_entries.add(name)
            count, modified, child_link, child_git = visit(child, child_info)
            size += count
            newest = max(newest, modified)
            has_link |= child_link
            if child_git and not (allow_gitfile and name == ".git" and regular and not child_link):
                has_git = True
        return size, newest, has_link, has_git or len(bare_entries) == 3

    return visit(path, path.lstat(), allow_root_gitfile)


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


def retirement_command(command, *, cwd=None, env=None, check=True):
    return subprocess.run(
        command, cwd=cwd, env=env, capture_output=True, check=check, timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def retirement_environment():
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
                 "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
                 "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS", "GIT_GRAFT_FILE",
                 "GIT_NAMESPACE", "GIT_REPLACE_REF_BASE", "GIT_SHALLOW_FILE", "GH_REPO"):
        env.pop(name, None)
    env.update(GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1", GIT_OPTIONAL_LOCKS="0",
               GH_PROMPT_DISABLED="1")
    return env


def merged_pull_requests(repo, branch):
    result = retirement_command(
        ["gh", "pr", "list", "--state", "merged", "--head", branch,
         "--json", "number,headRefOid,headRefName", "--limit", "5"],
        cwd=repo, env=retirement_environment(),
    )
    return json.loads(result.stdout)


def running_processes():
    if os.name != "nt":
        raise OSError("Process listing is unavailable on this platform")
    result = retirement_command([
        "powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
        "ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_Process -ErrorAction Stop | "
        "Select-Object ProcessId,ExecutablePath,CommandLine)",
    ], env=retirement_environment())
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and {"ProcessId", "ExecutablePath", "CommandLine"} <= row.keys()
        and type(row["ProcessId"]) is int
        and all(row[key] is None or isinstance(row[key], str) for key in ("ExecutablePath", "CommandLine"))
        for row in rows
    ):
        raise ValueError("Unexpected process list")
    return rows


def worktree_paths_in_use(path, *, env):
    probe = Path(__file__).with_name("worktree_path_usage.py").resolve()
    result = retirement_command([sys.executable, "-I", str(probe), str(path)], env=env)
    state = result.stdout.strip()
    if state not in (b"clear", b"in_use"):
        raise ValueError("Unexpected worktree path usage result")
    return state == b"in_use"


def worktree_registration(path, listing):
    for index, record in enumerate(listing.split(b"\0\0")):
        fields = dict(field.split(b" ", 1) if b" " in field else (field, b"")
                      for field in record.split(b"\0") if field)
        if b"worktree" not in fields or Path(os.fsdecode(fields[b"worktree"])) != path:
            continue
        if b"bare" in fields:
            return None, "bare"
        if index == 0:
            return None, "main_worktree"
        if b"locked" in fields:
            return None, "locked"
        if b"prunable" in fields:
            return None, "prunable"
        branch = fields.get(b"branch", b"")
        if b"detached" in fields or not branch.startswith(b"refs/heads/"):
            return None, "detached"
        if not fields.get(b"HEAD"):
            return None, "missing_head"
        return (os.fsdecode(branch[len(b"refs/heads/"):]), os.fsdecode(fields[b"HEAD"])), None
    return None, None


def retire_worktree(path, *, repo, github=False, check=False):
    """Check a registered linked worktree and let Git remove it when eligible."""
    path = Path(os.path.abspath(path))
    env = retirement_environment()
    errors = (OSError, subprocess.SubprocessError, ValueError)

    def kept(reason, **details):
        return {"path": str(path), "status": "kept", "reason": reason, **details}

    def failed(message, **details):
        return {"path": str(path), "status": "error", "error": message, **details}

    def git(directory, *args, check=True):
        return retirement_command(["git", "-C", str(directory), *args], env=env, check=check)

    def dirty(directory):
        try:
            if git(directory, "status", "--porcelain", "--untracked-files=all").stdout:
                return kept("dirty")
        except errors:
            return kept("dirty", detail="status_unavailable")
        return None

    def inspect(directory):
        try:
            size, _, has_link, has_git = measure(directory, allow_root_gitfile=True)
        except (OSError, RecursionError):
            return 0, kept("contains_link", detail="link_check_unavailable")
        if has_git:
            return 0, kept("contains_nested_git")
        if has_link:
            return 0, kept("contains_link")

        try:
            ignored = git(directory, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z").stdout
        except errors:
            return 0, kept("ignored_content", detail="ignored_list_unavailable")
        names = set(POLICY["worktree_regenerable"])
        suffixes = tuple(POLICY["worktree_regenerable_suffixes"])
        items = []
        for raw in ignored.split(b"\0"):
            if raw:
                item = os.fsdecode(raw)
                name = item.rstrip("/").rsplit("/", 1)[-1]
                if name not in names and not name.endswith(suffixes):
                    items.append(item)
                    if len(items) == 10:
                        break
        if items:
            return 0, kept("ignored_content", items=items)
        return size, None

    def check_use(directory):
        try:
            processes = running_processes()
        except errors:
            return kept("process_list_unavailable")
        targets = {os.path.normcase(str(candidate)).casefold() for candidate in (path, directory)}
        for process in processes:
            references = [process["ExecutablePath"]]
            # The current command already passed the working-directory check.
            if process["ProcessId"] != os.getpid():
                references.append(process["CommandLine"])
            if any(value and any(target in os.path.normcase(value).casefold() for target in targets)
                   for value in references):
                return kept("in_use")
        try:
            if worktree_paths_in_use(directory, env=env):
                return kept("in_use")
        except errors:
            return kept("process_paths_unavailable")
        return None

    try:
        listing = git(repo, "worktree", "list", "--porcelain", "-z").stdout
        registration, detail = worktree_registration(path, listing)
        if registration is None:
            return kept("not_registered", detail=detail) if detail else kept("not_registered")
        if Path.cwd().resolve().is_relative_to(path):
            return kept("not_registered", detail="current_directory")
        if not real_directory(path):
            return kept("not_registered", detail="missing_or_linked_directory")
        original = path.lstat()
    except errors:
        return kept("not_registered", detail="registration_unavailable")
    branch, head = registration

    if blocked := dirty(path):
        return blocked

    try:
        merged = git(path, "merge-base", "--is-ancestor", head, "refs/heads/main", check=False).returncode == 0
        if not merged and github:
            pulls = merged_pull_requests(repo, branch)
            merged = (isinstance(pulls, list) and len(pulls) == 1 and isinstance(pulls[0], dict)
                      and pulls[0].get("headRefOid") == head)
    except errors:
        merged = False
    if not merged:
        return kept("not_merged_or_unchecked")

    size, blocked = inspect(path)
    if blocked:
        return blocked
    if blocked := check_use(path):
        return blocked
    if check:
        return {"path": str(path), "status": "would_remove", "bytes": size}

    # Rename on the same volume so writes through the old path cannot reach the
    # directory being removed. Keep Git's path unchanged during the checks.
    quarantine = path.with_name(f".worktree-retire-{uuid4().hex}")
    try:
        path.rename(quarantine)
    except PermissionError:
        return kept("in_use", detail="quarantine_move_unavailable")
    except OSError:
        return failed("Could not move worktree before rechecking")

    def restore(result, *, repair=False):
        try:
            # In particular, preserve a new directory a writer created at the old path.
            if os.path.lexists(path):
                raise FileExistsError(path)
            quarantine.rename(path)
        except OSError:
            try:
                if real_directory(quarantine):
                    git(repo, "worktree", "repair", str(quarantine))
            except errors:
                return failed("Could not restore or register moved worktree", quarantine_path=str(quarantine))
            return failed("Could not restore moved worktree", quarantine_path=str(quarantine))
        if repair:
            try:
                git(repo, "worktree", "repair", str(path))
            except errors:
                return failed("Restored worktree directory but could not repair its Git registration")
        return result

    try:
        if not real_directory(quarantine) or not os.path.samestat(original, quarantine.lstat()):
            return restore(kept("not_registered", detail="worktree_directory_changed"))
    except OSError:
        return restore(kept("not_registered", detail="worktree_directory_changed"))
    # Check for handles that survived the rename before reading the contents again.
    if blocked := check_use(quarantine):
        return restore(blocked)
    if blocked := dirty(quarantine):
        return restore(blocked)
    size, blocked = inspect(quarantine)
    if blocked:
        return restore(blocked)

    try:
        git(repo, "worktree", "repair", str(quarantine))
        listing = git(repo, "worktree", "list", "--porcelain", "-z").stdout
        updated, detail = worktree_registration(quarantine, listing)
    except errors:
        return restore(failed("Could not register moved worktree"), repair=True)
    if updated is None:
        return restore(kept("not_registered", detail=detail or "registration_unavailable"), repair=True)
    if updated != registration:
        return restore(kept("not_merged_or_unchecked"), repair=True)

    try:
        retirement_command(["git", "-c", "core.longpaths=true", "-C", str(repo),
                            "worktree", "remove", str(quarantine)], env=env)
    except subprocess.CalledProcessError as error:
        lines = os.fsdecode(error.stderr or b"").splitlines()
        return restore(failed(lines[0] if lines else "Git worktree remove failed"), repair=True)
    except (OSError, subprocess.SubprocessError):
        return restore(failed("Git worktree remove could not complete"), repair=True)
    return {"path": str(path), "status": "removed", "branch": branch, "head": head, "bytes": size}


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--run-pytest", nargs=argparse.REMAINDER, metavar="PYTEST_ARGS",
                      help="Run pytest with its own temporary output under the development root")
    mode.add_argument("--retire-worktree", action="append", metavar="PATH",
                      help="Remove an unused worktree whose branch has been merged")
    parser.add_argument("--github", action="store_true", help="Check merged pull requests on GitHub")
    parser.add_argument("--check", action="store_true", help="Report eligible worktrees without removing them")
    args = parser.parse_args(argv)
    if (args.github or args.check) and not args.retire_worktree:
        parser.error("--github and --check require --retire-worktree")
    if args.retire_worktree:
        repo = Path(__file__).resolve().parent.parent
        failed = False
        for path in args.retire_worktree:
            row = retire_worktree(path, repo=repo, github=args.github, check=args.check)
            print(json.dumps(row))
            failed |= row["status"] == "error"
        return int(failed)
    if args.run_pytest is not None:
        if any(arg.split("=", 1)[0] == "--retire-worktree" for arg in args.run_pytest):
            parser.error("--run-pytest and --retire-worktree are mutually exclusive")
        root = Path(devenv_vars.get(POLICY["root_env"], default=""))
        if os.name != "nt" or root.drive.upper() != "D:" or not root.is_absolute() or ".." in root.parts:
            parser.error("An absolute development root on drive D: is required")
        try:
            return run_pytest(root, args.run_pytest)
        except (OSError, ValueError) as error:
            parser.error(error.strerror if isinstance(error, OSError) else str(error))
    failed = False
    for row in inventory(apply=args.apply):
        print(json.dumps(row))
        failed |= row["status"] == "error"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
