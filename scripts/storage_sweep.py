"""Inspect development storage and archive worktrees."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, suppress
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
WORKTREE_ARCHIVES = ".retired"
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


def retirement_command(command, *, cwd=None, env=None, check=True, timeout=30):
    return subprocess.run(
        command, cwd=cwd, env=env, capture_output=True, check=check, timeout=timeout,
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
        ["gh", "pr", "list", "--state", "merged", "--base", "main", "--head", branch,
         "--json", "number,headRefOid,headRefName,baseRefName", "--limit", "5"],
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


def worktree_link_matches(link, target, *, prefix=b""):
    try:
        info = link.lstat()
        if linked(info) or not stat.S_ISREG(info.st_mode):
            return False
        content = link.read_bytes().rstrip(b"\r\n")
        if not content.startswith(prefix) or len(content) == len(prefix):
            return False
        destination = link.parent / os.fsdecode(content[len(prefix):])
        return destination.resolve(strict=True) == target.resolve(strict=True)
    except (OSError, ValueError, RuntimeError):
        return False


def retire_worktree(path, *, repo, github=False, check=False):
    """Move an eligible linked worktree to its archive with Git."""
    path = Path(os.path.abspath(path))
    env = retirement_environment()
    errors = (OSError, subprocess.SubprocessError, ValueError)

    def kept(reason, **details):
        return {"path": str(path), "status": "kept", "reason": reason, **details}

    def git(directory, *args, check=True, timeout=30):
        return retirement_command(["git", "-C", str(directory), *args], env=env, check=check, timeout=timeout)

    def registration_at_path():
        listing = git(repo, "worktree", "list", "--porcelain", "-z").stdout
        return worktree_registration(path, listing)

    def git_root_is(directory):
        # Per-worktree config such as core.worktree can point Git at another directory.
        try:
            top = os.fsdecode(git(directory, "rev-parse", "--show-toplevel").stdout).strip()
            return bool(top) and os.path.samestat(os.stat(top), os.stat(directory))
        except errors:
            return False

    def dirty():
        if not git_root_is(path):
            return kept("dirty", detail="worktree_root_mismatch")
        # An absolute core.worktree would still name the old path after the move.
        try:
            if git(path, "config", "--get", "core.worktree", check=False).returncode != 1:
                return kept("dirty", detail="core_worktree_set")
        except errors:
            return kept("dirty", detail="config_unavailable")
        # Borrowed objects can reach into this worktree by quoted paths, junctions or chains that a check
        # cannot follow reliably, so a repository that borrows objects at all is left alone.
        try:
            common = Path(os.fsdecode(git(path, "rev-parse", "--git-common-dir").stdout).strip())
            info = (path / common if not common.is_absolute() else common) / "objects" / "info"
            if any(os.path.lexists(info / name) for name in ("alternates", "http-alternates")):
                return kept("dirty", detail="alternates_present")
        except errors:
            return kept("dirty", detail="alternates_unavailable")
        try:
            if git(path, "status", "--porcelain", "--untracked-files=all").stdout:
                return kept("dirty")
        except errors:
            return kept("dirty", detail="status_unavailable")
        try:
            entries = git(path, "ls-files", "-v", "-z").stdout
        except errors:
            return kept("dirty", detail="index_flags_unavailable")
        for entry in entries.split(b"\0"):
            # Git uses lowercase for assume-unchanged and S for skip-worktree.
            if entry[:1].islower() or entry.startswith(b"S "):
                return kept("index_flags", item=os.fsdecode(entry[2:]))
        return None

    def inspect():
        try:
            size, _, has_link, has_git = measure(path, allow_root_gitfile=True)
        except (OSError, RecursionError):
            return None, kept("contains_link", detail="link_check_unavailable")
        if has_git:
            return None, kept("contains_nested_git")
        if has_link:
            return None, kept("contains_link")

        try:
            ignored = git(path, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z").stdout
        except errors:
            return None, kept("ignored_content", detail="ignored_list_unavailable")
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
            return None, kept("ignored_content", items=items)
        return size, None

    def check_use():
        try:
            processes = running_processes()
        except errors:
            return kept("process_list_unavailable")
        target = os.path.normcase(str(path)).casefold()
        for process in processes:
            references = [process["ExecutablePath"]]
            # The current command already passed the working-directory check.
            if process["ProcessId"] != os.getpid():
                references.append(process["CommandLine"])
            if any(value and target in os.path.normcase(value).casefold() for value in references):
                return kept("in_use")
        try:
            if worktree_paths_in_use(path, env=env):
                return kept("in_use")
        except errors:
            return kept("process_paths_unavailable")
        return None

    try:
        registration, detail = registration_at_path()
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

    if path.parent.name.casefold() == WORKTREE_ARCHIVES:
        return kept("already_archived")

    if blocked := dirty():
        return blocked

    try:
        merged = git(path, "merge-base", "--is-ancestor", head, "refs/heads/main", check=False).returncode == 0
        if not merged and github:
            pulls = merged_pull_requests(repo, branch)
            merged = (isinstance(pulls, list) and len(pulls) == 1 and isinstance(pulls[0], dict)
                      and pulls[0].get("headRefOid") == head and pulls[0].get("baseRefName") == "main")
    except errors:
        merged = False
    if not merged:
        return kept("not_merged_or_unchecked")

    _, blocked = inspect()
    if blocked:
        return blocked
    if blocked := check_use():
        return blocked
    if blocked := dirty():
        return blocked
    try:
        updated, detail = registration_at_path()
        if updated is None:
            return kept("not_registered", detail=detail or "registration_changed")
        if updated != registration:
            return kept("not_merged_or_unchecked", detail="registration_changed")
        if not os.path.samestat(original, path.lstat()):
            return kept("not_registered", detail="worktree_directory_changed")
    except errors:
        return kept("not_registered", detail="registration_unavailable")
    size, blocked = inspect()
    if blocked:
        return blocked
    try:
        gitdir = Path(os.fsdecode(git(path, "rev-parse", "--absolute-git-dir").stdout.rstrip(b"\r\n")))
    except errors:
        return kept("not_registered", detail="registration_unavailable")
    registration_gitdir = gitdir / "gitdir"
    if not gitdir.is_absolute() or not worktree_link_matches(registration_gitdir, path / ".git"):
        return kept("not_registered", detail="registration_unavailable")
    # Git rewrites both link files during the move; a read-only one breaks it halfway.
    # Opening for append (without writing) also detects an ACL that denies writes.
    for link in (path / ".git", registration_gitdir):
        try:
            os.close(os.open(link, os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0)))
        except PermissionError:
            return kept("dirty", detail="link_file_read_only")
        except OSError:
            return kept("dirty", detail="link_file_unavailable")
    if check:
        return {"path": str(path), "status": "would_archive", "bytes": size}
    result = {"path": str(path), "branch": branch, "head": head, "bytes": size}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = path.parent / WORKTREE_ARCHIVES / f"{path.name}-{stamp}"
    archive_gitfile = archive / ".git"
    if os.name == "nt":
        # Git for Windows reads at most MAX_PATH by default; the archive path is longer.
        try:
            tracked = git(path, "ls-files", "-z").stdout.split(b"\0")
        except errors:
            return kept("archive_path_too_long", detail="tracked_list_unavailable")
        # Windows counts UTF-16 code units; the archive's own .git file must fit too.
        names = [os.fsdecode(item) for item in tracked if item] + [".git"]
        longest = max(len(str(archive / name).encode("utf-16-le")) // 2 for name in names)
        if longest >= WINDOWS_MAX_PATH:
            return kept("archive_path_too_long", longest=longest)

    def inconsistent_links():
        issues = []
        if not worktree_link_matches(registration_gitdir, archive_gitfile):
            issues.append("The registration's gitdir file does not point to the archive's .git file")
        if not worktree_link_matches(archive_gitfile, gitdir, prefix=b"gitdir: "):
            issues.append("The archive's .git file does not point to the original registration")
        return issues

    move_errors = {}
    try:
        archive.parent.mkdir(exist_ok=True)
        with pinned_directory(archive.parent):
            if os.path.lexists(archive):
                raise FileExistsError(f"Archive path already exists: {archive}")
            # Let Git finish updating its registration even if the move is slow.
            # A locked registration is not pruned by a concurrent `git gc` while the move is half done.
            git(repo, "worktree", "lock", "--reason", "storage sweep is archiving this worktree", str(path))
            try:
                try:
                    git(repo, "worktree", "move", "--force", "--force", str(path), str(archive), timeout=None)
                except errors as error:
                    move_errors["move_error"] = worktree_error(error)
                    if not os.path.lexists(archive) and os.path.lexists(path):
                        return kept("archive_move_failed", detail=move_errors["move_error"])

                result["archive_path"] = str(archive)
                try:
                    moved_original = os.path.samestat(original, archive.lstat())
                except OSError:
                    moved_original = False
                if not moved_original:
                    return {**result, **move_errors, "status": "error",
                            "error": "Could not find the original worktree at the archive path"}

                def failed(error, **details):
                    # Put the worktree back where it was rather than leave an unusable archive.
                    restored = False
                    try:
                        if not os.path.lexists(path):
                            os.rename(archive, path)
                            with suppress(*errors):
                                git(repo, "worktree", "repair", str(path))
                            restored = (worktree_link_matches(registration_gitdir, path / ".git")
                                        and git_root_is(path))
                    except OSError as rename_error:
                        details["restore_error"] = str(rename_error)
                    return {**result, **move_errors, **details, "status": "error", "error": error,
                            "restored": restored}

                issues = inconsistent_links()
                if issues:
                    try:
                        git(repo, "worktree", "repair", str(archive))
                    except errors as error:
                        move_errors["repair_error"] = worktree_error(error)
                    issues = inconsistent_links()
                if issues:
                    return failed("Git worktree links are inconsistent after archiving",
                                  registration_path=str(gitdir), inconsistencies=issues)
                # Per-worktree config such as core.worktree can still name the old path.
                if not git_root_is(archive):
                    return failed("Git cannot use the archived worktree")
                # The objects HEAD needs must still be readable from the archive.
                try:
                    git(archive, "cat-file", "-e", "HEAD^{commit}")
                    git(archive, "status", "--porcelain")
                except errors:
                    return failed("Git cannot read the archived worktree's objects")
            finally:
                # The registration keeps its folder name, so its lock file is found wherever the worktree is.
                # It stays locked when it names a folder that is gone, so no prune removes it before repair.
                if worktree_link_matches(registration_gitdir, archive / ".git") and os.path.lexists(archive)                         or worktree_link_matches(registration_gitdir, path / ".git") and os.path.lexists(path):
                    with suppress(OSError):
                        (gitdir / "locked").unlink()
    except errors as error:
        return kept("archive_move_failed", detail=worktree_error(error))
    return {**result, "status": "archived"}


def worktree_error(error):
    if isinstance(error, subprocess.CalledProcessError):
        lines = os.fsdecode(error.stderr or b"").splitlines()
        if lines:
            return lines[0]
    return str(error)


WINDOWS_MAX_PATH = 260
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
    mode.add_argument("--retire-worktree", action="append", metavar="PATH",
                      help="Archive an unused worktree whose branch has been merged")
    parser.add_argument("--github", action="store_true", help="Check merged pull requests on GitHub")
    parser.add_argument("--check", action="store_true", help="Preview worktree archiving")
    args = parser.parse_args(argv)
    paths = args.retire_worktree
    if (args.github or args.check) and not paths:
        parser.error("--github and --check require --retire-worktree")
    if paths:
        repo = Path(__file__).resolve().parent.parent
        failed = False
        for path in paths:
            row = retire_worktree(path, repo=repo, github=args.github, check=args.check)
            print(json.dumps(row))
            failed |= row["status"] == "error"
        return int(failed)
    if args.run_pytest is not None:
        if any(arg.split("=", 1)[0] == "--retire-worktree" for arg in args.run_pytest):
            parser.error("--run-pytest cannot be combined with worktree archiving")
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
