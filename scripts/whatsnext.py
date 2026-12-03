"""Derive checkout/resume/environment state without changing it. Offline by default."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fnmatch import fnmatch
import glob
import importlib.util
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue, SimpleQueue
import re
import shutil
import stat
import subprocess
import sys
from threading import Thread
import time

try:
    from . import devenv_vars, pc_state, process_state
    from .env_check import check, gate_home, ROOT
    from .machine_config import load_config
    from .storage_sweep import inventory, linked, real_directory, space, sweep_run_records
except ImportError:
    # Run as a script (also under -I, which leaves the script folder off sys.path).
    script_dir = Path(__file__).resolve().parent
    sys.path[:0] = [str(script_dir), str(script_dir.parent)]
    import devenv_vars
    import pc_state
    import process_state
    from env_check import check, gate_home, ROOT
    from machine_config import load_config
    from storage_sweep import inventory, linked, real_directory, space, sweep_run_records

from gates import deploy_gated


DRAFT_KINDS = ("code", "test", "harness")
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
LOOKUP_TIMEOUT = 0.8


def command(root, args):
    try:
        proc = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=15,
                              creationflags=NO_WINDOW, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
        return proc.stdout if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def resume(private):
    if not private or not Path(private).is_absolute():
        return {"status": "UNKNOWN", "headings": []}
    try:
        # Only the leading resume block is read; prose never enters the output.
        with (Path(private) / "env-build/PROGRESS.md").open(encoding="utf-8") as stream:
            lines = []
            section_seen = False
            for _ in range(160):
                line = stream.readline()
                if not line:
                    break
                if line.startswith("## "):
                    if section_seen:
                        break
                    section_seen = True
                if line.startswith("#"):
                    lines.append(line.strip())
        return {"status": "PRESENT", "headings": lines}
    except FileNotFoundError:
        return {"status": "ABSENT", "headings": []}
    except (OSError, UnicodeError):
        return {"status": "UNKNOWN", "headings": []}


def gpu_state(root):
    path = root / "scripts/gpu_run.py"
    if not path.is_file():
        return {"status": "UNKNOWN"}
    try:
        spec = importlib.util.spec_from_file_location("lss_gpu_run_status", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # _holder() is descriptive metadata, not a lease probe. Never acquire a lease.
        return {"status": "UNKNOWN", "holder_metadata": module._holder(),
                "reason": "Metadata does not prove live lease ownership"}
    except (OSError, ImportError, AttributeError, ValueError):
        return {"status": "UNKNOWN"}


def _invalid(reason):
    return {"status": "INVALID", "reason": reason}


def _lookup(read, failure_reason, invalid=_invalid):
    """Bound each optional read without waiting for a blocked filesystem call on exit."""
    result = Queue()

    def run():
        try:
            result.put(read())
        except Exception:  # An optional observation must not stop snapshot or expose a private path.
            result.put(invalid(failure_reason))

    try:
        Thread(target=run, daemon=True).start()
        return result.get(timeout=LOOKUP_TIMEOUT)
    except Empty:
        return invalid("Lookup timed out")
    except RuntimeError:
        return invalid("Could not start lookup")


def _deployment_selection(env):
    home = gate_home(env)
    if home is None:
        if env.get("LSS_DEPLOY_GATE_HOME"):
            return _invalid("Gate directory must be an absolute path"), None
        return {"status": "UNKNOWN", "reason": "Gate directory is not configured"}, None
    try:
        home = deploy_gated.root_path(home)
        manifest = deploy_gated.load(deploy_gated.file_at(home, "gates-manifest.json"))
    except FileNotFoundError:
        return {"status": "UNKNOWN", "reason": "Installed gate manifest not found"}, None
    if manifest["schema_version"] != 2 or not Path(manifest["deploy_root"]).is_absolute():
        return _invalid("Invalid installed gate manifest"), None
    try:
        root = deploy_gated.root_path(manifest["deploy_root"])
        pointer = deploy_gated.file_at(root, "current.txt")
        # The gate writes a single bundle ID. Limit the read in case the file is malformed.
        with pointer.open(encoding="utf-8-sig") as stream:
            identity = stream.read(4097)
    except FileNotFoundError:
        return {"status": "UNKNOWN", "reason": "Deployment selection record not found"}, None
    if len(identity) > 4096:
        return _invalid("Deployment selection record is too large"), None
    identity = identity.strip()
    if not identity:
        return {"status": "ABSENT", "reason": "Deployment selection record is empty"}, None
    if not re.fullmatch(r"[0-9a-f]{64}", identity):
        return _invalid("Invalid selected bundle ID"), None
    return {"status": "PRESENT", "reason": "Deployment selection recorded", "bundle_id": identity}, (
        home, root, identity)


def _product_usage(selection, installed):
    if installed is None:
        if selection["status"] == "INVALID":
            return _invalid("Could not determine the selected executable")
        return {"status": "UNKNOWN", "reason": "No selected release identified"}
    home, root, identity = installed
    try:
        layout = deploy_gated.load_layout(deploy_gated.file_at(home, "deploy-layout.json"))
        release = deploy_gated.release_directory(root, identity)
        executable = deploy_gated.file_at(release, layout["executable"])
    except FileNotFoundError:
        return {"status": "UNKNOWN", "reason": "Installed layout or selected executable not found"}
    if executable in deploy_gated.running_executables():
        return {"status": "PRESENT", "reason": "Selected executable is running"}
    return {"status": "ABSENT", "reason": "Selected executable not found in process listing"}


def _evidence_resolution(env):
    value = env.get("AN_EVIDENCE_DIR")
    if not value:
        return {"status": "UNKNOWN", "reason": "AN_EVIDENCE_DIR is not set"}
    try:
        with os.scandir(value) as entries:
            first = next(entries, None)
    except FileNotFoundError:
        return {"status": "UNKNOWN", "reason": "Configured Evidence directory not found"}
    if first is None:
        return {"status": "ABSENT", "reason": "Configured Evidence directory is readable and empty"}
    return {"status": "PRESENT", "reason": "Configured Evidence directory is readable and contains entries"}


def snapshot(root=ROOT, environ=None, github=False):
    env = os.environ if environ is None else environ
    private_root = devenv_vars.get("PRIVATE_ROOT", env)
    devenv_vars.get("DEPLOY_GATE_HOME", env)
    status = command(root, ["git", "status", "--porcelain=v1", "-z"])
    worktrees_raw = command(root, ["git", "worktree", "list", "--porcelain"])
    worktrees = []
    for block in (worktrees_raw or "").strip().split("\n\n"):
        rows = dict(line.split(" ", 1) for line in block.splitlines() if " " in line)
        if "worktree" in rows:
            other = command(Path(rows["worktree"]), ["git", "status", "--porcelain=v1", "-z"])
            worktrees.append({"path": rows["worktree"], "head": rows.get("HEAD"),
                              "branch": rows.get("branch"),
                              "dirty": other != "" if other is not None else "UNKNOWN"})
    selection, installed = _lookup(lambda: _deployment_selection(env),
                                  "Deployment selection could not be read or is malformed",
                                  lambda reason: (_invalid(reason), None))
    result = {"checkout": {"head": (command(root, ["git", "rev-parse", "HEAD"]) or "").strip() or None,
                           "branch": (command(root, ["git", "branch", "--show-current"]) or "").strip() or None,
                           "dirty": status != "" if status is not None else "UNKNOWN"},
              "worktrees": worktrees, "resume": resume(private_root),
              "gpu": gpu_state(root), "environment": check(root, env),
              "github": {"status": "DISABLED"}, "deployed_version": selection,
              "product_usage": _lookup(lambda: _product_usage(selection, installed),
                                       "Selected executable or process listing could not be read"),
              "evidence_resolution": _lookup(lambda: _evidence_resolution(env),
                                             "Could not read the configured Evidence directory"),
              "disk_free_bytes": shutil.disk_usage(root).free}
    if github:
        result["github"] = {"status": "UNKNOWN"}
        if shutil.which("gh"):
            for kind in ("pr", "issue"):
                raw = command(root, ["gh", kind, "list", "--state", "open", "--json", "number,title,url"]
                              + (["--assignee", "@me"] if kind == "issue" else []))
                if raw is not None:
                    result["github"][kind] = json.loads(raw)
            if all(k in result["github"] for k in ("pr", "issue")):
                result["github"]["status"] = "PASS"
    return result


REPORT_NAME = re.compile(r"\d{8}-\d{6}(?:-\d{3})?")


def reports_root(env, product_file=None):
    """Where the product saves tester reports, as its product.json says; None when it has no reports."""
    try:
        product = json.loads(Path(product_file or ROOT / "product.json").read_text(encoding="utf-8"))
        reports = product["testerReports"]
        variable, relative = reports["environment"], reports["localAppData"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if env.get(variable):
        return Path(env[variable])
    if env.get("LOCALAPPDATA"):
        return Path(env["LOCALAPPDATA"]).joinpath(*relative.split("/"))
    return None


def report_folders(root):
    if root is None or not root.is_absolute() or ".." in root.parts:
        raise ValueError("The reports directory is not configured as an absolute local path")
    if os.name == "nt":
        import ctypes
        if not re.fullmatch(r"[A-Za-z]:", root.drive) or ctypes.windll.kernel32.GetDriveTypeW(
            ctypes.c_wchar_p(root.anchor)
        ) not in (2, 3):
            raise ValueError("The reports directory must be on a local volume")
    for part in (*reversed(root.parents), root):
        try:
            part.lstat()
        except FileNotFoundError:
            return []
        if not real_directory(part):
            raise ValueError("The reports directory has a link or a non-directory component")
    return [
        path for path in sorted(root.iterdir())
        if REPORT_NAME.fullmatch(path.name) and real_directory(path)
    ]


def unread_reports(root):
    unread = []
    try:
        for path in report_folders(root):
            try:
                (path / "read.marker").lstat()
            except FileNotFoundError:
                unread.append(str(path))
    except (OSError, ValueError) as error:
        reason = str(error) if isinstance(error, ValueError) else "Could not read the reports directory"
        return {"status": "UNKNOWN", "reason": reason}
    return {"unread_count": len(unread), "unread_folders": unread}


def mark_report_read(root, folder):
    supplied = Path(folder)
    candidate = supplied if supplied.is_absolute() else (root / supplied if root else None)
    if candidate is None or candidate not in report_folders(root):
        raise ValueError("Select a report folder under the configured reports directory")
    try:
        with (candidate / "read.marker").open("xb"):
            pass
    except FileExistsError:
        pass
    return candidate


def deferred_batches():
    pending = []
    for path in sorted(pc_state.state_directory().glob("pending-*.json")):
        entry = pc_state.read_state(path)
        if (not isinstance(entry, dict) or not all(key in entry for key in ("receipt", "step", "reason"))
                or process_state.observe(entry.get("owner")) != "RUNNING"):
            continue
        receipt = pc_state.read_state(Path(entry["receipt"]))
        if receipt and receipt.get("status") == "deferred" and receipt.get("owner") == entry["owner"]:
            pending.append({key: entry[key] for key in ("receipt", "step", "reason")})
    return pending


def delegation_check(delegations, ledger_rows, open_kinds):
    """Cloud drafts of a kind Strata could take, without a recorded local attempt or reason.

    ``delegations`` are rows of the private delegation record (``at``, ``job``, ``kind``, ``local``),
    ``ledger_rows`` the Strata ledger and ``open_kinds`` the kinds whose ledger gate admits a draft.
    A row without a string ``job`` and ``kind`` raises ValueError: the record is not readable.
    """
    unexplained = []
    for number, row in enumerate(delegations, 1):
        if not isinstance(row.get("job"), str) or not isinstance(row.get("kind"), str):
            raise ValueError(f"delegation record line {number} has no job or kind")
        if row["kind"] in open_kinds and not str(row.get("local") or "").strip():
            unexplained.append(row["job"])
    drafts = [row["at"] for row in ledger_rows if "reopen" not in row and isinstance(row.get("at"), str)]
    return {"last_local_draft": max(drafts) if drafts else None,
            "open_kinds": sorted(open_kinds), "unexplained_cloud_drafts": unexplained}


def read_rows(path):
    """JSON objects of a JSONL file; ``[]`` when it does not exist, ValueError when a line is unreadable."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return []
    rows = []
    for number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"line {number} is not an object")
        rows.append(row)
    return rows


def local_drafting(private, ledger, verdict):
    """Delegation check against the private record. A missing record means none was written yet."""
    if not private:
        raise ValueError("the private root is not set")
    record = Path(private) / "run" / "delegations.jsonl"
    if not record.exists():
        return {"status": "UNKNOWN", "reason": "no delegation record yet"}
    if not Path(ledger).exists():
        return {"status": "UNKNOWN", "reason": "the Strata ledger is not available"}
    kinds = {kind for kind in DRAFT_KINDS if verdict(kind)["state"] != "closed"}
    return {"status": "PASS", **delegation_check(read_rows(record), read_rows(ledger), kinds)}


def task_health(rows, now, max_age_hours):
    """Latest result and age of each watched scheduled task; a stale, failed or missing task is a warning."""
    health = []
    for row in rows:
        last = row.get("last_run")
        age = (now - last).total_seconds() / 3600 if last else None
        result = row.get("last_result")
        warning = (row.get("state") == "missing" or age is None or age > max_age_hours.get(row["name"], 26)
                   or result not in (0, None))
        health.append({"name": row["name"], "state": row.get("state"), "last_result": result,
                       "age_hours": round(age, 1) if age is not None else None, "warning": warning})
    return health


TASK_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$all = @{}
foreach ($task in @(ScheduledTasks\Get-ScheduledTask)) { $all[$task.TaskPath + $task.TaskName] = $task }
if ($all.Count -eq 0) { throw 'Task Scheduler returned no tasks' }
$out = foreach ($full in (ConvertFrom-Json $env:WHATSNEXT_TASKS)) {
  $t = $all[$full]
  if (-not $t) { @{name = $full; state = 'missing'}; continue }
  $i = $t | ScheduledTasks\Get-ScheduledTaskInfo
  @{name = $full; state = [string]$t.State; last_result = $i.LastTaskResult
    last_run = if ($i.LastRunTime -and $i.LastRunTime.Year -gt 2000) { $i.LastRunTime.ToUniversalTime().ToString('o') } else { $null }}
}
ConvertTo-Json -Compress -Depth 3 -InputObject @($out)
"""


def _run_pwsh(script, env):
    if not shutil.which("pwsh"):
        raise ValueError("pwsh is not available")
    proc = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
                          capture_output=True, text=True, timeout=30, env=env)
    if proc.returncode:
        raise ValueError("Task Scheduler query failed")
    return proc.stdout


def scheduled_tasks(names, runner=_run_pwsh):
    """Read watched tasks (full paths such as ``\\Folder\\Name``) through Get-ScheduledTaskInfo.

    Task names reach PowerShell through an environment variable, never through the script text.
    Raises when Task Scheduler cannot be read or answers for other tasks than those asked.
    """
    raw = runner(TASK_SCRIPT, {**os.environ, "WHATSNEXT_TASKS": json.dumps(list(names))})
    rows = json.loads(raw)
    if (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
            or [row.get("name") for row in rows] != list(names)):
        raise ValueError("Task Scheduler answered for other tasks")
    for row in rows:
        if row.get("last_run"):
            row["last_run"] = datetime.fromisoformat(row["last_run"].replace("Z", "+00:00")).astimezone(timezone.utc)
    return rows


def watched_tasks(state_root, runner=_run_pwsh):
    """Health of the tasks named in ``watched-tasks.json`` of the development state."""
    path = Path(state_root) / "watched-tasks.json"
    if not path.exists():
        return {"status": "UNKNOWN", "reason": "no watched-tasks.json"}
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    tasks = config.get("tasks") if isinstance(config, dict) else None
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("watched-tasks.json has no task list")
    limits = {}
    for item in tasks:
        name = item.get("name") if isinstance(item, dict) else None
        limit = item.get("max_age_hours", 26) if isinstance(item, dict) else None
        if (not isinstance(name, str) or not name.startswith("\\") or name.endswith("\\")
                or isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit <= 0):
            raise ValueError("watched-tasks.json needs full task paths and positive max_age_hours")
        limits[name] = limit
    rows = task_health(scheduled_tasks(list(limits), runner), datetime.now(timezone.utc), limits)
    for row in rows:
        if (row["name"].rsplit("\\", 1)[-1].casefold() == "devenv storage sweep"
                and row["age_hours"] is not None and row["last_result"] not in (0, None)):
            try:
                records = sweep_run_records(state_root, mode="apply")
            except OSError:
                continue
            if records:
                row["latest_apply_record"] = str(records[0])
    return {"status": "PASS", "tasks": rows}


def guarded(check):
    """Run one optional check; a failure makes that check UNKNOWN instead of stopping the entry point."""
    try:
        return check()
    except Exception as exc:  # noqa: BLE001 - every failure of an optional check is reported, not raised
        return {"status": "UNKNOWN", "reason": f"{type(exc).__name__}: {exc}"[:200]}


STORAGE_POLICY = Path(__file__).resolve().with_name("storage_policy.json")
TIME_LIMIT_REASON = "time limit exceeded"


def tree_size(path, deadline, clock=time.monotonic):
    """Bytes below ``path`` without following links or junctions; None when ``deadline`` passes first."""
    if clock() >= deadline:
        return None
    info = path.lstat()
    if linked(info):
        return 0
    if not stat.S_ISDIR(info.st_mode):
        return info.st_size if clock() < deadline else None
    total, pending = 0, [path]
    while pending:
        if clock() >= deadline:
            return None
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if clock() >= deadline:
                    return None
                child = entry.stat(follow_symlinks=False)
                if linked(child):
                    continue
                if stat.S_ISDIR(child.st_mode):
                    pending.append(entry.path)
                else:
                    total += child.st_size
    return total if clock() < deadline else None


def _sized(path, deadline, clock):
    try:
        size = tree_size(path, deadline, clock)
    except OSError as exc:
        return {"path": str(path), "bytes": "UNKNOWN", "reason": type(exc).__name__}
    if size is None:
        return {"path": str(path), "bytes": "UNKNOWN", "reason": TIME_LIMIT_REASON}
    return {"path": str(path), "bytes": size}


def free_space(floors, usage=shutil.disk_usage):
    """Free bytes per configured drive and a warning for each drive below its floor (GB)."""
    volumes, warnings = {}, []
    for drive, floor in sorted(floors.items()):
        if floor is None:
            continue
        if not re.fullmatch(r"[A-Za-z]", drive) or type(floor) not in (int, float) or not 0 <= floor < math.inf:
            raise ValueError(f"free_floor_gb needs drive letters and finite nonnegative numbers: {drive!r}")
        try:
            free = usage(f"{drive}:/").free
        except OSError:
            free = None
        volumes[drive] = {"free_bytes": "UNKNOWN" if free is None else free, "free_floor_gb": floor}
        if free is not None and free < floor * 10**9:
            warnings.append(f"{drive}: free space {free / 10**9:.1f} GB is below {floor} GB")
    return volumes, warnings


def place_path(place, env):
    """Absolute path of a place and None, or None and the reason it cannot be resolved."""
    relative = Path(place["path"])
    if relative.is_absolute():
        return relative, None
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"A place must stay under its root: {relative}")
    variable = place.get("path_env")
    if variable and env.get(variable):
        path = Path(env[variable])
        if not path.is_absolute():
            return None, f"{variable} is not set to an absolute path"
        return path, None
    name = place.get("root_env")
    if not name:
        return None, "a relative place needs root_env"
    root = devenv_vars.get(name, env)
    if not root or not Path(root).is_absolute():
        return None, f"{devenv_vars.label(name)} is not set to an absolute path"
    return Path(root) / relative, None


def _git(root, args, deadline, clock, stdin=None):
    remaining = deadline - clock()
    if remaining <= 0:
        raise TimeoutError(TIME_LIMIT_REASON)
    try:
        proc = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=remaining,
                              input=stdin, creationflags=NO_WINDOW,
                              env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"})
    except subprocess.TimeoutExpired:
        raise TimeoutError(TIME_LIMIT_REASON) from None
    return proc.stdout if proc.returncode == 0 else None


def _merge_bases(git, base, heads):
    """Find each tip's unique merge base in a single child-before-parent walk."""
    bits = {head: 1 << index for index, head in enumerate(sorted(heads), 1)}
    reachable = dict(bits)
    reachable[base] = reachable.get(base, 0) | 1
    covered, best = {}, {}
    revisions = git(["rev-list", "--topo-order", "--parents", "--stdin"], b"\n".join(reachable) + b"\n")
    for line in revisions.splitlines():
        commit, *parents = line.split()
        tips = reachable.pop(commit, 0)
        seen = covered.pop(commit, 0)
        if tips & 1:
            # Bit 0 marks base history. Skip common ancestors of a better merge base.
            common = tips & ~1
            new = common & ~seen
            while new:
                bit = new & -new
                best[bit] = None if bit in best else commit
                new ^= bit
            seen = common
        for parent in parents:
            reachable[parent] = reachable.get(parent, 0) | tips
            covered[parent] = covered.get(parent, 0) | seen
    return {head: best.get(bit) for head, bit in bits.items()}


def _raw_diffs(git, revisions):
    """Read exact changes together, including paths, modes and both full object IDs."""
    raw = git(["diff-tree", "--stdin", "--always", "--root", "--raw", "--no-abbrev", "-r", "-z",
               "--no-renames", "--no-relative", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none"],
              b"\n".join(revisions) + b"\n")
    fields = iter(raw.rstrip(b"\0").split(b"\0"))
    diffs = {}
    for field in fields:
        if field.startswith(b":"):
            changes.append((field, next(fields)))
        elif field:
            changes = diffs[field] = []
    return {commit: tuple(changes) for commit, changes in diffs.items()}


def merged_worktrees(repo, base, deadline, clock=time.monotonic, search=300):
    """Registered worktrees (not the primary one, not ``repo``) whose branch is already in ``base``.

    ``merged`` is "ancestor" when the branch head is in ``base`` or "squash" when one of its
    last ``search`` commits has the same exact file changes as the whole branch. Reserve time for measuring
    sizes and report how many worktrees the squash checks could not finish."""
    base_id = _git(repo, ["rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"], deadline, clock)
    if base_id is None:
        raise ValueError(f"could not resolve base ref {base}")
    base_id = base_id.strip()
    listing = _git(repo, ["worktree", "list", "--porcelain", "-z"], deadline, clock)
    if listing is None:
        raise ValueError("git could not list worktrees")
    base_names = {base, base.split("/", 1)[-1]}
    current = Path(repo).resolve()
    candidates, worktrees = [], []
    for block in listing.rstrip(b"\0").split(b"\0\0")[1:]:
        rows = dict(field.partition(b" ")[::2] for field in block.split(b"\0"))
        branch = rows.get(b"branch")
        if not branch or b"prunable" in rows:
            continue
        path = Path(os.fsdecode(rows[b"worktree"]))
        name = os.fsdecode(branch.removeprefix(b"refs/heads/"))
        if name in base_names or path == current:
            continue
        worktrees.append((path, name, rows[b"HEAD"]))

    unchecked = len(worktrees)
    now = clock()
    classify_until = deadline - min(1.0, (deadline - now) / 2)

    def classify_git(args, stdin=None):
        result = _git(repo, args, classify_until, clock, stdin)
        if result is None:
            raise ValueError("git could not compare squash patches")
        return result

    if worktrees:
        try:
            bases = _merge_bases(classify_git, base_id, {head for _, _, head in worktrees})
            open_heads = {head for head, common in bases.items() if common is not None and common != head}
            for path, name, head in worktrees:
                if bases[head] == head:
                    candidates.append((path, name, "ancestor"))
                    unchecked -= 1
            if open_heads:
                history = classify_git(["rev-list", f"--max-count={search}", "--parents", base_id.decode("ascii")])
                # Match single-parent and root commits, as in git log -p's default merge diff mode.
                landed = [row for row in history.splitlines() if len(row.split()) <= 2]
                revisions = landed + [head + b" " + bases[head] for head in sorted(open_heads)]
                diffs = _raw_diffs(classify_git, revisions)
                history_diffs = (diffs[row.split()[0]] for row in landed)
                landed_diffs = {diff for diff in history_diffs if diff}
                for path, name, head in worktrees:
                    if head in open_heads:
                        if diffs[head] in landed_diffs:
                            candidates.append((path, name, "squash"))
                        unchecked -= 1
        except (OSError, ValueError):
            pass
    found = [{**_sized(path, deadline, clock), "branch": name, "merged": state}
             for path, name, state in sorted(candidates, key=lambda row: str(row[0]))]
    return found, unchecked


def _entry_sizes(children, deadline, clock):
    paths = set()
    for path in children:
        if clock() >= deadline:
            return {"status": "UNKNOWN", "reason": TIME_LIMIT_REASON}
        paths.add(path)
    if clock() >= deadline:
        return {"status": "UNKNOWN", "reason": TIME_LIMIT_REASON}
    return {"status": "PRESENT", "entries": [_sized(path, deadline, clock) for path in sorted(paths)]}


def _scratch_matches(parent, parts, deadline, clock, directories_only):
    """Expand an absolute glob without hiding errors from unreadable directories."""
    if clock() >= deadline:
        raise TimeoutError(TIME_LIMIT_REASON)
    try:
        if not parts:
            info = parent.stat() if directories_only else parent.lstat()
            if not directories_only or stat.S_ISDIR(info.st_mode):
                yield parent
            return
        pattern, *rest = parts
        if not glob.has_magic(pattern):
            yield from _scratch_matches(parent / pattern, rest, deadline, clock, directories_only)
            return
        with os.scandir(parent) as entries:
            for entry in entries:
                if clock() >= deadline:
                    raise TimeoutError(TIME_LIMIT_REASON)
                if (pattern.startswith(".") or not entry.name.startswith(".")) and fnmatch(entry.name, pattern):
                    yield from _scratch_matches(Path(entry.path), rest, deadline, clock, directories_only)
    except (FileNotFoundError, NotADirectoryError):
        return


def leftover_place(name, place, env, repo, scratch_globs, deadline, clock):
    kind = place.get("kind") if isinstance(place, dict) else None
    row = {"name": name, "kind": kind}
    if kind == "merged_worktrees":
        entries, unchecked = merged_worktrees(repo, place.get("base_ref", "origin/main"), deadline, clock)
        return {**row, "status": "PRESENT", "entries": entries, "unchecked_worktrees": unchecked}
    if kind == "scratch_runs":
        if not scratch_globs:
            return {**row, "status": "UNKNOWN", "reason": "scratch_runs.globs is not configured"}
        patterns = [Path(pattern) for pattern in scratch_globs]
        if not all(pattern.is_absolute() for pattern in patterns):
            raise ValueError("scratch_runs.globs requires absolute patterns")
        separators = (os.sep, os.altsep) if os.altsep else (os.sep,)
        paths = (path for raw, pattern in zip(scratch_globs, patterns)
                 for path in _scratch_matches(Path(pattern.anchor), pattern.parts[1:], deadline, clock,
                                              raw.endswith(separators)))
        return {**row, **_entry_sizes(paths, deadline, clock)}
    if kind not in ("size", "entries") or not isinstance(place.get("path"), str):
        raise ValueError(f"place {name} needs kind size with a path, entries with a path, scratch_runs or merged_worktrees")
    path, reason = place_path(place, env)
    if path is None:
        return {**row, "status": "UNKNOWN", "reason": reason}
    row["path"] = str(path)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return {**row, "status": "ABSENT"}
    if kind == "size":
        if linked(info):
            return {**row, "status": "LINK", "bytes": "UNKNOWN"}
        return {**row, "status": "PRESENT", **_sized(path, deadline, clock)}
    if linked(info) or not stat.S_ISDIR(info.st_mode):
        return {**row, "status": "UNKNOWN", "reason": "expected a directory without links"}
    pattern = place.get("pattern")
    # Path.iterdir() on Python 3.11 reads all names before yielding the first one.
    with os.scandir(path) as entries:
        children = (Path(entry.path) for entry in entries if pattern is None or re.fullmatch(pattern, entry.name))
        return {**row, **_entry_sizes(children, deadline, clock)}


def _time_limit(value):
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("storage time limits must be finite nonnegative numbers")
    return value


def _bounded_place(name, place, env, repo, scratch_globs, deadline, wait, clock):
    # A read of a disconnected volume can block in the OS. The caller must still be able to return.
    if wait > 0:
        result = SimpleQueue()
        worker = Thread(target=lambda: result.put(guarded(
            lambda: leftover_place(name, place, env, repo, scratch_globs, deadline, clock))), daemon=True)
        worker.start()
        try:
            return result.get(timeout=wait)
        except Empty:
            pass
    row = {"status": "UNKNOWN", "reason": TIME_LIMIT_REASON}
    if isinstance(place, dict) and place.get("kind") == "size":
        row["bytes"] = "UNKNOWN"
    return row


def storage_report(config, env=None, repo=ROOT, usage=shutil.disk_usage, clock=time.monotonic):
    """Free space and leftovers from the ``whatsnext_storage`` policy section. Reads only; deletes nothing.

    Each place has ``time_limit_seconds`` (its own or the section's) and all places share ``total_time_limit_seconds``;
    a size not measured in time is UNKNOWN. A place that cannot be read is UNKNOWN, not an error."""
    env = os.environ if env is None else env
    section = config["whatsnext_storage"]
    volumes, warnings = free_space(section.get("free_floor_gb") or {}, usage)
    limit = _time_limit(section.get("time_limit_seconds", 2))
    total = clock() + _time_limit(section.get("total_time_limit_seconds", 8))
    scratch_globs = (config.get("scratch_runs") or {}).get("globs", [])
    leftovers = []
    for name, place in (section.get("places") or {}).items():
        if place is None:
            continue
        own_limit = _time_limit(place.get("time_limit_seconds", limit)) if isinstance(place, dict) else limit
        started = clock()
        deadline = min(started + own_limit, total)
        row = _bounded_place(name, place, env, repo, scratch_globs, deadline, deadline - started, clock)
        leftovers.append({"name": name, **row})
    return {"storage_warnings": warnings, "volumes": volumes, "storage_leftovers": leftovers}


def claude_usage(state_root=None, now=None):
    """Claude 5-hour and weekly use against the straight line to the owner's 99% (scripts/hooks/allocation_guard.py).

    Each window is UNKNOWN without a fresh statusLine reading."""
    import datetime as dt
    sys.path.insert(0, str(Path(__file__).resolve().parent / "hooks"))
    import allocation_guard
    root = Path(state_root) if state_root else allocation_guard.state_dir()   # where the statusLine writes
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        doc = json.loads((root / allocation_guard.USAGE_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        doc = None
    found = allocation_guard.pace(doc, now)
    long_run = allocation_guard.long_run_active(root, now)
    known = found["windows"] if found else {}
    windows = {window: known.get(window, {"status": "UNKNOWN"}) for window in allocation_guard.WINDOWS}
    if found is None:
        return {"status": "UNKNOWN", "reason": "no fresh statusLine usage record", "long_run": long_run,
                "windows": windows}
    return {"status": "MORE_WANTED" if found["more_wanted"] else ("NEAR_LIMIT" if found["near_limit"] else "ON_PACE"),
            "long_run": long_run, "windows": windows}


def _strata_ledger():
    """Imported when used, so resolving the development state cannot stop the rest of the entry point."""
    try:
        from . import strata_ledger
    except ImportError:
        import strata_ledger
    return strata_ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--github", action="store_true", help="Explicitly allow read-only gh queries")
    parser.add_argument("--mark-report-read", metavar="FOLDER")
    args = parser.parse_args()
    try:
        private_root = devenv_vars.get("PRIVATE_ROOT")
        devenv_vars.get("DEPLOY_GATE_HOME")
    except devenv_vars.ConflictError as exc:
        parser.exit(2, f"whatsnext: {exc}\n")
    root = reports_root(os.environ)
    if args.mark_report_read:
        try:
            print(json.dumps({"marked_read": str(mark_report_read(root, args.mark_report_read))}))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    result = guarded(lambda: storage_report(load_config(STORAGE_POLICY), repo=args.repo))
    if "status" in result:
        result = {"storage_warnings": [f"storage report UNKNOWN: {result['reason']}"], "volumes": "UNKNOWN",
                  "storage_leftovers": []}
    result["reports"] = unread_reports(root)
    result.update(snapshot(args.repo, github=args.github))
    result["owner_load"] = pc_state.format_load(pc_state.observe_load())
    result["disk_load_scope"] = "physical-disks-minus-attributed-development-storage"
    result["deferred_batches"] = deferred_batches()
    result["local_drafting"] = guarded(lambda: local_drafting(
        private_root, _strata_ledger().LEDGER, _strata_ledger().verdict))
    result["scheduled_tasks"] = guarded(lambda: watched_tasks(_strata_ledger().LEDGER.parent))
    result["claude_usage"] = guarded(claude_usage)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
