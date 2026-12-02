"""Derive checkout/resume/environment state without changing it. Offline by default."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

try:
    from . import devenv_vars, pc_state, process_state, strata_ledger
    from .env_check import check, ROOT
    from .storage_sweep import inventory, real_directory, space
except ImportError:
    import sys
    # Run as a script (also under -I, which leaves the script folder off sys.path).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import devenv_vars
    import pc_state
    import process_state
    import strata_ledger
    from env_check import check, ROOT
    from storage_sweep import inventory, real_directory, space


DRAFT_KINDS = ("code", "test", "harness")


def command(root, args):
    try:
        proc = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=15)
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


def snapshot(root=ROOT, environ=None, github=False):
    env = os.environ if environ is None else environ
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
    result = {"checkout": {"head": (command(root, ["git", "rev-parse", "HEAD"]) or "").strip() or None,
                           "branch": (command(root, ["git", "branch", "--show-current"]) or "").strip() or None,
                           "dirty": status != "" if status is not None else "UNKNOWN"},
              "worktrees": worktrees, "resume": resume(devenv_vars.get("PRIVATE_ROOT", env)),
              "gpu": gpu_state(root), "environment": check(root, env),
              "github": {"status": "DISABLED"}, "deployed_version": "UNKNOWN",
              "product_usage": "UNKNOWN", "evidence_resolution": "UNKNOWN",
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
    """
    drafts = [row.get("at") for row in ledger_rows if "reopen" not in row and row.get("at")]
    unexplained = [row.get("job") for row in delegations
                   if row.get("kind") in open_kinds and not str(row.get("local") or "").strip()]
    return {"last_local_draft": max(drafts) if drafts else None,
            "open_kinds": sorted(open_kinds), "unexplained_cloud_drafts": unexplained}


def read_rows(path):
    rows = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def local_drafting(private, ledger, verdict):
    """Delegation check against the private record; UNKNOWN when either side cannot be read."""
    delegations = read_rows(Path(private) / "run" / "delegations.jsonl") if private else None
    ledger_rows = read_rows(ledger)
    if delegations is None or ledger_rows is None:
        return {"status": "UNKNOWN"}
    kinds = {kind for kind in DRAFT_KINDS if verdict(kind)["state"] != "closed"}
    return {"status": "PASS", **delegation_check(delegations, ledger_rows, kinds)}


def task_health(rows, now, max_age_hours):
    """Latest result and age of each watched scheduled task; a stale or failed run is a warning."""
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


def scheduled_tasks(names):
    """Read watched tasks through Get-ScheduledTaskInfo; None when Task Scheduler cannot be read."""
    if not names or not shutil.which("pwsh"):
        return None
    names_json = json.dumps(list(names)).replace("'", "''")
    script = (f"$names=ConvertFrom-Json '{names_json}';" "$r=foreach($n in $names){$t=Get-ScheduledTask -TaskPath * -TaskName $n -ErrorAction SilentlyContinue"
              "|Select-Object -First 1;if(-not $t){@{name=$n;state='missing'}}else{$i=$t|Get-ScheduledTaskInfo;"
              "@{name=$n;state=[string]$t.State;last_result=$i.LastTaskResult;"
              "last_run=if($i.LastRunTime.Year -gt 2000){$i.LastRunTime.ToString('o')}else{$null}}}};"
              "ConvertTo-Json -Compress -InputObject @($r)")
    raw = command(ROOT, ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script])
    if raw is None:
        return None
    rows = json.loads(raw)
    for row in rows:
        if row.get("last_run"):
            row["last_run"] = datetime.fromisoformat(row["last_run"]).astimezone(timezone.utc)
    return rows


def watched_tasks(state_root):
    """Tasks named in ``watched-tasks.json`` of the development state, with their health."""
    try:
        config = json.loads((Path(state_root) / "watched-tasks.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status": "UNKNOWN"}
    limits = {item["name"]: item.get("max_age_hours", 26) for item in config.get("tasks", [])}
    rows = scheduled_tasks(list(limits))
    if rows is None:
        return {"status": "UNKNOWN"}
    return {"status": "PASS", "tasks": task_health(rows, datetime.now(timezone.utc), limits)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--github", action="store_true", help="Explicitly allow read-only gh queries")
    parser.add_argument("--mark-report-read", metavar="FOLDER")
    args = parser.parse_args()
    root = reports_root(os.environ)
    if args.mark_report_read:
        try:
            print(json.dumps({"marked_read": str(mark_report_read(root, args.mark_report_read))}))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    volumes, warnings = space()
    result = {"storage_warnings": warnings, "volumes": volumes}
    result["reports"] = unread_reports(root)
    result.update(snapshot(args.repo, github=args.github))
    result["owner_load"] = pc_state.format_load(pc_state.observe_load())
    result["disk_load_scope"] = "physical-disks-minus-attributed-development-storage"
    result["deferred_batches"] = deferred_batches()
    result["storage_leftovers"] = list(inventory())
    result["local_drafting"] = local_drafting(devenv_vars.get("PRIVATE_ROOT"), strata_ledger.LEDGER,
                                              strata_ledger.verdict)
    result["scheduled_tasks"] = watched_tasks(strata_ledger.LEDGER.parent)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
