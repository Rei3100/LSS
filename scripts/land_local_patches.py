"""Turn passing local-AI development changes into worktrees that are ready for a pull request.

A development job in the idle queue carries "land" (a PR title and the tests to run) and may
carry "support" files, such as the tests Claude wrote for the task. When the local AI's change
passes the job's judge, the runner keeps it in the development state's landing folder. This
script applies a kept change and its support files to a new branch from the base revision and
writes the PR body next to it; the reviewer reads the diff and opens the PR with the usual gate.

    python scripts/land_local_patches.py --list
    python scripts/land_local_patches.py --prepare ID --worktree PATH [--base origin/main]
    python scripts/land_local_patches.py --close ID --result TEXT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import strata_ledger

ROOT = Path(__file__).resolve().parents[1]
LANDING = "idle-local-ai-landing"


def folder(state):
    return state / LANDING


def entries(state):
    path = folder(state)
    return [json.loads(item.read_text(encoding="utf-8")) for item in sorted(path.glob("*.json"))] if path.is_dir() else []


def save(state, entry):
    path = folder(state) / (entry["id"] + ".json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(path)


def find(state, ident):
    for entry in entries(state):
        if entry["id"] == ident:
            return entry
    raise SystemExit(f"No kept change with id {ident}")


def git(cwd, *args, data=None):
    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=cwd, input=data, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def body(entry):
    tests = ", ".join(entry["tests"])
    return (
        f"{entry['prompt']}\n\n"
        f"The local AI ({entry['model']}) drafted this change in {float(entry['seconds']):.0f} s of idle time "
        "from a task and tests that Claude wrote; Claude read the diff before opening this PR.\n\n"
        f"## Checked\n- The idle runner's judge passed on a checkout copy; the PR gate runs {tests} again.\n\n"
        "## Not checked\n- Behaviour outside the listed tests.\n\n"
        "## Rollback\nRevert this PR.\n\n"
        "## Implementation engines\nclaude\n\n"
        "## Review\nClaude reviewed the local AI's draft against the task and tests Claude wrote.\n"
    )


def prepare(state, ident, worktree, base, root=ROOT):
    entry = find(state, ident)
    if entry["status"] != "waiting":
        raise SystemExit(f"{ident} is {entry['status']}")
    branch = "claude/local-" + ident
    git(root, "worktree", "add", "-q", "-b", branch, str(worktree), base)
    git(worktree, "apply", "--whitespace=nowarn", "-", data=entry["patch"].encode("utf-8", errors="surrogateescape"))
    for name, text in entry["support"].items():
        target = worktree / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="")
    page = folder(state) / (ident + ".body.md")
    page.write_text(body(entry), encoding="utf-8")
    entry.update(status="prepared", branch=branch, worktree=str(worktree), body=str(page))
    save(state, entry)
    return entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--prepare", metavar="ID")
    parser.add_argument("--worktree", type=Path)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--close", metavar="ID")
    parser.add_argument("--result")
    args = parser.parse_args(argv)
    state = strata_ledger.LEDGER.parent  # the idle queue's development state
    if args.prepare:
        if not args.worktree:
            parser.error("--prepare needs --worktree")
        entry = prepare(state, args.prepare, args.worktree, args.base)
        print(json.dumps({key: entry[key] for key in ("branch", "worktree", "body", "title", "tests")}, ensure_ascii=False))
    elif args.close:
        if not args.result:
            parser.error("--close needs --result")
        entry = find(state, args.close)
        entry.update(status="closed", result=args.result)
        save(state, entry)
    for entry in entries(state):
        print(f"{entry['id']}\t{entry['status']}\t{entry['model']}\t{entry['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
