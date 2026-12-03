"""Run the product's own CI checks from `.github/product-checks.json`.

The development environment's CI keeps classification, the publication guard,
review verification and the `result` aggregation common. What a product builds
and tests is listed per job in the product's configuration, so the workflow
names the job and this runner executes its steps in order. Each step is an
argument list run without a shell, in a directory inside the repository; the
first failing step stops the job with its exit code.

    python scripts/product_checks.py run --job windows
    python scripts/product_checks.py list
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from gates import protected_env

CONFIG = Path(".github") / "product-checks.json"


class ConfigError(ValueError):
    pass


def load(root: Path = ROOT) -> dict[str, list[dict]]:
    data = json.loads((root / CONFIG).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("jobs"), dict):
        raise ConfigError("product checks need schema_version 1 and a jobs object")
    jobs = {}
    for name, steps in data["jobs"].items():
        if not isinstance(steps, list) or not steps:
            raise ConfigError(f"job {name} needs a nonempty list of steps")
        jobs[name] = [_step(name, index, step) for index, step in enumerate(steps)]
    return jobs


def _step(job: str, index: int, step: object) -> dict:
    where = f"job {job} step {index + 1}"
    if not isinstance(step, dict) or set(step) - {"name", "argv", "cwd"}:
        raise ConfigError(f"{where}: only name, argv and cwd are allowed")
    argv = step.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(part, str) and part for part in argv):
        raise ConfigError(f"{where}: argv must be a nonempty list of strings")
    cwd = step.get("cwd", ".")
    path = PurePosixPath(cwd) if isinstance(cwd, str) else None
    if path is None or path.is_absolute() or ".." in path.parts or "\\" in cwd or ":" in cwd:
        raise ConfigError(f"{where}: cwd must be a relative path inside the repository")
    return {"name": str(step.get("name") or " ".join(argv)), "argv": argv, "cwd": cwd}


def resolve(argv: list[str], which=shutil.which) -> list[str]:
    """Find the program without letting Windows hand a batch file to the shell.

    Windows starts a .cmd or .bat file through cmd.exe even without a shell,
    and cmd.exe would reinterpret the arguments. Node's npm and npx ship such
    wrappers next to node.exe; their JavaScript entry is run with node.exe
    directly. Any other batch file is refused.
    """
    found = which(argv[0])
    if not found:
        # Windows searches differently from shutil.which and could still find a batch file.
        raise ConfigError(f"{argv[0]} is not found on PATH")
    path = Path(found)
    if path.suffix.lower() not in (".cmd", ".bat"):
        return [str(path), *argv[1:]]
    node = path.parent / "node.exe"
    entry = path.parent / "node_modules" / "npm" / "bin" / f"{path.stem.lower()}-cli.js"
    if path.stem.lower() in ("npm", "npx") and node.is_file() and entry.is_file():
        return [str(node), str(entry), *argv[1:]]
    raise ConfigError(f"{argv[0]} resolves to a batch file, which Windows runs through the shell")


def run(job: str, root: Path = ROOT, runner=subprocess.run, which=shutil.which) -> int:
    jobs = load(root)
    if job not in jobs:
        raise ConfigError(f"unknown job {job}; configured: {', '.join(sorted(jobs))}")
    for step in jobs[job]:
        argv = resolve(list(step["argv"]), which)
        print(f"::group::{step['name']}", flush=True)
        code = runner(argv, cwd=root / step["cwd"]).returncode
        print("::endgroup::", flush=True)
        if code != 0:
            print(f"Product check failed: {step['name']} (exit {code})", file=sys.stderr)
            return code
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    try:
        root = Path(protected_env.get("CI_REPO", default=ROOT))
        if args.command == "list":
            for name, steps in load(root).items():
                print(name, len(steps))
            return 0
        return run(args.job, root)
    except (ConfigError, OSError, json.JSONDecodeError, protected_env.ConflictError) as exc:
        print(f"product checks: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
