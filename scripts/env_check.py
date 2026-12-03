"""Read-only drift detection. Output status codes, never configuration values.

Optional installations are UNKNOWN, malformed or contradictory installed settings
are FAIL. Of the user's home, only the common instruction files and the Codex
config.toml are read; no sandbox log, credential file or remote service is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

try:
    from . import devenv_vars
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import devenv_vars

ROOT = Path(__file__).resolve().parents[1]

# Administrative gh commands Claude's project settings deny in both shells. "gh -*" and "gh repo -*" cover
# options placed before a subcommand (gh -R owner/name secret set, gh repo --yes=true delete); gh api is denied
# whole, because bundled short options (-iXPOST) hide the method from any narrower pattern; gh alias is denied
# because an alias expands inside gh, past every pattern.
ADMINISTRATIVE = ("gh -*", "gh api *", "gh repo -*", "gh repo edit *", "gh repo delete *", "gh repo rename *",
                  "gh repo archive *", "gh repo create *", "gh repo new *", "gh repo deploy-key *",
                  "gh secret *", "gh variable *", "gh ruleset *", "gh rs *", "gh alias *")
# Codex's own parser judges the rules file: it drops the whole project file on any parse error (tabs, escapes,
# non-ASCII spaces), which no line pattern here can follow. The probe is an administrative command.
CODEX_PROBE = ("gh", "-R", "owner/name", "secret", "set", "NAME")


def codex_refuses_gh(rules: Path, run=subprocess.run) -> bool | None:
    """True when Codex parses the rules file and forbids every gh command by its ["gh"] prefix rule.

    None when the codex CLI is not installed; False on a parse error or any other decision.
    """
    codex = shutil.which("codex")
    if not codex:
        return None
    try:
        result = run([codex, "execpolicy", "check", "--rules", str(rules), *CODEX_PROBE],
                     capture_output=True, text=True, timeout=60)
        verdict = json.loads(result.stdout) if result.returncode == 0 else {}
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    matched = [rule.get("prefixRuleMatch", {}) for rule in verdict.get("matchedRules", []) if isinstance(rule, dict)]
    return verdict.get("decision") == "forbidden" and any(
        m.get("matchedPrefix") == ["gh"] and m.get("decision") == "forbidden" for m in matched)


GATE_HOME = Path(r"C:\ProgramData\DevEnv\gates")
# Administrators, SYSTEM and TrustedInstaller, and the same replace/create rights as gates/install_gates.ps1
# (CreateFiles is the WriteData bit; WriteAttributes alone is accepted by the installer too).
GATE_OWNER_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$trusted = @('S-1-5-32-544', 'S-1-5-18', 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
$write = [Security.AccessControl.FileSystemRights]'Delete, DeleteSubdirectoriesAndFiles, ChangePermissions, TakeOwnership, CreateDirectories, CreateFiles'
$gateHome = $env:ENV_CHECK_GATE_HOME
foreach ($path in @($gateHome, [IO.Path]::GetDirectoryName($gateHome))) {
  $acl = Get-Acl -LiteralPath $path
  if ($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -notin $trusted) { 'FAIL'; exit }
  foreach ($rule in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
    if ($rule.AccessControlType -eq 'Allow' -and $rule.IdentityReference.Value -notin $trusted -and
        -not ($rule.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) -and
        ($rule.FileSystemRights -band $write)) { 'FAIL'; exit }
  }
}
'PASS'
"""


def gate_home(env) -> Path | None:
    """The installed gate directory: an override for test installations, else the fixed path."""
    value = devenv_vars.get("DEPLOY_GATE_HOME", env)
    if value:
        return Path(os.path.abspath(value))
    return GATE_HOME if os.name == "nt" else None


def gate_home_owner(folder: Path | None) -> str:
    """PASS when the gate directory and its parent can be written only by administrators.

    The permission rules allow the entry points at a fixed path, so a directory the ordinary user
    created or can write there would run without a prompt; this is reported at every start.
    """
    try:
        if folder is None or not folder.is_dir() or not shutil.which("pwsh"):
            return "UNKNOWN"
        proc = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", GATE_OWNER_SCRIPT],
                              capture_output=True, text=True, timeout=30,
                              env={**os.environ, "ENV_CHECK_GATE_HOME": str(folder)})
        answer = (proc.stdout or "").strip() if isinstance(proc.stdout, str) else ""
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN"
    return answer if getattr(proc, "returncode", 1) == 0 and answer in ("PASS", "FAIL") else "UNKNOWN"


def check(root: Path = ROOT, environ=None) -> dict:
    env = os.environ if environ is None else environ
    checks = {}
    try:
        folder = gate_home(env)
    except devenv_vars.ConflictError:
        checks["DEPLOY_GATE_HOME"] = "FAIL"
    try:
        private_root = devenv_vars.get("PRIVATE_ROOT", env)
    except devenv_vars.ConflictError:
        checks["LSS_PRIVATE_ROOT"] = "FAIL"
    if checks:
        return {"status": "FAIL", "checks": checks}
    settings = {}
    for name in (".claude/settings.json", ".codex/hooks.json", ".codex/config.toml"):
        path = root / name
        try:
            raw = path.read_text(encoding="utf-8-sig")
            value = tomllib.loads(raw) if name.endswith(".toml") else json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("Settings must be an object")
            settings[name] = value
            checks[name] = "PASS"
        except FileNotFoundError:
            checks[name] = "UNKNOWN"
        except (OSError, ValueError):
            checks[name] = "FAIL"
    for engine, name in (("claude", ".claude/settings.json"), ("codex", ".codex/hooks.json")):
        hooks = settings.get(name, {}).get("hooks", {})
        if not isinstance(hooks, dict) or not isinstance(hooks.get("PreToolUse", []), list):
            checks[engine + "_hook"] = "FAIL"
            continue
        entries = hooks.get("PreToolUse", [])
        commands = [h.get("command", "") for entry in entries if isinstance(entry, dict)
                    for h in entry.get("hooks", []) if isinstance(h, dict)]
        checks[engine + "_hook"] = ("UNKNOWN" if name not in settings else
            "PASS" if any("py -3 -I" in c and "scripts/hooks/" in c for c in commands) else "FAIL")
    if checks.get("codex_hook") == "PASS":
        # Codex runs every shell command through its code-mode host, where a PreToolUse hook cannot block
        # (measured with Codex CLI 0.172.0 on Windows). The file is checked, but Codex's secret protection
        # rests on the profile's deny-read and the project rules, not on this hook.
        checks["codex_hook"] = "NOT_RELIED"
    permissions = settings.get(".claude/settings.json", {}).get("permissions", {})
    if not isinstance(permissions, dict):
        permissions = {}
        checks[".claude/settings.json"] = "FAIL"
    denies = permissions.get("deny", [])
    if not isinstance(denies, list) or any(not isinstance(d, str) for d in denies):
        denies = []
        checks[".claude/settings.json"] = "FAIL"
    checks["project_allow_deny"] = ("PASS" if permissions.get("allow") and denies else
                                      "FAIL" if permissions else "UNKNOWN")
    for name in ("LSS_PRIVATE_ROOT", "LSS_DEV_STATE"):
        try:
            value = private_root if name == "LSS_PRIVATE_ROOT" else devenv_vars.get("DEV_STATE", env)
        except devenv_vars.ConflictError:
            checks[name] = "FAIL"
            continue
        if not value:
            checks[name] = "UNKNOWN"
            continue
        try:
            path = Path(value).expanduser()
            checks[name] = ("FAIL" if not path.is_absolute() else
                            "PASS" if path.resolve(strict=True).is_dir() else "FAIL")
        except FileNotFoundError:
            checks[name] = "UNKNOWN"
        except (OSError, RuntimeError):
            checks[name] = "FAIL"
    checks["state_junction"] = "FAIL" if (root / ".state").is_symlink() or (
        (root / ".state").exists() and (root / ".state").resolve() != root.resolve() / ".state") else "PASS"
    checks["gate_home_owner"] = gate_home_owner(folder)
    checks["gate_manifest"] = "UNKNOWN"
    manifest_path = folder / "gates-manifest.json" if folder is not None else None
    try:
        manifest_exists = manifest_path is not None and manifest_path.is_file()
    except OSError:
        checks["gate_manifest"] = "FAIL"
        manifest_exists = False
    if manifest_exists:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            files = manifest["files"]
            if manifest.get("schema_version") not in (1, 2) or not isinstance(files, list) or not files:
                raise ValueError("Invalid gate manifest")
            ok = True
            seen = set()
            for item in files:
                name, digest = item["path"], item["sha256"]
                # No manifest may redirect this reader to unrelated private files.
                if (not isinstance(name, str) or not name or "\\" in name
                        or Path(name).is_absolute() or ":" in name
                        or any(p in ("", ".", "..") for p in name.split("/")) or name in seen):
                    raise ValueError("Invalid gate path")
                seen.add(name)
                ok = (hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest) and ok
                try:
                    upstream = subprocess.run(["git", "-C", str(root), "show", "origin/main:gates/" + name],
                        check=True, capture_output=True, timeout=10).stdout
                    if name.endswith(".cmd"):
                        text = upstream.decode("utf-8-sig")
                        for marker in ("__DEVENV_GATE_PYTHON__", "__LSS_GATE_PYTHON__"):
                            text = text.replace(marker, manifest["python"])
                        upstream = text.encode("utf-8")
                    checks["gate_main_hashes"] = ("PASS" if checks.get("gate_main_hashes", "PASS") == "PASS"
                        and hashlib.sha256(upstream).hexdigest() == digest else "FAIL")
                except (OSError, subprocess.SubprocessError):
                    checks.setdefault("gate_main_hashes", "UNKNOWN")
            checks["gate_manifest"] = "PASS" if ok else "FAIL"
        except (OSError, ValueError, KeyError, TypeError):
            checks["gate_manifest"] = "FAIL"
    checks["main_ci_jobs"] = "UNKNOWN"
    try:
        raw = subprocess.run(["git", "-C", str(root), "show", "origin/main:.github/workflows/ci.yml"],
                             capture_output=True, check=True, timeout=10).stdout.decode()
        checks["main_ci_jobs"] = "PASS" if all("  " + job + ":" in raw for job in
                                                      ("classify", "review-gate", "result")) else "FAIL"
    except (OSError, UnicodeError, subprocess.SubprocessError):
        pass
    home = env.get("USERPROFILE") or env.get("HOME")
    checks.update(user_layer_checks(Path(home) if home and Path(home).is_absolute() else None))
    for name in ("user_auto_mode", "gate_acl", "ruleset_expected_source", "repo_visibility",
                 "external_creation_restrictions", "automatic_reviews", "secret_read_denies",
                 "runtime_hook_execution", "state_guard_runtime"):
        checks[name] = "UNKNOWN"
    rules = root / ".codex/rules/dev-gates.rules"
    if not rules.is_file():
        rules = root / ".codex/rules/lss.rules"
    checks["codex_send_rules"] = "UNKNOWN"
    if rules.is_file():
        checks["codex_send_rules"] = "PASS" if 'decision = "forbidden"' in rules.read_text(encoding="utf-8") else "FAIL"
    # Administrative commands are denied to both engines: Claude through the project denies of each shell,
    # Codex by refusing gh altogether in its project rules (its hook cannot block). A file that exists but
    # lacks a denial, or that Codex cannot parse, is FAIL; UNKNOWN when a file or the codex CLI is missing.
    if checks.get(".claude/settings.json") == "FAIL":
        checks["administrative_deny"] = "FAIL"
    elif ".claude/settings.json" not in settings or not rules.is_file():
        checks["administrative_deny"] = "UNKNOWN"
    else:
        codex_admin = codex_refuses_gh(rules)
        claude_admin = all(f"{tool}({cmd})" in denies for tool in ("Bash", "PowerShell") for cmd in ADMINISTRATIVE)
        checks["administrative_deny"] = ("FAIL" if not claude_admin or codex_admin is False else
                                         "UNKNOWN" if codex_admin is None else "PASS")
    return {"status": "FAIL" if "FAIL" in checks.values() else "UNKNOWN" if "UNKNOWN" in checks.values() else "PASS",
            "checks": dict(sorted(checks.items()))}


PRINCIPLE = ("Irreversible or outward-facing actions (deleting data, publishing, pushing, deploying, "
             "sending) need the user's word, unless the user has delegated that class of action for a "
             "project. A delegation is recorded in that project's instructions and enforced by its gates "
             "and permissions; it never widens past them.")


def user_layer_checks(home) -> dict:
    """Common instructions and the Codex permission profile; status codes only, never values."""
    checks = dict.fromkeys(("global_instruction_injection", "global_common_instructions",
                            "sandbox_profile"), "UNKNOWN")
    if home is None:
        return checks

    def read(*parts):
        try:
            return Path(home, *parts).read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError):
            return ""

    claude = read(".claude", "CLAUDE.md")
    if claude is not None:
        first = next((line.strip() for line in claude.splitlines() if line.strip()), "")
        checks["global_instruction_injection"] = "PASS" if first == "@~/.codex/AGENTS.md" else "FAIL"
    agents = read(".codex", "AGENTS.md")
    if agents is not None:
        checks["global_common_instructions"] = "PASS" if PRINCIPLE in agents else "FAIL"
    config = read(".codex", "config.toml")
    if config is not None:
        try:
            data = tomllib.loads(config)
        except tomllib.TOMLDecodeError:
            data = None
        name = data.get("default_permissions") if isinstance(data, dict) else None
        if data is None:
            checks["sandbox_profile"] = "FAIL"
        elif isinstance(name, str) and not name.startswith(":"):
            profiles = data.get("permissions")
            windows = data.get("windows", {})
            sandbox = windows.get("sandbox") if isinstance(windows, dict) else "invalid"
            legacy = "sandbox_mode" in data or "sandbox_workspace_write" in data
            missing = not isinstance(profiles, dict) or not isinstance(profiles.get(name), dict)
            weak = sandbox is not None and sandbox not in ("elevated", "mxc")
            checks["sandbox_profile"] = "FAIL" if legacy or missing or weak else "PASS"
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    args = parser.parse_args()
    result = check(args.repo)
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
