r"""Restore normal cooling at startup and quiet the PC during silent idle time.

quiet_sleep.json names the FanControl and nvidia-smi executables; {ProgramFilesX86} and
{System} are Windows known folders (never environment variables).
quiet_config and normal_config are FanControl configurations in FanControl's own
Configurations folder; quiet_config holds a gentler curve. Keep FanControl running
in the owner's Windows session. Relative executable
paths are resolved beside the policy. nvidia_smi should be an
absolute path in an administrator-only folder. Set graphics_clocks_mhz to [min, max] to
lock the graphics clock in quiet mode, or leave it null.

The task runs with administrator rights, so it must not run code, policy or
Python that another account can change. Codex runs as a separate Windows account
that can write this checkout's Git metadata. After the change is merged and reviewed,
run step 1 in a normal (not elevated) PowerShell. Use the trusted repository URL
and a clone under your own LocalAppData:

    $ErrorActionPreference = 'Stop'
    Set-Location -LiteralPath $env:LOCALAPPDATA
    $source = Join-Path $env:LOCALAPPDATA 'quiet-sleep-src'
    $stage = Join-Path $env:LOCALAPPDATA 'quiet-sleep-stage'
    if (Test-Path -LiteralPath $source) {
        git -C $source fetch origin
    } else {
        git clone --no-checkout --filter=blob:none '<origin URL>' $source
    }
    if ($LASTEXITCODE -ne 0) { throw 'Cannot update the private source clone' }
    $commit = git -C $source rev-parse --verify origin/main
    if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve origin/main' }
    New-Item -ItemType Directory -Force $stage | Out-Null
    $files = 'scripts/quiet_sleep.py', 'scripts/quiet_sleep.json', 'scripts/away_recorder.py',
        'scripts/pc_state.py', 'scripts/dev_state.py', 'scripts/devenv_vars.py',
        'gates/protected_env.py'
    foreach ($file in $files) {
        $staged = Join-Path $stage $file
        New-Item -ItemType Directory -Force (Split-Path -Parent $staged) | Out-Null
        # cmd.exe /d skips AutoRun and its redirection preserves Git's bytes.
        cmd /d /c "git -C `"$source`" show ${commit}:$file > `"$staged`""
        if ($LASTEXITCODE -ne 0) { throw "Cannot stage $file" }
    }

Read the staged files' diff against the installed copy (for example, with
git -C $source diff --no-index) and check it against the reviewed pull request.
For a first installation, review the staged files themselves. Then print the hashes:

    foreach ($file in $files) {
        Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $stage $file)
    }

Run step 2 in an elevated PowerShell under the same Windows account. Paste the
seven SHA256 values from step 1 as literals. Any mismatch stops the installation
before copying. The destination must be protected from writes by accounts outside
Administrators and SYSTEM. The ACL check also covers any existing installed files.

    $ErrorActionPreference = 'Stop'
    $stage = Join-Path $env:LOCALAPPDATA 'quiet-sleep-stage'
    $parent = 'C:\ProgramData\DevEnv'
    $install = Join-Path $parent 'quiet-sleep'
    $expected = @{
        'scripts/quiet_sleep.py'   = '<SHA256 of scripts/quiet_sleep.py>'
        'scripts/quiet_sleep.json' = '<SHA256 of scripts/quiet_sleep.json>'
        'scripts/away_recorder.py' = '<SHA256 of scripts/away_recorder.py>'
        'scripts/pc_state.py'      = '<SHA256 of scripts/pc_state.py>'
        'scripts/dev_state.py'     = '<SHA256 of scripts/dev_state.py>'
        'scripts/devenv_vars.py'   = '<SHA256 of scripts/devenv_vars.py>'
        'gates/protected_env.py'   = '<SHA256 of gates/protected_env.py>'
    }
    $verified = @{}
    foreach ($file in $expected.Keys) {
        $bytes = [IO.File]::ReadAllBytes((Join-Path $stage $file))
        $stream = [IO.MemoryStream]::new($bytes)
        try {
            $actual = (Get-FileHash -Algorithm SHA256 -InputStream $stream).Hash
        } finally {
            $stream.Dispose()
        }
        if ($actual -ne $expected[$file]) { throw "SHA256 mismatch for $file" }
        $verified[$file] = $bytes
    }
    # Use well-known SIDs so the commands also work on localized Windows.
    $admins = 'S-1-5-32-544'
    $system = 'S-1-5-18'
    $users = 'S-1-5-32-545'
    $trusted = @($admins, $system)
    $readRights = [int][Security.AccessControl.FileSystemRights]'ReadAndExecute, Synchronize'

    function Assert-QuietSleepAccess($item, [switch]$Tree) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Unexpected reparse point: $($item.FullName)"
        }
        $acl = Get-Acl -LiteralPath $item.FullName
        $descriptor = [Security.AccessControl.RawSecurityDescriptor]::new(
            $acl.GetSecurityDescriptorBinaryForm(), 0)
        if ($null -eq $descriptor.DiscretionaryAcl -or $descriptor.Owner.Value -notin $trusted) {
            throw "Missing DACL or untrusted owner: $($item.FullName)"
        }
        foreach ($rule in $descriptor.DiscretionaryAcl) {
            if ($rule.AceQualifier -eq 'AccessAllowed' -and
                ($Tree -or -not $rule.AceFlags.HasFlag([Security.AccessControl.AceFlags]::InheritOnly)) -and
                $rule.SecurityIdentifier.Value -notin $trusted -and
                ($rule.AccessMask -band (-bnot $readRights))) {
                throw "Non-administrator can write: $($item.FullName) ($($rule.SecurityIdentifier))"
            }
        }
        if ($Tree -and $item.PSIsContainer) {
            foreach ($child in Get-ChildItem -LiteralPath $item.FullName -Force) {
                Assert-QuietSleepAccess $child -Tree
            }
        }
    }

    Assert-QuietSleepAccess (Get-Item -LiteralPath $parent -Force)
    if (-not (Test-Path -LiteralPath $install)) {
        New-Item -ItemType Directory -Path $install | Out-Null
        icacls.exe $install /setowner "*$admins"
        if ($LASTEXITCODE -ne 0) { throw 'Cannot set the installation directory owner' }
    }
    $item = Get-Item -LiteralPath $install -Force
    if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'The installation path must be a regular directory'
    }
    icacls.exe $install /grant:r "*${admins}:(OI)(CI)F" "*${system}:(OI)(CI)F" "*${users}:(OI)(CI)RX"
    if ($LASTEXITCODE -ne 0) { throw 'Cannot grant the installation directory permissions' }
    icacls.exe $install /inheritance:r
    if ($LASTEXITCODE -ne 0) { throw 'Cannot remove inherited installation directory permissions' }
    Assert-QuietSleepAccess (Get-Item -LiteralPath $install -Force) -Tree

    foreach ($folder in 'scripts', 'gates') {
        $target = Join-Path $install $folder
        if (-not (Test-Path -LiteralPath $target)) {
            New-Item -ItemType Directory -Path $target | Out-Null
            icacls.exe $target /setowner "*$admins"
            if ($LASTEXITCODE -ne 0) { throw "Cannot set the $folder directory owner" }
        }
        if (-not (Test-Path -LiteralPath $target -PathType Container)) {
            throw "The $folder path must be a directory"
        }
        Assert-QuietSleepAccess (Get-Item -LiteralPath $target -Force)
    }
    foreach ($file in $verified.Keys) {
        $destination = Join-Path $install $file
        [IO.File]::WriteAllBytes($destination, $verified[$file])
        icacls.exe $destination /setowner "*$admins"
        if ($LASTEXITCODE -ne 0) { throw "Cannot set the owner of $file" }
        Assert-QuietSleepAccess (Get-Item -LiteralPath $destination -Force)
    }
    $script = Join-Path $install 'scripts/quiet_sleep.py'
    $owner = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $action = New-ScheduledTaskAction -Execute 'C:\ProgramData\DevEnv\python311\pythonw.exe' `
        -Argument "-I -B `"$script`""
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $owner
    $principal = New-ScheduledTaskPrincipal -UserId $owner -LogonType Interactive -RunLevel Highest
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
        -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -Hidden
    Register-ScheduledTask -TaskPath '\DevEnv\' -TaskName 'DevEnv Quiet Sleep' -Action $action `
        -Trigger $trigger -Principal $principal -Settings $settings

Repeat the copy after each change to these files. The FanControl executable
named in the policy must also be writable only by administrators.

Normal settings are restored on a handled stop signal or Windows session end.
A forced process termination or power loss can bypass cleanup. The next start
attempts restoration again before monitoring. The elevated task stores
quiet-sleep-gpu.json in the state folder beside the installed scripts folder.
That folder inherits the quiet-sleep installation directory ACL. Administrators
and SYSTEM can write there, and Users have read and execute access.
The file records each GPU's original power limit and whether quiet mode locked
its graphics clocks. The quiet-sleep-YYYY-MM.jsonl logs live in the same
state folder.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, suppress
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from time import monotonic as _monotonic, sleep as _sleep

if __package__:
    from . import pc_state
    from .away_recorder import InputReading, WindowsSignals
else:
    import sys
    # -I leaves the script folder off sys.path; the installed folder is administrator-only.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pc_state
    from away_recorder import InputReading, WindowsSignals


INSTALLED_FILES = (
    "scripts/quiet_sleep.py",
    "scripts/quiet_sleep.json",
    "scripts/away_recorder.py",
    "scripts/pc_state.py",
    "scripts/dev_state.py",
    "scripts/devenv_vars.py",
    "gates/protected_env.py",
)
DEFAULT_POLICY = Path(__file__).with_suffix(".json")
RETRY_SECONDS = 30
SESSION_RESTORE_SECONDS = 5
SESSION_RESTORE_ATTEMPTS = 3
MIN_COMMAND_SECONDS = 1
LIMIT_QUERY = ("--query-gpu=uuid,power.min_limit,power.default_limit,power.limit",
               "--format=csv,noheader,nounits")
GPU_STATE_FILE = "quiet-sleep-gpu.json"
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


@dataclass(frozen=True)
class Policy:
    fancontrol_exe: Path
    quiet_config: str
    normal_config: str
    nvidia_smi: str
    graphics_clocks_mhz: tuple[int, int] | None = None
    idle_seconds: float = 900
    poll_seconds: float = 1
    confirm_seconds: float = 5

    @classmethod
    def load(cls, path):
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        for key in ("fancontrol_exe", "quiet_config", "normal_config", "nvidia_smi"):
            if not isinstance(values.get(key), str) or not values[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
        # {ProgramFilesX86} and {System} come from Windows known folders, not from the
        # environment, which a standard process of the same account could change.
        # The elevated task runs these programs, so a bare name or relative path (searched or resolved
        # in places another account may write) is refused.
        for key in ("fancontrol_exe", "nvidia_smi"):
            if not Path(known_folders(values[key])).is_absolute():
                raise ValueError(f"{key} must be an absolute path or start with a known folder")
        values["fancontrol_exe"] = Path(known_folders(values["fancontrol_exe"])).resolve()
        values["nvidia_smi"] = known_folders(values["nvidia_smi"])
        clocks = values.get("graphics_clocks_mhz")
        if clocks is not None:
            if (not isinstance(clocks, list) or len(clocks) != 2
                    or any(type(value) is not int or value < 1 for value in clocks)
                    or clocks[0] > clocks[1]):
                raise ValueError("graphics_clocks_mhz must be null or a positive [min, max] pair")
            values["graphics_clocks_mhz"] = tuple(clocks)
        policy = cls(**values)
        for seconds in (policy.idle_seconds, policy.poll_seconds):
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("idle_seconds and poll_seconds must be positive and finite")
        return policy


KNOWN_FOLDERS = {
    "{ProgramFilesX86}": "{7C5A40EF-A0FB-4BFC-874A-C0F2E0B9FA8E}",
    "{System}": "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}",
}


def known_folder(token):
    from ctypes import wintypes

    class Guid(ctypes.Structure):
        _fields_ = [("data1", wintypes.DWORD), ("data2", wintypes.WORD),
                    ("data3", wintypes.WORD), ("data4", ctypes.c_ubyte * 8)]

    guid = Guid()
    ole32 = ctypes.WinDLL("ole32")
    if ole32.CLSIDFromString(ctypes.c_wchar_p(KNOWN_FOLDERS[token]), ctypes.byref(guid)):
        raise OSError(f"Invalid known folder {token}")
    path = ctypes.c_wchar_p()
    shell32 = ctypes.WinDLL("shell32")
    if shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(path)):
        raise OSError(f"Known folder {token} is unavailable")
    try:
        return path.value
    finally:
        ole32.CoTaskMemFree(path)


def known_folders(value):
    for token in KNOWN_FOLDERS:
        if token in value:
            value = value.replace(token, known_folder(token))
    return value


def run_hidden(args, *, cwd=None, timeout=5):
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return subprocess.run(args, cwd=cwd, startupinfo=startup,
                          creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
                          capture_output=True, encoding="utf-8", errors="replace",
                          check=True, timeout=timeout).stdout


@dataclass(frozen=True)
class GpuLimits:
    minimum: str
    default: str
    current: str


def gpu_limits(output):
    limits = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            uuid, minimum, default, current = (field.strip() for field in line.split(","))
            low, normal, original = Decimal(minimum), Decimal(default), Decimal(current)
        except (ValueError, InvalidOperation):
            continue
        if (not GPU_UUID.fullmatch(uuid) or uuid in limits
                or not all(value.is_finite() for value in (low, normal, original))
                or not 0 < low <= min(normal, original)):
            continue
        limits[uuid] = GpuLimits(format(low, "f"), format(normal, "f"), format(original, "f"))
    if not limits:
        raise ValueError("nvidia-smi reported no power limits")
    return limits


def log_event(directory, event, **fields):
    now = datetime.now(timezone.utc)
    # A log that cannot be written must not stop the monitor or a pending restore.
    with suppress(OSError):
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f"quiet-sleep-{now:%Y-%m}.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps({"type": event, "at": now.isoformat(), **fields}) + "\n")


class QuietSleep:
    def __init__(self, policy, *, elevated, command, log, state_directory):
        self.policy = policy
        self.elevated = elevated
        self.command = command
        self.log = log
        self.gpu_state_path = state_directory / GPU_STATE_FILE
        # Commands that succeeded in this process take precedence over a failed state write.
        self.clock_locks = {}
        # GPUs whose power limit is already back; a retry must never set it again.
        self.power_restored = set()
        self.previous_tick = None
        self.previous_sample_at = None
        self.silent_since = None
        self.quiet = False
        self.retry_at = None

    def run(self, args, *, deadline=None, **options):
        if deadline is not None:
            # Every command still gets a short try after the shared deadline, so one slow command
            # cannot keep the later GPUs and FanControl from being restored at session end.
            options["timeout"] = max(deadline - _monotonic(), MIN_COMMAND_SECONDS)
        return self.command(args, **options)

    def fan(self, config, *, deadline=None):
        exe = self.policy.fancontrol_exe
        self.run((str(exe), "-c", config), cwd=exe.parent, deadline=deadline)
        # The command's exit code alone does not show that FanControl loaded the file.
        state = exe.parent / "Configurations" / "CACHE"
        confirm_by = _monotonic() + self.policy.confirm_seconds
        if deadline is not None:
            confirm_by = min(confirm_by, deadline)
        while True:
            try:
                current = json.loads(state.read_text(encoding="utf-8-sig")).get("CurrentConfigFileName")
            except (OSError, ValueError, AttributeError):
                current = None
            if current == config:
                return
            remaining = confirm_by - _monotonic()
            if remaining <= 0:
                raise RuntimeError(f"FanControl reports {current!r} instead of {config!r}")
            _sleep(min(0.2, remaining))

    def gpu(self, *args, deadline=None):
        return self.run((self.policy.nvidia_smi, *args), deadline=deadline)

    def read_gpu_state(self):
        try:
            state = json.loads(self.gpu_state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}, False
        if not isinstance(state, dict) or not state:
            raise ValueError("Invalid quiet sleep GPU state")
        changed = False
        for uuid, record in state.items():
            if isinstance(record, str):
                # The old format did not record whether a clock lock succeeded.
                state[uuid] = record = {"power_limit": record, "locked": False}
                changed = True
            if not isinstance(record, dict):
                raise ValueError("Invalid quiet sleep GPU state")
            limit = record.get("power_limit")
            if (not GPU_UUID.fullmatch(uuid) or not isinstance(limit, str)
                    or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", limit) or Decimal(limit) <= 0
                    or type(record.get("locked")) is not bool
                    or type(record.get("power_restored", False)) is not bool):
                raise ValueError("Invalid quiet sleep GPU state")
            if uuid in self.power_restored and not record.get("power_restored"):
                record["power_restored"] = True
                changed = True
            locked = self.clock_locks.get(uuid, record["locked"])
            if locked != record["locked"]:
                record["locked"] = locked
                changed = True
        return state, changed

    def failure(self, action, exc, *, reason):
        details = {"action": action, "reason": reason, "error": str(exc)}
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            details["stderr"] = exc.stderr.strip()
        self.log("failure", **details)

    def restore(self, reason, *, deadline=None):
        actions, failures = {}, []

        def attempt(action, value, apply, *args, **kwargs):
            try:
                result = apply(*args, **kwargs)
            except Exception as exc:
                failures.append((action, exc))
                return None
            actions[action] = value
            return result

        restore_fan = partial(attempt, "fancontrol", self.policy.normal_config,
                              self.fan, self.policy.normal_config, deadline=deadline)
        if reason != "session_end":
            restore_fan()
        originals = {}
        if self.elevated:
            saved = attempt("read_gpu_state", self.gpu_state_path.name, self.read_gpu_state)
            if saved is not None:
                originals, state_changed = saved
            if originals:
                # Power limits first: they outlast the session, while clocks and fans matter less.
                restored = set()
                for uuid, record in originals.items():
                    if record.get("power_restored"):
                        restored.add(uuid)
                        continue
                    power = record["power_limit"]
                    attempt(f"gpu_power_{uuid}", power, self.gpu, "-i", uuid, "-pl", power,
                            deadline=deadline)
                    if f"gpu_power_{uuid}" in actions:
                        restored.add(uuid)
                        self.power_restored.add(uuid)
                        record["power_restored"] = True
                        state_changed = True
                for uuid, record in originals.items():
                    if record["locked"]:
                        action = f"gpu_clocks_{uuid}"
                        attempt(action, "reset", self.gpu, "-i", uuid, "-rgc", deadline=deadline)
                        if action in actions:
                            self.clock_locks[uuid] = record["locked"] = False
                            state_changed = True
                        else:
                            restored.discard(uuid)
                # A GPU already back to its own limit leaves the record, so a later retry for another
                # GPU or FanControl never overwrites a limit the owner set after returning.
                remaining = {uuid: record for uuid, record in originals.items() if uuid not in restored}
                if remaining != originals or state_changed:
                    if remaining:
                        attempt("write_gpu_state", self.gpu_state_path.name, pc_state.write_state,
                                self.gpu_state_path, remaining)
                    else:
                        attempt("delete_gpu_state", self.gpu_state_path.name, self.gpu_state_path.unlink)
        else:
            self.log("gpu_skipped", reason=reason, detail="not elevated")
        if reason == "session_end":
            restore_fan()

        event = "exit" if self.quiet else "restore"
        if failures:
            self.retry_at = _monotonic() + RETRY_SECONDS
        else:
            self.quiet = False
            self.retry_at = None
            self.clock_locks.clear()
        self.log(event, reason=reason, ok=not failures, actions=actions)
        for action, exc in failures:
            self.failure(action, exc, reason=reason)
        return not failures

    def enter(self):
        actions = {}
        # Mark the transition before the first command so partial entry restores as an exit.
        self.quiet = True
        if self.elevated:
            originals, _ = self.read_gpu_state()
            limits = gpu_limits(self.gpu(*LIMIT_QUERY))
            if originals.keys() - limits.keys():
                raise ValueError("Cannot re-enter quiet mode while recorded GPU limits are unavailable")
            for uuid, limit in limits.items():
                # Limits are only changed after this record is written, so the current limit is the owner's.
                record = originals.setdefault(uuid, {"power_limit": limit.current, "locked": False})
                if record.pop("power_restored", False) or uuid in self.power_restored:
                    # Its limit was already returned, so the current limit is the owner's again.
                    record["power_limit"] = limit.current
            pc_state.write_state(self.gpu_state_path, originals)
            self.power_restored.difference_update(limits)
        self.fan(self.policy.quiet_config)
        actions["fancontrol"] = self.policy.quiet_config
        if self.elevated:
            for uuid, limit in limits.items():
                self.gpu("-i", uuid, "-pl", limit.minimum)
                actions[f"gpu_power_{uuid}"] = limit.minimum
                if self.policy.graphics_clocks_mhz:
                    low, high = self.policy.graphics_clocks_mhz
                    clocks = f"{low},{high}"
                    # Record the lock first, so a stop right after -lgc still resets it next time.
                    self.clock_locks[uuid] = originals[uuid]["locked"] = True
                    pc_state.write_state(self.gpu_state_path, originals)
                    # A failed or timed-out -lgc may still have applied, so the record stays.
                    self.gpu("-i", uuid, "-lgc", clocks)
                    actions[f"gpu_clocks_{uuid}"] = clocks
        else:
            self.log("gpu_skipped", reason="silent_idle", detail="not elevated")
        self.log("enter", reason="silent_idle", actions=actions)
        self.retry_at = None

    def observe(self, sample, now, *, allow_quiet=True):
        reading = sample.input
        valid_input = isinstance(reading, InputReading)
        tick = reading.tick if valid_input else None
        new_input = valid_input and self.previous_tick is not None and tick != self.previous_tick
        gap = (self.previous_sample_at is not None
               and now - self.previous_sample_at > 3 * self.policy.poll_seconds)
        self.previous_tick, self.previous_sample_at = tick, now

        reason = None
        if not allow_quiet:
            reason = "session_end"
        elif new_input or (valid_input and reading.seconds < self.policy.idle_seconds and self.quiet):
            reason = "input"
        elif sample.audio_playing is True:
            reason = "audio"
        elif not valid_input or sample.audio_playing is not False:
            reason = "signal_unavailable"
        elif gap:
            reason = "sample_gap"
        if reason:
            self.silent_since = None
            if self.quiet and self.retry_at is None:
                return self.restore(reason)

        wants_quiet = False
        if allow_quiet and valid_input and sample.audio_playing is False:
            if self.silent_since is None:
                self.silent_since = now
            wants_quiet = (reason is None and reading.seconds >= self.policy.idle_seconds
                           and now - self.silent_since >= self.policy.idle_seconds)

        if self.retry_at is not None:
            if _monotonic() < self.retry_at:
                return False
            if not wants_quiet:
                return self.restore(reason or "retry")
            try:
                self.enter()
            except Exception as exc:
                self.failure("enter", exc, reason="silent_idle")
                self.retry_at = _monotonic() + RETRY_SECONDS
                return False
        elif not self.quiet and wants_quiet:
            self.enter()
        return True


def monitor(controller):
    stopping = False
    session_requested = False
    session_confirmed = False
    session_restored = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    def end_session(ending):
        nonlocal session_requested, session_confirmed, session_restored
        session_requested = ending is not False
        session_confirmed = ending is True
        if not session_requested:
            session_restored = False
            return
        controller.silent_since = None
        # Windows can end the process after this broadcast. Share the deadline across commands.
        deadline = _monotonic() + SESSION_RESTORE_SECONDS
        for _ in range(SESSION_RESTORE_ATTEMPTS):
            if session_restored or _monotonic() >= deadline:
                break
            session_restored = controller.restore("session_end", deadline=deadline)
        if session_confirmed and session_restored:
            stop()

    with ExitStack() as resources:
        try:
            for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                if hasattr(signal, name):
                    number = getattr(signal, name)
                    resources.callback(signal.signal, number, signal.signal(number, stop))
            controller.restore("startup")
            signals = WindowsSignals(resources, on_end_session=end_session, gpu=False)
            while not stopping:
                sample = signals.sample()
                if stopping:
                    break
                restored = controller.observe(sample, time.monotonic(), allow_quiet=not session_requested)
                if session_requested and restored:
                    session_restored = True
                    if session_confirmed:
                        stop()
                if not stopping:
                    time.sleep(controller.policy.poll_seconds)
        except KeyboardInterrupt:
            stop()
        except Exception as exc:
            controller.restore("exception")
            controller.failure("monitor", exc, reason="exception")
            return 1

        return int(not (session_restored or controller.restore("shutdown")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    args = parser.parse_args(argv)
    # Logs and the GPU record share the folder beside the installed scripts, which only administrators can
    # write when installed under C:\ProgramData\DevEnv; no other account can redirect or block them.
    state_directory = Path(__file__).resolve().parent.parent / "state"
    log = partial(log_event, state_directory)
    try:
        policy = Policy.load(args.policy)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        log("failure", action="load_policy", reason="startup", error=str(exc))
        return 1
    if not hasattr(ctypes, "windll"):
        log("failure", action="platform", reason="startup", error="Windows required")
        return 1
    try:
        elevated = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (OSError, AttributeError) as exc:
        log("failure", action="check_elevation", reason="startup", error=str(exc))
        elevated = False
    return monitor(QuietSleep(policy, elevated=elevated, command=run_hidden, log=log,
                              state_directory=state_directory))


if __name__ == "__main__":
    raise SystemExit(main())
