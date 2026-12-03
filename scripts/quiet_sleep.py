"""Restore normal cooling at startup and quiet the PC during silent idle time.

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
that can write this checkout's Git metadata, so Git runs only without elevation.
Step 1, in a normal (not elevated) PowerShell in the checkout, after the change
is merged and reviewed:

    $stage = Join-Path $env:LOCALAPPDATA 'quiet-sleep-stage'
    New-Item -ItemType Directory -Force $stage | Out-Null
    git fetch origin
    $commit = git rev-parse origin/main
    'quiet_sleep.py', 'quiet_sleep.json', 'away_recorder.py', 'pc_state.py',
        'dev_state.py', 'devenv_vars.py' | ForEach-Object {
            # cmd.exe /d skips AutoRun; its redirection keeps Git's bytes exactly.
            cmd /d /c "git show ${commit}:scripts/$_ > `"$stage\$_`"" }

Before step 2, read the staged files' difference from the installed copy (for
example with git diff --no-index) and check it against the reviewed pull request.

Step 2, in an elevated PowerShell (no Git, only a copy into a folder that only
administrators can write; C:\ProgramData\DevEnv inherits that ACL):

    $stage = Join-Path $env:LOCALAPPDATA 'quiet-sleep-stage'
    $target = 'C:\ProgramData\DevEnv\quiet-sleep\scripts'
    New-Item -ItemType Directory -Force $target | Out-Null
    Copy-Item "$stage\*" $target -Force
    $owner = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $action = New-ScheduledTaskAction -Execute 'C:\ProgramData\DevEnv\python311\pythonw.exe' `
        -Argument "-I -B `"$target\quiet_sleep.py`""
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
attempts restoration again before monitoring. See quiet-sleep-YYYY-MM.jsonl in
the pc-load state directory for transitions and command failures.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import partial
import json
import math
import os
from pathlib import Path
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


DEFAULT_POLICY = Path(__file__).with_suffix(".json")
RETRY_SECONDS = 30
LIMIT_QUERY = ("--query-gpu=index,power.min_limit,power.default_limit",
               "--format=csv,noheader,nounits")


@dataclass(frozen=True)
class Policy:
    fancontrol_exe: Path
    quiet_config: str
    normal_config: str
    nvidia_smi: str = "nvidia-smi"
    graphics_clocks_mhz: tuple[int, int] | None = None
    idle_seconds: float = 900
    poll_seconds: float = 1
    confirm_seconds: float = 5

    @classmethod
    def load(cls, path):
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        for key in ("fancontrol_exe", "quiet_config", "normal_config", "nvidia_smi"):
            if key == "nvidia_smi" and key not in values:
                continue
            if not isinstance(values.get(key), str) or not values[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
        # {ProgramFilesX86} and {System} come from Windows known folders, not from the
        # environment, which a standard process of the same account could change.
        values["fancontrol_exe"] = (path.parent / known_folders(values["fancontrol_exe"])).resolve()
        if "nvidia_smi" in values:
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


def run_hidden(args, *, cwd=None):
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return subprocess.run(args, cwd=cwd, startupinfo=startup,
                          creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
                          capture_output=True, encoding="utf-8", errors="replace",
                          check=True, timeout=5).stdout


def gpu_limits(output):
    limits = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        # A GPU without readable limits is skipped so the others can still be restored.
        try:
            index, minimum, default = (field.strip() for field in line.split(","))
            low, normal = Decimal(minimum), Decimal(default)
        except (ValueError, InvalidOperation):
            continue
        if (not index.isascii() or not index.isdecimal() or index in limits
                or not low.is_finite() or not normal.is_finite() or not 0 < low <= normal):
            continue
        limits[index] = (format(low, "f"), format(normal, "f"))
    if not limits:
        raise ValueError("nvidia-smi reported no power limits")
    return limits


def log_event(directory, event, **fields):
    now = datetime.now(timezone.utc)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"quiet-sleep-{now:%Y-%m}.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps({"type": event, "at": now.isoformat(), **fields}) + "\n")


class QuietSleep:
    def __init__(self, policy, *, elevated, command, log):
        self.policy = policy
        self.elevated = elevated
        self.command = command
        self.log = log
        self.limits = {}
        self.previous_tick = None
        self.previous_sample_at = None
        self.silent_since = None
        self.quiet = False
        self.retry_at = 0

    def fan(self, config):
        exe = self.policy.fancontrol_exe
        self.command((str(exe), "-c", config), cwd=exe.parent)
        # The command's exit code alone does not show that FanControl loaded the file.
        state = exe.parent / "Configurations" / "CACHE"
        deadline = _monotonic() + self.policy.confirm_seconds
        while True:
            try:
                current = json.loads(state.read_text(encoding="utf-8-sig")).get("CurrentConfigFileName")
            except (OSError, ValueError, AttributeError):
                current = None
            if current == config:
                return
            if _monotonic() >= deadline:
                raise RuntimeError(f"FanControl reports {current!r} instead of {config!r}")
            _sleep(0.2)

    def gpu(self, *args):
        return self.command((self.policy.nvidia_smi, *args))

    def failure(self, action, exc, *, reason):
        details = {"action": action, "reason": reason, "error": str(exc)}
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            details["stderr"] = exc.stderr.strip()
        self.log("failure", **details)

    def restore(self, reason, *, discover=False):
        actions, failures = {}, []

        def attempt(action, value, apply, *args):
            try:
                result = apply(*args)
            except Exception as exc:
                failures.append((action, exc))
                return None
            actions[action] = value
            return result

        attempt("fancontrol", self.policy.normal_config, self.fan, self.policy.normal_config)
        if self.elevated:
            if discover or not self.limits:
                self.limits = attempt("query_gpu_limits", list(LIMIT_QUERY),
                                      lambda: gpu_limits(self.gpu(*LIMIT_QUERY))) or {}
            if self.limits:
                for index, (_, default) in self.limits.items():
                    attempt(f"gpu_power_{index}", default, self.gpu, "-i", index, "-pl", default)
                    attempt(f"gpu_clocks_{index}", "reset", self.gpu, "-i", index, "-rgc")
            else:
                attempt("gpu_clocks", "reset", self.gpu, "-rgc")
        else:
            self.log("gpu_skipped", reason=reason, detail="not elevated")

        event = "exit" if self.quiet else "restore"
        # A failed restore stays pending: the monitor retries it instead of leaving quiet settings.
        self.quiet = bool(failures)
        self.retry_at = _monotonic() + RETRY_SECONDS if failures else 0
        self.log(event, reason=reason, ok=not failures, actions=actions)
        for action, exc in failures:
            self.failure(action, exc, reason=reason)
        return not failures

    def enter(self):
        actions = {}
        # Mark the transition before the first command so partial entry restores as an exit.
        self.quiet = True
        self.fan(self.policy.quiet_config)
        actions["fancontrol"] = self.policy.quiet_config
        if self.elevated:
            for index, (minimum, _) in self.limits.items():
                self.gpu("-i", index, "-pl", minimum)
                actions[f"gpu_power_{index}"] = minimum
                if self.policy.graphics_clocks_mhz:
                    low, high = self.policy.graphics_clocks_mhz
                    clocks = f"{low},{high}"
                    self.gpu("-i", index, "-lgc", clocks)
                    actions[f"gpu_clocks_{index}"] = clocks
        else:
            self.log("gpu_skipped", reason="silent_idle", detail="not elevated")
        self.log("enter", reason="silent_idle", actions=actions)

    def observe(self, sample, now):
        reading = sample.input
        valid_input = isinstance(reading, InputReading)
        tick = reading.tick if valid_input else None
        new_input = valid_input and self.previous_tick is not None and tick != self.previous_tick
        gap = (self.previous_sample_at is not None
               and now - self.previous_sample_at > 3 * self.policy.poll_seconds)
        self.previous_tick, self.previous_sample_at = tick, now

        reason = None
        if new_input or (valid_input and reading.seconds < self.policy.idle_seconds and self.quiet):
            reason = "input"
        elif sample.audio_playing is True:
            reason = "audio"
        elif not valid_input or sample.audio_playing is not False:
            reason = "signal_unavailable"
        elif gap:
            reason = "sample_gap"
        if reason:
            self.silent_since = None
            if self.quiet:
                if _monotonic() < self.retry_at:
                    return False
                return self.restore(reason)

        if valid_input and sample.audio_playing is False:
            if self.silent_since is None:
                self.silent_since = now
            if (not self.quiet and reading.seconds >= self.policy.idle_seconds
                    and now - self.silent_since >= self.policy.idle_seconds):
                self.enter()
        return True


def monitor(controller):
    stopping = False
    session_result = None

    def stop(*_):
        nonlocal stopping
        stopping = True

    def end_session():
        nonlocal session_result
        stop()
        # Restore before returning to Windows, which can end the process after this broadcast.
        if session_result is None:
            session_result = False
            session_result = controller.restore("session_end")

    failed = False
    with ExitStack() as resources:
        try:
            for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                if hasattr(signal, name):
                    number = getattr(signal, name)
                    resources.callback(signal.signal, number, signal.signal(number, stop))
            if not controller.restore("startup", discover=True):
                # Keep running: the pending restore is retried while monitoring.
                failed = True
            signals = WindowsSignals(resources, on_end_session=end_session, gpu=False)
            while not stopping:
                sample = signals.sample()
                if stopping:
                    break
                if not controller.observe(sample, time.monotonic()):
                    failed = True
                if not stopping:
                    time.sleep(controller.policy.poll_seconds)
        except KeyboardInterrupt:
            stop()
        except Exception as exc:
            controller.restore("exception")
            controller.failure("monitor", exc, reason="exception")
            return 1

        if session_result is None:
            session_result = controller.restore("shutdown")
        return int(failed or not session_result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    args = parser.parse_args(argv)
    log = partial(log_event, pc_state.state_directory())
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
    return monitor(QuietSleep(policy, elevated=elevated, command=run_hidden, log=log))


if __name__ == "__main__":
    raise SystemExit(main())
