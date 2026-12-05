"""Free physical RAM by gracefully closing restorable apps in the owner's desktop.

Never add browsers, editors with in-memory drafts, or games to the closable
list. Unsaved state cannot be detected reliably.
"""
from collections import defaultdict, deque
from contextlib import ExitStack, closing, contextmanager
import ctypes as C
from ctypes import wintypes as W
from dataclasses import asdict, dataclass, replace
from fnmatch import fnmatchcase
import json
import math
import os
from pathlib import PureWindowsPath
import re
import subprocess
import time

from . import gpu_run, pc_state
from .away_recorder import CoreAudio, api, com_method, com_out, guid


POLICY_FILE = "idle-local-ai-away-apps-policy.json"
RESTORE_FILE = "idle-local-ai-away-apps-restore.json"
IO_SECONDS = 60
CLOSE_SECONDS = 20
RELAUNCH_SECONDS = 60
RELAUNCH_RETRY_SECONDS = (60, 300, 900, 3600)
CLOSABLE_RULES = ("Never add browsers, editors with in-memory drafts, or games to the closable list. "
                  "Unsaved state cannot be detected reliably.")
DEFAULT_IO_BYTES_PER_MINUTE = 256 * 1024
# Leave closing disabled until explicitly enabled after review.
CLOSING_ENABLED = False
GAME_LAUNCHERS = frozenset({
    "steam.exe", "epicgameslauncher.exe",
    "galaxyclient.exe", "galaxyclientservice.exe", "galaxyclient helper.exe",
    "ubisoftconnect.exe", "upc.exe", "uplay.exe", "uplaywebcore.exe",
    "ubisoftgamelauncher.exe", "ubisoftgamelauncher64.exe",
    "eadesktop.exe", "ealauncher.exe", "eabackgroundservice.exe", "origin.exe",
    "battle.net.exe", "battle.net launcher.exe",
    "xboxpcapp.exe", "xboxapp.exe", "gamingservices.exe", "gamingservicesnet.exe",
    "gamelaunchhelper.exe",
})
REQUIRED_PROTECTION = (
    "claude*.exe", "codex*.exe", "*\\openai.codex_*\\*", "pggb*.exe", "fancontrol*.exe",
    "legionspace*.exe", "legion space*.exe", "legionzone*.exe", "lztray.exe",
    "windhawk*.exe", "twinkle*.exe",
    # Games can lose unsaved progress on WM_CLOSE.
    "steam*.exe", "*\\steamapps\\*", "epicgameslauncher*.exe", "*\\epic games\\*",
    "cmd.exe", "powershell*.exe", "pwsh*.exe", "windowsterminal*.exe", "openconsole.exe",
    "conhost.exe", "mintty.exe", "bash.exe", "sh.exe", "zsh.exe", "fish.exe", "wsl*.exe",
    "wt.exe", "wezterm*.exe", "alacritty*.exe", "kitty.exe", "conemu*.exe", "cmder*.exe",
    "hyper.exe", "tabby.exe", "putty.exe", "securecrt.exe", "mobaxterm*.exe", "nu.exe",
    "explorer.exe", "taskmgr.exe", "applicationframehost.exe", "securityhealth*.exe",
    "msmpeng.exe", "msascui*.exe", "mssense.exe", "nissrv.exe", "avast*.exe",
    "mbam*.exe", "avp*.exe", "norton*.exe", "sentinel*.exe", "procmon*.exe",
)
SENSITIVE_ARG = re.compile(
    r"(?i)^(?:[-/]+)?(?:.*[-_])?(?:password|passwd|token|secret|api[-_]?key|credentials)(?:[=:]|$)"
)


class CloseNotSent(OSError):
    """No close message was posted."""


class CloseInterrupted(Exception):
    """Owner input interrupted a close, possibly after a window received WM_CLOSE."""

    def __init__(self, posted):
        self.posted = posted


def read_json(path, missing):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return missing


def is_local_path(value):
    path = PureWindowsPath(value)
    return path.is_absolute() and len(path.drive) == 2 and path.drive.endswith(":")


def matches(exe, patterns):
    path = exe.replace("/", "\\").casefold()
    name = PureWindowsPath(path).name
    return any(fnmatchcase(name, pattern) or fnmatchcase(path, pattern) for pattern in patterns)


def matches_closable(app, patterns):
    path = app.exe.replace("/", "\\").casefold()
    return (app.name.casefold() in patterns
            or any(fnmatchcase(path, pattern) for pattern in patterns if "\\" in pattern))


@dataclass(frozen=True)
class App:
    pid: int
    created: int
    exe: str
    working_set: int
    titles: tuple[str, ...] = ()
    protected: str | None = None

    @property
    def name(self):
        return PureWindowsPath(self.exe).name


@dataclass(frozen=True)
class Restart:
    pid: int
    created: int
    exe: str
    args: list[str]
    cwd: str
    owner: str
    requested_at: float = 0
    attempts: int = 0
    relaunched: tuple[int, int, float] | None = None
    requested_wall_at: float | None = None
    return_deadline: float | None = None  # Read older journals that used a return deadline.
    retry_at: float | None = None
    windows: tuple[tuple[int, str], ...] = ()
    show_requested: bool = False

    def __post_init__(self):
        if (type(self.pid) is not int or self.pid <= 0 or type(self.created) is not int
                or self.created <= 0 or not isinstance(self.owner, str) or not self.owner
                or not all(isinstance(path, str) and "\0" not in path and is_local_path(path)
                           for path in (self.exe, self.cwd))
                or not isinstance(self.args, list)
                or not all(isinstance(arg, str) and "\0" not in arg for arg in self.args)
                or type(self.requested_at) not in (int, float) or not math.isfinite(self.requested_at)
                or type(self.attempts) is not int or self.attempts < 0
                or any(value is not None and (type(value) not in (int, float) or not math.isfinite(value))
                       for value in (self.requested_wall_at, self.return_deadline, self.retry_at))):
            raise ValueError("Invalid app restore entry")
        if self.relaunched is not None:
            if (not self.attempts or not isinstance(self.relaunched, (tuple, list)) or len(self.relaunched) != 3
                    or not all(type(value) is int and value > 0 for value in self.relaunched[:2])
                    or type(self.relaunched[2]) not in (int, float) or not math.isfinite(self.relaunched[2])):
                raise ValueError("Invalid app relaunch identity")
            object.__setattr__(self, "relaunched", tuple(self.relaunched))
        if (type(self.show_requested) is not bool or not isinstance(self.windows, (tuple, list))
                or not all(isinstance(window, (tuple, list)) and len(window) == 2
                           and type(window[0]) is int and window[0] > 0
                           and isinstance(window[1], str) and "\0" not in window[1] for window in self.windows)):
            raise ValueError("Invalid app restore windows")
        object.__setattr__(self, "windows", tuple(tuple(window) for window in self.windows))


def unsaved(titles):
    return any("*" in title or "●" in title for title in titles)


class AwayApps:
    def __init__(self, state, desktop, log, *, clock=time.monotonic, wall_clock=time.time, sleep=time.sleep):
        self.policy = state / POLICY_FILE
        self.journal = state / RESTORE_FILE
        self.desktop = desktop
        self.log = log
        self.clock = clock
        self.wall_clock = wall_clock
        self.sleep = sleep
        self.unwritten_launches = {}

    def policy_settings(self, *, initialize=True):
        policy = read_json(self.policy, None)
        if initialize and policy is None and not self.policy.exists():
            policy = {"protected": list(REQUIRED_PROTECTION), "closable": [], "closable_rules": CLOSABLE_RULES,
                      "read_bytes_per_minute": DEFAULT_IO_BYTES_PER_MINUTE}
            pc_state.write_state(self.policy, policy)
        if not isinstance(policy, dict):
            raise ValueError("Invalid away-app policy")
        threshold = policy.get("read_bytes_per_minute")
        if type(threshold) is not int or threshold < 0:
            raise ValueError("Invalid away-app I/O threshold")

        def patterns(values):
            if not isinstance(values, list) or not all(isinstance(name, str) and name.strip() for name in values):
                raise ValueError("Invalid away-app executable patterns")
            return {name.strip().replace("/", "\\").casefold() for name in values}

        protected = set(REQUIRED_PROTECTION) | patterns(policy.get("protected"))
        closable = patterns(policy.get("closable", []))
        if initialize and "closable_rules" not in policy:
            pc_state.write_state(self.policy, {**policy, "closable_rules": CLOSABLE_RULES})
        if not CLOSING_ENABLED:
            closable = set()
        return protected, closable, min(threshold, DEFAULT_IO_BYTES_PER_MINUTE)

    def read_journal(self):
        rows = read_json(self.journal, [])
        if not isinstance(rows, list):
            raise ValueError("Invalid app restore journal")
        try:
            return [Restart(**row) for row in rows]
        except TypeError as exc:
            raise ValueError("Invalid app restore journal") from exc

    def save(self, records):
        pc_state.write_state(self.journal, [asdict(record) for record in records])

    def restore(self, reason, *, owner_away):
        """Return whether all entries for this user have been resolved."""
        records = self.read_journal()
        for index, record in enumerate(records):
            if record.owner != self.desktop.owner:
                continue
            app = PureWindowsPath(record.exe).name
            key = (record.pid, record.created)

            def update(entry):
                updated = records.copy()
                updated[index] = entry
                self.save([row for row in updated if row is not None])
                records[index] = entry

            try:
                record = self.unwritten_launches.get(key, record)
                if self.desktop.running(record):
                    # A live process can still act on WM_CLOSE after this poll.
                    if not owner_away and record.windows and self.desktop.restore_hidden(
                            record, lambda: update(replace(record, show_requested=True))):
                        update(None)
                        self.log("window_restored", app=app, reason=reason)
                else:
                    self.restore_exited(record, key, app, reason, update)
            except OSError:
                self.log("restore_failed", app=app, reason="could not check process or update restore journal")
        return not any(record is not None and record.owner == self.desktop.owner for record in records)

    def restore_exited(self, record, key, app, reason, update):
        def retry_delay(attempts):
            return RELAUNCH_RETRY_SECONDS[min(attempts, len(RELAUNCH_RETRY_SECONDS)) - 1]

        failure = "no visible application window within 60 seconds"
        if record.relaunched is None:
            if record.retry_at is not None and self.wall_clock() < record.retry_at:
                return
            attempt = record.attempts + 1
            record = replace(record, attempts=attempt, retry_at=self.wall_clock() + retry_delay(attempt))
            update(record)
            started = self.clock()
            try:
                pid, created = self.desktop.launch(record)
            except OSError:
                failure = "could not start process"
            else:
                record = replace(record, relaunched=(pid, created, started))
                self.unwritten_launches[key] = record
                update(record)
                self.unwritten_launches.pop(key, None)
        if record.relaunched is not None:
            pid, created, started = record.relaunched
            descendants = {}
            deadline = started + RELAUNCH_SECONDS
            while True:
                if self.desktop.relaunch_visible(pid, created, descendants):
                    update(None)
                    self.unwritten_launches.pop(key, None)
                    self.log("relaunched", app=app, reason=reason)
                    return
                remaining = deadline - self.clock()
                if not 0 < remaining <= RELAUNCH_SECONDS:
                    break
                self.sleep(min(1, remaining))
        record = replace(record, relaunched=None, retry_at=self.wall_clock() + retry_delay(record.attempts))
        update(record)
        self.log("relaunch_failed", app=app, reason=failure, attempt=record.attempts)
        self.unwritten_launches.pop(key, None)

    def reclaim(self, need_ram, min_commit, checkpoint, log, *, before_post=lambda: True, allow_close=True):
        """Try each eligible app once and measure available RAM after every close."""
        def audio_skip_reason():
            try:
                active_audio = self.desktop.audio_active()
            except OSError:
                return "audio session status unavailable"
            if active_audio is True:
                return "active audio session"
            if active_audio is not False:
                return "audio session status unavailable"
            return None

        def memory_status():
            checkpoint()
            commit, ram = self.desktop.memory()
            if commit < min_commit:
                log("skipped", reason="insufficient commit headroom")
                return "blocked"
            reason = audio_skip_reason()
            if reason is not None:
                log("skipped", reason=reason)
                return "blocked"
            return "ready" if ram >= need_ram else "shortfall"

        protected, closable, threshold = self.policy_settings()
        records = self.read_journal()
        status = memory_status()
        if status == "blocked":
            return False
        if allow_close and status == "shortfall" and self.desktop.total_ram() < need_ram:
            log("skipped", reason="model needs more RAM than the PC has installed")
            allow_close = False
        candidates = []
        unlisted = []
        for app in sorted(self.desktop.apps(), key=lambda app: -app.working_set):
            reason = app.protected
            if not reason and matches(app.exe, protected):
                reason = "protected executable"
            if not reason and unsaved(app.titles):
                reason = "unsaved window title"
            if not reason and any((r.pid, r.created) == (app.pid, app.created) for r in records):
                reason = "close already requested"
            if reason:
                log("skipped", app=app.name, reason=reason)
            elif not matches_closable(app, closable):
                unlisted.append(app)
            elif allow_close:
                candidates.append(app)
        observed = candidates + unlisted
        if not observed or (status == "ready" and not unlisted):
            return status == "ready"

        # Sample the process tree while waiting and closing. Use the latest sample
        # at least a minute old as a baseline, including browser network helpers.
        history = deque()

        def sample():
            now = self.clock()
            if not history or now - history[-1][0] >= 1:
                history.append((now, self.desktop.io_snapshot(observed)))
                while len(history) > 1 and now - history[1][0] >= IO_SECONDS:
                    history.popleft()

        def observe_close():
            checkpoint()
            sample()

        def io_skip_reason(app, limit):
            before = history[0][1].get(app.pid)
            after = self.desktop.io_snapshot([app]).get(app.pid)
            if (not before or not after or before.keys() != after.keys()
                    or any(snapshot.get(app.pid, {}).keys() != before.keys()
                           for _, snapshot in history)):
                return "incomplete process I/O history"
            deltas = [after[key] - before[key] for key in after]
            if any(delta < 0 for delta in deltas) or sum(deltas) > limit:
                return "recent download or other disk I/O"
            return None

        sample()
        while self.clock() - history[0][0] < IO_SECONDS:
            self.sleep(1)
            status = memory_status()
            if status == "blocked" or (status == "ready" and not unlisted):
                return status == "ready"
            sample()

        def skip_reason(app, protected, limit):
            return self.desktop.tree_protection(app, protected) or io_skip_reason(app, limit)

        def restart_candidate(app, limit):
            try:
                reason = skip_reason(app, protected, limit)
            except OSError:
                reason = "process tree information unavailable"
            if reason:
                log("skipped", app=app.name, reason=reason)
                return None
            try:
                return self.desktop.restart_info(app)
            except (OSError, ValueError):
                log("skipped", app=app.name, reason="restart information unavailable")
                return None

        for app in unlisted:
            checkpoint()
            sample()
            if restart_candidate(app, threshold) is not None:
                log("would_close", app=app.name, working_set_bytes=app.working_set,
                    reason="not on the closable list")

        for app in candidates:
            status = memory_status()
            if status != "shortfall":
                return status == "ready"
            sample()
            # Even a slow transfer can be interrupted by closing the app.
            record = restart_candidate(app, 0)
            if record is None:
                continue
            status = memory_status()
            if status != "shortfall":
                return status == "ready"

            def discard_unposted():
                if not records or records[-1] is not record:
                    return
                records.pop()
                try:
                    self.save(records)
                except OSError:
                    self.log("restore_failed", app=app.name, reason="could not update app restore journal")

            def confirm(windows=()):
                nonlocal record, journal_error
                if memory_status() != "shortfall":
                    return False
                # Window and process checks are complete. Persist the close time before the first post.
                record = replace(record, requested_at=self.clock(), requested_wall_at=self.wall_clock(),
                                 windows=windows)
                try:
                    self.save([*records, record])
                except OSError as exc:
                    journal_error = exc
                    raise
                records.append(record)
                return True

            def authorize_post():
                try:
                    current_protected, current_closable, _ = self.policy_settings(initialize=False)
                    if matches_closable(app, current_closable) and not matches(app.exe, current_protected):
                        reason = skip_reason(app, current_protected, 0)
                    else:
                        reason = "app approval changed before WM_CLOSE"
                except (OSError, ValueError) as exc:
                    raise CloseNotSent("policy or app status unavailable before WM_CLOSE") from exc
                reason = reason or audio_skip_reason()
                if reason is not None:
                    raise CloseNotSent(reason)
                return before_post()

            journal_error = None
            try:
                closed = self.desktop.close(app, observe_close, timeout=CLOSE_SECONDS, confirm=confirm,
                                            before_post=authorize_post)
            except CloseInterrupted as exc:
                if not exc.posted:
                    discard_unposted()
                raise
            except CloseNotSent as exc:
                discard_unposted()
                log("skipped", app=app.name, reason=str(exc) or "app changed before WM_CLOSE")
            except OSError as exc:
                if exc is journal_error:
                    raise
                log("skipped", app=app.name, reason="close could not be verified")
            else:
                if closed:
                    log("closed", app=app.name)
                else:
                    log("skipped", app=app.name, reason="still running after WM_CLOSE")
        return memory_status() == "ready"


IID_SESSION_MANAGER = guid("77aa99a0-1bd6-484f-8bc7-2c654c9a9b6f")


def audio_active():
    with ExitStack() as stack:
        audio = CoreAudio(stack)
        # Session activity also covers a silent stream. The meter adds coverage
        # for audible playback outside the shared-mode session list.
        playing = audio.playing()
        if playing is True:
            return True
        if playing is not False:
            raise OSError("Audio endpoint status unavailable")
        with com_out(audio.enumerator, 3, (C.c_int, W.DWORD), 2, 1) as endpoints:
            count = W.UINT()
            com_method(endpoints, 3, (C.POINTER(W.UINT),), C.byref(count))
            for index in range(count.value):
                with com_out(endpoints, 4, (W.UINT,), index) as endpoint:
                    with com_out(endpoint, 3, (C.POINTER(type(IID_SESSION_MANAGER)), W.DWORD, C.c_void_p),
                                 C.byref(IID_SESSION_MANAGER), 23, None) as manager:
                        with com_out(manager, 5, ()) as sessions:  # GetSessionEnumerator
                            total = C.c_int()
                            com_method(sessions, 3, (C.POINTER(C.c_int),), C.byref(total))
                            for number in range(total.value):
                                with com_out(sessions, 4, (C.c_int,), number) as session:
                                    status = C.c_int()
                                    com_method(session, 3, (C.POINTER(C.c_int),), C.byref(status))
                                    if status.value == 1:  # AudioSessionStateActive
                                        return True
    return False


class IoCounters(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in ("reads", "writes", "other", "read_bytes",
                                             "write_bytes", "other_bytes")]


class MemoryCounters(C.Structure):
    _fields_ = [("size", W.DWORD), ("faults", W.DWORD)] + [
        (name, C.c_size_t) for name in ("peak", "working_set", "peak_paged", "paged",
                                       "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]


class UnicodeString(C.Structure):
    _fields_ = [("length", W.USHORT), ("capacity", W.USHORT), ("buffer", C.c_void_p)]


class MonitorInfo(C.Structure):
    _fields_ = [("size", W.DWORD), ("monitor", W.RECT), ("work", W.RECT), ("flags", W.DWORD)]


class WindowsDesktop:
    memory = staticmethod(gpu_run.memory_headroom)
    audio_active = staticmethod(audio_active)
    QUERY = 0x1000  # PROCESS_QUERY_LIMITED_INFORMATION
    INSPECT = 0x0400 | 0x0010  # PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
    SYNCHRONIZE = 0x00100000

    @staticmethod
    def total_ram():
        kib = pc_state.total_memory_kib()
        if kib is None:
            raise OSError("Total physical memory unavailable")
        return kib * 1024 / 1e9

    def __init__(self):
        kernel = C.WinDLL("kernel32", use_last_error=True)
        user = C.WinDLL("user32", use_last_error=True)
        advapi = C.WinDLL("advapi32", use_last_error=True)
        ntdll = C.WinDLL("ntdll")
        shell = C.WinDLL("shell32", use_last_error=True)
        self.open_process = api(kernel, "OpenProcess", W.HANDLE, W.DWORD, W.BOOL, W.DWORD)
        self.close_handle = api(kernel, "CloseHandle", W.BOOL, W.HANDLE)
        self.times = api(kernel, "GetProcessTimes", W.BOOL, W.HANDLE, *([C.POINTER(W.FILETIME)] * 4))
        self.io = api(kernel, "GetProcessIoCounters", W.BOOL, W.HANDLE, C.POINTER(IoCounters))
        self.wait = api(kernel, "WaitForSingleObject", W.DWORD, W.HANDLE, W.DWORD)
        self.image = api(kernel, "QueryFullProcessImageNameW", W.BOOL, W.HANDLE, W.DWORD,
                         W.LPWSTR, C.POINTER(W.DWORD))
        self.read_process = api(kernel, "ReadProcessMemory", W.BOOL, W.HANDLE, C.c_void_p,
                                C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t))
        self.local_free = api(kernel, "LocalFree", C.c_void_p, C.c_void_p)
        self.drive_type = api(kernel, "GetDriveTypeW", W.UINT, W.LPCWSTR)
        self.open_token = api(advapi, "OpenProcessToken", W.BOOL, W.HANDLE, W.DWORD, C.POINTER(W.HANDLE))
        self.token_info = api(advapi, "GetTokenInformation", W.BOOL, W.HANDLE, C.c_int,
                              C.c_void_p, W.DWORD, C.POINTER(W.DWORD))
        self.sid_length = api(advapi, "GetLengthSid", W.DWORD, C.c_void_p)
        self.process_info = api(ntdll, "NtQueryInformationProcess", C.c_long,
                                W.HANDLE, W.ULONG, C.c_void_p, W.ULONG, C.POINTER(W.ULONG))
        self.argv = api(shell, "CommandLineToArgvW", C.POINTER(W.LPWSTR), W.LPCWSTR, C.POINTER(C.c_int))
        self.mem_info = api(kernel, "K32GetProcessMemoryInfo", W.BOOL, W.HANDLE,
                            C.POINTER(MemoryCounters), W.DWORD)
        self.window_pid = api(user, "GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))
        self.visible = api(user, "IsWindowVisible", W.BOOL, W.HWND)
        self.window_owner = api(user, "GetWindow", W.HWND, W.HWND, W.UINT)
        self.title = api(user, "GetWindowTextW", C.c_int, W.HWND, W.LPWSTR, C.c_int)
        self.window_class = api(user, "GetClassNameW", C.c_int, W.HWND, W.LPWSTR, C.c_int)
        self.enum_callback = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
        self.enum_windows = api(user, "EnumWindows", W.BOOL, self.enum_callback, W.LPARAM)
        self.style = api(user, "GetWindowLongW", W.LONG, W.HWND, C.c_int)
        self.iconic = api(user, "IsIconic", W.BOOL, W.HWND)
        self.zoomed = api(user, "IsZoomed", W.BOOL, W.HWND)
        self.window_rect = api(user, "GetWindowRect", W.BOOL, W.HWND, C.POINTER(W.RECT))
        self.monitor = api(user, "MonitorFromWindow", W.HMONITOR, W.HWND, W.DWORD)
        self.foreground = api(user, "GetForegroundWindow", W.HWND)
        self.monitor_info = api(user, "GetMonitorInfoW", W.BOOL, W.HMONITOR, C.POINTER(MonitorInfo))
        self.post = api(user, "PostMessageW", W.BOOL, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        self.show = api(user, "ShowWindowAsync", W.BOOL, W.HWND, C.c_int)
        self.cloak = api(C.WinDLL("dwmapi"), "DwmGetWindowAttribute", C.c_long,
                         W.HWND, W.DWORD, C.c_void_p, W.DWORD)
        system = C.create_unicode_buffer(32768)
        get_system = api(kernel, "GetSystemWindowsDirectoryW", W.UINT, W.LPWSTR, W.UINT)
        if not 0 < get_system(system, len(system)) < len(system):
            raise OSError("Windows system directory unavailable")
        self.system = PureWindowsPath(system.value)
        with self.process(os.getpid()) as handle:
            self.owner = self.sid(handle)

    @contextmanager
    def process(self, pid, access=QUERY):
        handle = self.open_process(access, False, pid)
        if not handle:
            raise C.WinError(C.get_last_error())
        try:
            yield handle
        finally:
            self.close_handle(handle)

    def sid(self, handle):
        token = W.HANDLE()
        if not self.open_token(handle, 8, C.byref(token)):  # TOKEN_QUERY
            raise OSError("Process token unavailable")
        try:
            size = W.DWORD()
            self.token_info(token, 1, None, 0, C.byref(size))  # TokenUser
            buffer = C.create_string_buffer(size.value)
            if not self.token_info(token, 1, buffer, size, C.byref(size)):
                raise OSError("Process user unavailable")
            sid = C.cast(buffer, C.POINTER(C.c_void_p)).contents
            return C.string_at(sid, self.sid_length(sid)).hex()
        finally:
            self.close_handle(token)

    def created(self, handle):
        times = [W.FILETIME() for _ in range(4)]
        if not self.times(handle, *(C.byref(value) for value in times)):
            raise OSError("Process creation time unavailable")
        return times[0].dwHighDateTime << 32 | times[0].dwLowDateTime

    def windows(self, *, for_restore=False):
        windows = defaultdict(list)

        @self.enum_callback
        def visit(hwnd, _):
            pid = W.DWORD()
            if not self.window_pid(hwnd, C.byref(pid)):
                return True
            title, name = C.create_unicode_buffer(32768), C.create_unicode_buffer(256)
            self.title(hwnd, title, len(title))
            self.window_class(hwnd, name, len(name))
            cloaked = W.DWORD()
            self.cloak(hwnd, 14, C.byref(cloaked), C.sizeof(cloaked))
            style = self.style(hwnd, -20)  # GWL_EXSTYLE
            visible = self.visible(hwnd) and not cloaked.value
            main = visible and not self.window_owner(hwnd, 4) and (
                not style & 0x80 or bool(style & 0x40000))  # GW_OWNER, TOOLWINDOW, APPWINDOW
            if for_restore and (name.value == "#32770" or style & 0x1):  # Dialog, WS_EX_DLGMODALFRAME
                main = False
            windows[pid.value].append((hwnd, title.value, name.value, main))
            return True

        if not self.enum_windows(visit, 0):
            raise OSError("Desktop windows unavailable")
        return windows

    def apps(self):
        from .local_llm import process_table

        windows_by_pid = self.windows()
        processes = process_table()
        for pid, windows in windows_by_pid.items():
            if pid == os.getpid() or not any(window[3] for window in windows):
                continue
            exe = f"PID {pid}"
            try:
                with self.process(pid) as handle:
                    exe = self.image_path(handle)
                    if self.sid(handle) != self.owner:
                        yield App(pid, 0, exe, 0, protected="different Windows user")
                        continue
                    if PureWindowsPath(exe).is_relative_to(self.system):
                        yield App(pid, 0, exe, 0, protected="Windows system executable")
                        continue
                    if PureWindowsPath(exe).name.casefold() in GAME_LAUNCHERS or self.has_game_launcher(pid, processes):
                        yield App(pid, 0, exe, 0, protected="game launcher or descendant")
                        continue
                    if any(main and self.fullscreen(hwnd) for hwnd, _, _, main in windows):
                        yield App(pid, 0, exe, 0, protected="fullscreen window")
                        continue
                    if any(name.casefold() in {"consolewindowclass", "cascadia_hosting_window_class",
                                               "virtualconsoleclass", "mintty"}
                           for _, _, name, _ in windows):
                        yield App(pid, 0, exe, 0, protected="terminal window")
                        continue
                    memory = MemoryCounters(size=C.sizeof(MemoryCounters))
                    if not self.mem_info(handle, C.byref(memory), memory.size):
                        raise OSError("Process working set unavailable")
                    yield App(pid, self.created(handle), exe, memory.working_set,
                              tuple(title for _, title, _, _ in windows))
            except OSError:
                yield App(pid, 0, exe, 0, protected="process information unavailable")

    @staticmethod
    def has_game_launcher(pid, processes):
        seen = set()
        while pid in processes and pid not in seen:
            seen.add(pid)
            pid, name = processes[pid]
            if name.casefold() in GAME_LAUNCHERS:
                return True
        return False

    def image_path(self, handle):
        path = C.create_unicode_buffer(32768)
        size = W.DWORD(len(path))
        if not self.image(handle, 0, path, C.byref(size)):
            raise OSError("Process image unavailable")
        return path.value

    def fullscreen(self, hwnd, *, unknown=False):
        if self.iconic(hwnd):
            return False
        # A maximized window fills the whole monitor when the taskbar hides itself, with or without a
        # title bar (a music player with its own skin has none). It is an ordinary window left in front;
        # full-screen video and games size a window to the monitor without maximizing it, and video in a
        # maximized window is still caught by the video-decode reading.
        if self.zoomed(hwnd):
            return False
        monitor = self.monitor(hwnd, 0)  # MONITOR_DEFAULTTONULL
        info = MonitorInfo(size=C.sizeof(MonitorInfo))
        if not monitor or not self.monitor_info(monitor, C.byref(info)):
            return unknown
        bounds = W.RECT()
        # DWM frame bounds omit the invisible resize borders of a maximized window.
        if (self.cloak(hwnd, 9, C.byref(bounds), C.sizeof(bounds)) != 0
                and not self.window_rect(hwnd, C.byref(bounds))):
            return unknown
        screen = info.monitor
        return (bounds.left <= screen.left and bounds.top <= screen.top
                and bounds.right >= screen.right and bounds.bottom >= screen.bottom)

    def foreground_fullscreen(self):
        hwnd = self.foreground()
        return self.fullscreen(hwnd, unknown=None) if hwnd else None

    @staticmethod
    def process_children(table):
        children = defaultdict(list)
        for pid, (parent, _) in table.items():
            children[parent].append(pid)
        return children

    def process_tree(self, app, table, children):
        seen, pending = set(), [app.pid]
        while pending:
            pid = pending.pop()
            if pid in seen or pid not in table:
                raise OSError("Process tree changed")
            seen.add(pid)
            with self.process(pid) as handle:
                created = self.created(handle)
                if pid == app.pid and created != app.created:
                    raise OSError("Process identity changed")
                # Toolhelp can retain a parent PID after its original process exits.
                if pid != app.pid and created < app.created:
                    continue
                yield pid, created, handle
            pending.extend(children[pid])

    def tree_protection(self, app, protected):
        from .local_llm import process_table

        table = process_table()
        if self.has_game_launcher(app.pid, table):
            return "game launcher or descendant"
        with closing(self.process_tree(app, table, self.process_children(table))) as processes:
            for pid, _, handle in processes:
                if matches(table[pid][1], protected) or matches(self.image_path(handle), protected):
                    return "protected executable" if pid == app.pid else "protected descendant"
        return None

    def io_snapshot(self, apps):
        from .local_llm import process_table

        table = process_table()
        children = self.process_children(table)
        result = {}
        for app in apps:
            counters = {}
            try:
                with closing(self.process_tree(app, table, children)) as processes:
                    for pid, created, handle in processes:
                        io = IoCounters()
                        if not self.io(handle, C.byref(io)):
                            raise OSError("Process I/O counters unavailable")
                        # A download writes what it receives, so count writes as well as reads.
                        counters[pid, created] = io.read_bytes + io.write_bytes
            except OSError:
                continue
            result[app.pid] = counters
        return result

    def read_at(self, handle, address, buffer):
        size = C.sizeof(buffer)
        if not address or not self.read_process(handle, address, C.byref(buffer), size, None):
            raise OSError("Process parameters unavailable")
        return buffer

    def cwd(self, handle):
        # Read CurrentDirectory from the native or WOW64 process parameters.
        if C.sizeof(C.c_void_p) != 8:
            raise OSError("A 64-bit runner is required to read process directories")
        wow = C.c_size_t()
        if self.process_info(handle, 26, C.byref(wow), C.sizeof(wow), None) != 0:
            raise OSError("Process architecture unavailable")
        if wow.value:
            pointer = C.c_uint32
            params = self.read_at(handle, wow.value + 0x10, pointer()).value
            if not params:
                raise OSError("Process parameters unavailable")
            descriptor = self.read_at(handle, params + 0x24, C.create_string_buffer(8)).raw
            address = int.from_bytes(descriptor[4:8], "little")
        else:
            basic = (C.c_void_p * 6)()
            if self.process_info(handle, 0, basic, C.sizeof(basic), None) != 0 or not basic[1]:
                raise OSError("Process environment unavailable")
            params = self.read_at(handle, basic[1] + 0x20, C.c_void_p()).value
            if not params:
                raise OSError("Process parameters unavailable")
            descriptor = self.read_at(handle, params + 0x38, C.create_string_buffer(16)).raw
            address = int.from_bytes(descriptor[8:16], "little")
        length = int.from_bytes(descriptor[:2], "little")
        return self.read_at(handle, address, C.create_string_buffer(length)).raw.decode("utf-16-le")

    def restart_info(self, app):
        with self.process(app.pid, self.INSPECT) as handle:
            if self.created(handle) != app.created or self.sid(handle) != self.owner:
                raise OSError("Process identity changed")
            cwd = self.cwd(handle)
            command = C.create_string_buffer(65536 + C.sizeof(UnicodeString))
            if self.process_info(handle, 60, command, C.sizeof(command), None) != 0:
                raise OSError("Process command line unavailable")
            line = UnicodeString.from_buffer(command)
            if (not line.length or not line.buffer or line.buffer < C.addressof(command)
                    or line.buffer + line.length > C.addressof(command) + C.sizeof(command)):
                raise OSError("Invalid process command line")
            count = C.c_int()
            argv = self.argv(C.wstring_at(line.buffer, line.length // 2), C.byref(count))
            if not argv:
                raise OSError("Cannot parse process arguments")
            try:
                args = argv[1:count.value]
            finally:
                self.local_free(argv)
            if any(SENSITIVE_ARG.match(arg) for arg in args):
                raise OSError("Process has credential arguments")
            record = Restart(app.pid, app.created, app.exe, args, cwd, self.owner)
            self.check_local(record)
            return record

    def check_local(self, record):
        if any(self.drive_type(PureWindowsPath(path).anchor) not in (2, 3, 5, 6)
               for path in (record.exe, record.cwd)):
            raise OSError("App cannot be restarted from local drives")

    def close(self, app, observe, *, timeout, confirm, before_post):
        with self.process(app.pid, self.QUERY | self.SYNCHRONIZE) as handle:
            if self.created(handle) != app.created or self.sid(handle) != self.owner:
                raise CloseNotSent("process identity changed")
            windows = self.windows().get(app.pid, [])
            if unsaved(title for _, title, _, _ in windows):
                raise CloseNotSent("unsaved window title")
            if any(main and self.fullscreen(hwnd) for hwnd, _, _, main in windows):
                raise CloseNotSent("fullscreen window")
            main_windows = tuple((hwnd, name) for hwnd, _, name, main in windows if main)
            if not main_windows or not confirm(main_windows):
                raise CloseNotSent("admission conditions changed")
            posted = False
            for hwnd, _ in main_windows:
                try:
                    approved = before_post()
                except CloseNotSent:
                    if not posted:
                        raise
                    break
                if not approved:
                    raise CloseInterrupted(posted)
                if self.wait(handle, 0) != 258:  # WAIT_TIMEOUT
                    break
                pid = W.DWORD()
                if self.window_pid(hwnd, C.byref(pid)) and pid.value == app.pid:
                    posted |= bool(self.post(hwnd, 0x0010, 0, 0))  # WM_CLOSE
            if not posted:
                raise CloseNotSent("no WM_CLOSE delivered")
            deadline = time.monotonic() + timeout
            while True:
                remaining = max(0, int((deadline - time.monotonic()) * 1000))
                result = self.wait(handle, min(remaining, 1000))
                if result == 0:
                    return True
                if result != 258:
                    raise OSError("Cannot verify app exit")
                if remaining <= 1000 or time.monotonic() >= deadline:
                    return False
                observe()

    def running(self, record):
        try:
            with self.process(record.pid, self.QUERY | self.SYNCHRONIZE) as handle:
                if self.created(handle) != record.created:
                    return False
                result = self.wait(handle, 0)
                if result not in (0, 258):
                    raise OSError("Cannot check original process")
                return result == 258
        except OSError as exc:
            if getattr(exc, "winerror", None) == 87:  # ERROR_INVALID_PARAMETER: PID absent
                return False
            raise

    def restore_hidden(self, record, mark_requested):
        with self.process(record.pid, self.QUERY | self.SYNCHRONIZE) as handle:
            if self.created(handle) != record.created or self.sid(handle) != self.owner:
                return False
            windows = self.windows(for_restore=True).get(record.pid, ())
            if any(main for _, _, _, main in windows):
                return record.show_requested and any(
                    main and (hwnd, name) in record.windows for hwnd, _, name, main in windows)
            hidden = [(hwnd, name) for hwnd, _, name, _ in windows
                      if (hwnd, name) in record.windows and not self.visible(hwnd)]
            if hidden and not record.show_requested:
                mark_requested()
            for hwnd, expected_class in hidden:
                pid = W.DWORD()
                name = C.create_unicode_buffer(256)
                if (self.wait(handle, 0) == 258 and self.window_pid(hwnd, C.byref(pid))
                        and pid.value == record.pid and self.window_class(hwnd, name, len(name))
                        and name.value == expected_class and not self.visible(hwnd)):
                    self.show(hwnd, 4)  # SW_SHOWNOACTIVATE
            return False

    def launch(self, record):
        self.check_local(record)
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 1  # SW_SHOWNORMAL
        process = subprocess.Popen([record.exe, *record.args], executable=record.exe, cwd=record.cwd,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   startupinfo=startup)
        # Popen retains the process handle even when a launcher has already exited.
        return process.pid, self.created(int(process._handle))

    def relaunch_visible(self, pid, created, descendants):
        from .local_llm import process_table

        # Custom startup dialogs may lack the standard dialog class and styles.
        visible = {owner for owner, windows in self.windows(for_restore=True).items()
                   if any(main and not name.casefold().endswith(("dialog", "error"))
                          for _, _, name, main in windows)}
        table = process_table()
        children = self.process_children(table)
        pending = [(child, stamp, None) for child, stamp in descendants.items()]
        pending.append((pid, created, None))
        seen = set()
        while pending:
            current, expected, parent_created = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in table:
                try:
                    with self.process(current) as handle:
                        stamp = self.created(handle)
                        if (expected is not None and stamp != expected
                                or parent_created is not None and stamp < parent_created):
                            continue
                        if current in visible and self.sid(handle) == self.owner:
                            return True
                        if current != pid:
                            descendants[current] = stamp
                except OSError:
                    continue
            elif expected is not None:
                # Toolhelp keeps the parent PID in a child after its parent exits.
                stamp = expected
            else:
                continue
            pending.extend((child, descendants.get(child), stamp) for child in children[current])
        return False
