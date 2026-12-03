"""Record PC activity without changing it. Run with pythonw in the owner's console session.

The Windows console display notification uses a message-only handle. Core Audio
reads the peak on each active render endpoint, including non-default outputs,
without opening an audio stream. A zero peak describes the sampled meter period;
software meters can miss exclusive-mode audio. GPU counters use the same NVML
backend as nvidia-smi, in process. Fan speeds are omitted.

The input timer advances between samples, so only a changed last-input tick (or
availability) counts as an input state change. An idle record's end is the last
sample that still saw the old tick. The next input time is an upper bound on the
end because several inputs can happen between polls. Durations and buckets use
the confirmed span. Only signals sampled during that span are included.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import ctypes as C
from ctypes import wintypes as W
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import UUID

if __package__:
    from . import pc_state
else:
    import pc_state


UNKNOWN = "UNKNOWN"
DEFAULT_INTERVAL = 15
UNAVAILABLE = (OSError, AttributeError, ValueError)
STATE_SIGNALS = ("display_off", "audio_playing", "bluetooth_default_output")
GPU_FIELDS = ("utilization_percent", "memory_used_mib", "memory_total_mib")
BUCKETS = ((15, "0-<15s"), (60, "15-<60s"), (300, "1-<5m"), (900, "5-<15m"),
           (3600, "15-<60m"), (math.inf, "60m+"))
Signal = bool | str
GpuReading = list[dict[str, int | str]] | str


def available(read, *args):
    try:
        return read(*args)
    except UNAVAILABLE:
        return UNKNOWN


def api(dll, name, result, *arguments):
    function = getattr(dll, name)
    function.restype, function.argtypes = result, arguments
    return function


@dataclass(frozen=True)
class InputReading:
    tick: int
    seconds: float


class LastInputInfo(C.Structure):
    _fields_ = [("size", W.UINT), ("tick", W.DWORD)]


def last_input(user32, kernel32):
    info = LastInputInfo(C.sizeof(LastInputInfo))
    if not user32.GetLastInputInfo(C.byref(info)):
        raise OSError("GetLastInputInfo failed")
    now = kernel32.GetTickCount64()
    elapsed = (now - info.tick) & 0xFFFFFFFF
    if elapsed > now:
        raise OSError("Last input predates system startup")
    return InputReading(now - elapsed, elapsed / 1000)


class Guid(C.Structure):
    _fields_ = [("data1", C.c_uint32), ("data2", C.c_uint16),
                ("data3", C.c_uint16), ("data4", C.c_ubyte * 8)]


def guid(value):
    return Guid.from_buffer_copy(UUID(value).bytes_le)


CONSOLE_DISPLAY = guid("6fe69556-704a-47a0-8f24-c28d936fda47")


class PowerSetting(C.Structure):
    _fields_ = [("setting", Guid), ("length", W.DWORD), ("value", W.DWORD)]


class ConsoleDisplay:
    """Receive the initial display state and subsequent changes.

    An end-session callback receives None for the query, True for confirmation
    and False for cancellation.
    """

    MESSAGE = 0x0218  # WM_POWERBROADCAST
    SETTING_CHANGE = 0x8013  # PBT_POWERSETTINGCHANGE

    def __init__(self, resources, user32, kernel32, on_end_session=None):
        self.state = UNKNOWN
        self.initial = True
        self.message = W.MSG()
        self.peek = api(user32, "PeekMessageW", W.BOOL, C.POINTER(W.MSG), W.HWND,
                        W.UINT, W.UINT, W.UINT)
        self.dispatch = api(user32, "DispatchMessageW", C.c_ssize_t, C.POINTER(W.MSG))
        self.wait = api(user32, "MsgWaitForMultipleObjectsEx", W.DWORD, W.DWORD,
                        C.c_void_p, W.DWORD, W.DWORD, W.DWORD)
        default = api(user32, "DefWindowProcW", C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        procedure = C.WINFUNCTYPE(C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)

        @procedure
        def receive(hwnd, message, wparam, lparam):
            if on_end_session:
                if message == 0x0011:  # WM_QUERYENDSESSION
                    on_end_session(None)
                    return 1
                if message == 0x0016:  # WM_ENDSESSION confirms or cancels the query.
                    on_end_session(bool(wparam))
                    return 0
            if message == self.MESSAGE and wparam == self.SETTING_CHANGE and lparam:
                notification = C.cast(lparam, C.POINTER(PowerSetting)).contents
                if bytes(notification.setting) == bytes(CONSOLE_DISPLAY) and notification.length == 4:
                    self.state = {0: True, 1: False, 2: False}.get(notification.value, UNKNOWN)
                    return 1
            return default(hwnd, message, wparam, lparam)

        class WindowClass(C.Structure):
            _fields_ = [("style", W.UINT), ("procedure", procedure), ("class_extra", C.c_int),
                        ("window_extra", C.c_int), ("instance", W.HINSTANCE), ("icon", W.HANDLE),
                        ("cursor", W.HANDLE), ("background", W.HANDLE), ("menu", W.LPCWSTR),
                        ("name", W.LPCWSTR)]

        self.receive = receive  # Keep the callback alive through DestroyWindow.
        instance = api(kernel32, "GetModuleHandleW", W.HMODULE, W.LPCWSTR)(None)
        name = "QuietSleepNotification" if on_end_session else "AwayRecorderDisplayNotification"
        register = api(user32, "RegisterClassW", W.ATOM, C.POINTER(WindowClass))
        unregister = api(user32, "UnregisterClassW", W.BOOL, W.LPCWSTR, W.HINSTANCE)
        if not register(C.byref(WindowClass(procedure=receive, instance=instance, name=name))):
            raise OSError("RegisterClassW failed")
        resources.callback(unregister, name, instance)
        create = api(user32, "CreateWindowExW", W.HWND, W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD,
                     C.c_int, C.c_int, C.c_int, C.c_int, W.HWND, W.HMENU, W.HINSTANCE, C.c_void_p)
        destroy = api(user32, "DestroyWindow", W.BOOL, W.HWND)
        # Only a top-level window receives end-session broadcasts. It stays hidden.
        parent = None if on_end_session else W.HWND(-3)
        self.hwnd = create(0, name, None, 0, 0, 0, 0, 0, parent, None, instance, None)
        if not self.hwnd:
            raise OSError("CreateWindowExW failed")
        resources.callback(destroy, self.hwnd)
        register_power = api(user32, "RegisterPowerSettingNotification", W.HANDLE,
                             W.HANDLE, C.POINTER(Guid), W.DWORD)
        unregister_power = api(user32, "UnregisterPowerSettingNotification", W.BOOL, W.HANDLE)
        notify = register_power(self.hwnd, C.byref(CONSOLE_DISPLAY), 0)
        if notify:
            resources.callback(unregister_power, notify)
        elif not on_end_session:
            raise OSError("RegisterPowerSettingNotification failed")
        else:
            self.initial = False

    def pump(self):
        while self.peek(C.byref(self.message), self.hwnd, 0, 0, 1):  # PM_REMOVE
            self.dispatch(C.byref(self.message))

    def read(self):
        self.pump()
        if self.initial and self.state == UNKNOWN:
            self.wait(0, None, 500, 0x04FF, 4)  # QS_ALLINPUT, MWMO_INPUTAVAILABLE
            self.pump()
        self.initial = False
        return self.state


def com_call(interface, slot, result, arguments, *values):
    if not interface.value:
        raise OSError("Missing Core Audio interface")
    table = C.cast(interface, C.POINTER(C.POINTER(C.c_void_p))).contents
    method = C.WINFUNCTYPE(result, C.c_void_p, *arguments)(table[slot])
    return method(interface, *values)


def check_hresult(result):
    if result < 0:
        raise OSError("Core Audio call failed")


def com_method(interface, slot, arguments, *values):
    check_hresult(com_call(interface, slot, C.c_long, arguments, *values))


def release(interface):
    if interface.value:
        com_call(interface, 2, W.ULONG, ())  # IUnknown::Release


@contextmanager
def com_out(interface, slot, arguments, *values):
    pointer = C.c_void_p()
    try:
        com_method(interface, slot, (*arguments, C.POINTER(C.c_void_p)), *values, C.byref(pointer))
        yield pointer
    finally:
        release(pointer)


class PropertyKey(C.Structure):
    _fields_ = [("format_id", Guid), ("property_id", W.DWORD)]


class PropVariant(C.Structure):
    _fields_ = [("type", W.WORD), ("reserved", W.WORD * 3), ("value", C.c_void_p * 2)]


DEVICE_ENUMERATOR_NAME = PropertyKey(guid("a45c254e-df1c-4efd-8020-67d146a850e0"), 24)
MMDEVICE_ENUMERATOR = guid("bcde0395-e52f-467c-8e3d-c4579291692e")
IID_ENUMERATOR = guid("a95664d2-9614-4f35-a746-de8db63617e6")
IID_METER = guid("c02216f6-8c67-4b5b-9d00-d008e73e0064")


class CoreAudio:
    """Read endpoint meters and the PnP enumerator of the default multimedia output."""

    def __init__(self, resources):
        ole32 = C.WinDLL("ole32")
        initialize = api(ole32, "CoInitializeEx", C.c_long, C.c_void_p, W.DWORD)
        uninitialize = api(ole32, "CoUninitialize", None)
        check_hresult(initialize(None, 2))  # COINIT_APARTMENTTHREADED
        resources.callback(uninitialize)
        self.clear = api(ole32, "PropVariantClear", C.c_long, C.POINTER(PropVariant))
        create = api(ole32, "CoCreateInstance", C.c_long, C.POINTER(Guid), C.c_void_p, W.DWORD,
                     C.POINTER(Guid), C.POINTER(C.c_void_p))
        self.enumerator = C.c_void_p()
        check_hresult(create(C.byref(MMDEVICE_ENUMERATOR), None, 1, C.byref(IID_ENUMERATOR),
                             C.byref(self.enumerator)))
        resources.callback(release, self.enumerator)

    @staticmethod
    def peak(collection, index):
        with com_out(collection, 4, (W.UINT,), index) as device:  # IMMDeviceCollection::Item
            with com_out(device, 3, (C.POINTER(Guid), W.DWORD, C.c_void_p),
                         C.byref(IID_METER), 23, None) as meter:  # IMMDevice::Activate
                result = C.c_float()
                com_method(meter, 3, (C.POINTER(C.c_float),), C.byref(result))  # GetPeakValue
                if not 0 <= result.value <= 1:
                    raise ValueError("Invalid audio peak")
                return result.value > 0

    def playing(self):
        # EDataFlow eRender, DEVICE_STATE_ACTIVE
        with com_out(self.enumerator, 3, (C.c_int, W.DWORD), 0, 1) as collection:
            count = W.UINT()
            com_method(collection, 3, (C.POINTER(W.UINT),), C.byref(count))
            incomplete = False
            for index in range(count.value):
                peak = available(self.peak, collection, index)
                if peak is True:
                    return True
                incomplete |= peak == UNKNOWN
            return UNKNOWN if incomplete else False

    def default_bluetooth(self):
        # EDataFlow eRender, ERole eMultimedia, STGM_READ
        with com_out(self.enumerator, 4, (C.c_int, C.c_int), 0, 1) as device:
            with com_out(device, 4, (W.DWORD,), 0) as store:  # IMMDevice::OpenPropertyStore
                value = PropVariant()
                try:
                    com_method(store, 5, (C.POINTER(PropertyKey), C.POINTER(PropVariant)),
                               C.byref(DEVICE_ENUMERATOR_NAME), C.byref(value))
                    if value.type != 31 or not value.value[0]:  # VT_LPWSTR
                        return UNKNOWN
                    return bluetooth_transport(C.wstring_at(value.value[0]))
                finally:
                    self.clear(C.byref(value))


def bluetooth_transport(enumerator):
    enumerator = enumerator.upper()
    if enumerator in {"BTH", "BTHENUM", "BTHHFENUM", "BTHLEDEVICE", "BTHLE", "BTHA2DP"}:
        return True
    if enumerator in {"HDAUDIO", "INTELAUDIO", "USB", "PCI"}:
        return False
    return UNKNOWN


class NvmlUtilization(C.Structure):
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


class NvmlMemory(C.Structure):
    _fields_ = [("total", C.c_uint64), ("free", C.c_uint64), ("used", C.c_uint64)]


class NvidiaGpu:
    def __init__(self, resources, smi):
        try:
            dll = C.CDLL("nvml.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        except OSError:
            dll = C.CDLL(str(Path(smi).resolve().with_name("nvml.dll")))
        self.count = api(dll, "nvmlDeviceGetCount_v2", C.c_int, C.POINTER(C.c_uint))
        self.device = api(dll, "nvmlDeviceGetHandleByIndex_v2", C.c_int, C.c_uint,
                          C.POINTER(C.c_void_p))
        self.utilization = api(dll, "nvmlDeviceGetUtilizationRates", C.c_int, C.c_void_p,
                               C.POINTER(NvmlUtilization))
        self.memory = api(dll, "nvmlDeviceGetMemoryInfo", C.c_int, C.c_void_p, C.POINTER(NvmlMemory))
        shutdown = api(dll, "nvmlShutdown", C.c_int)
        if api(dll, "nvmlInit_v2", C.c_int)():
            raise OSError("NVML initialization failed")
        resources.callback(shutdown)

    def read(self):
        count = C.c_uint()
        if self.count(C.byref(count)) or not count.value:
            return UNKNOWN
        readings = []
        for index in range(count.value):
            reading = dict.fromkeys(GPU_FIELDS, UNKNOWN)
            handle = C.c_void_p()
            if not self.device(index, C.byref(handle)):
                utilization = NvmlUtilization()
                if not self.utilization(handle, C.byref(utilization)) and utilization.gpu <= 100:
                    reading["utilization_percent"] = utilization.gpu
                memory = NvmlMemory()
                if not self.memory(handle, C.byref(memory)):
                    for name in ("used", "total"):
                        value = getattr(memory, name)
                        if value != 0xFFFFFFFFFFFFFFFF:  # NVML_VALUE_NOT_AVAILABLE
                            reading[f"memory_{name}_mib"] = value // (1024 ** 2)
            readings.append({"index": index, **reading})
        return readings


class WindowsSignals:
    def __init__(self, resources, *, on_end_session=None, gpu=True):
        self.session_resources = resources.enter_context(ExitStack())
        # Session notifications can arrive while this session is off the console.
        self.display_resources = resources if on_end_session else self.session_resources
        self.on_end_session = on_end_session
        self.display = self.audio = self.gpu = UNKNOWN
        self.session = self.input = self.console_session = UNKNOWN
        self.interactive = False
        if os.name != "nt":
            return
        smi = shutil.which("nvidia-smi") if gpu else None
        if smi:
            self.gpu = self.open(NvidiaGpu, resources, smi)
        available(self.bind_session)

    @staticmethod
    def open(factory, resources, *args):
        with ExitStack() as opening:
            result = available(factory, opening, *args)
            if result != UNKNOWN:
                resources.enter_context(opening.pop_all())
            return result

    def bind_session(self):
        self.kernel = C.WinDLL("kernel32")
        self.user = C.WinDLL("user32")
        pid = api(self.kernel, "GetCurrentProcessId", W.DWORD)()
        session = W.DWORD()
        identify = api(self.kernel, "ProcessIdToSessionId", W.BOOL, W.DWORD, C.POINTER(W.DWORD))
        if not identify(pid, C.byref(session)):
            return
        self.session = session.value
        self.console_session = api(self.kernel, "WTSGetActiveConsoleSessionId", W.DWORD)
        api(self.user, "GetLastInputInfo", W.BOOL, C.POINTER(LastInputInfo))
        api(self.kernel, "GetTickCount64", C.c_uint64)
        self.input = lambda: last_input(self.user, self.kernel)

    def check_session(self):
        active = (self.console_session != UNKNOWN
                  and available(self.console_session) == self.session
                  and self.session not in (0, UNKNOWN))
        if self.interactive and not active:
            self.session_resources.close()
            self.audio = UNKNOWN
            if not self.on_end_session:
                self.display = UNKNOWN
        if self.display == UNKNOWN and (active or (self.on_end_session and self.session not in (0, UNKNOWN))):
            self.display = self.open(ConsoleDisplay, self.display_resources, self.user, self.kernel,
                                     self.on_end_session)
            if self.on_end_session and self.display == UNKNOWN:
                raise OSError("Cannot receive Windows session-end notifications")
        if active and self.audio == UNKNOWN:
            self.audio = self.open(CoreAudio, self.session_resources)
        self.interactive = active

    def sample(self):
        self.check_session()
        display_off = UNKNOWN
        if self.display != UNKNOWN:
            if self.interactive:
                display_off = available(self.display.read)
            else:
                available(self.display.pump)
        reading = available(self.input) if self.interactive and self.input != UNKNOWN else UNKNOWN
        at = datetime.now(timezone.utc)
        return Sample(at, reading, display_off,
                      available(self.audio.playing) if self.audio != UNKNOWN else UNKNOWN,
                      available(self.audio.default_bluetooth) if self.audio != UNKNOWN else UNKNOWN,
                      available(self.gpu.read) if self.gpu != UNKNOWN else UNKNOWN)


@dataclass(frozen=True)
class Sample:
    at: datetime
    input: InputReading | str
    display_off: Signal = UNKNOWN
    audio_playing: Signal = UNKNOWN
    bluetooth_default_output: Signal = UNKNOWN
    gpu: GpuReading = UNKNOWN

    @property
    def tick(self):
        return self.input.tick if isinstance(self.input, InputReading) else UNKNOWN

    def values(self):
        age = self.input.seconds if isinstance(self.input, InputReading) else UNKNOWN
        return {"idle_seconds": age, **{name: getattr(self, name) for name in STATE_SIGNALS},
                "gpu": self.gpu}

    def state(self):
        return (self.tick, *(getattr(self, name) for name in STATE_SIGNALS), self.gpu)


def gpu_activity(gpu):
    if gpu == UNKNOWN:
        return UNKNOWN
    loads = [row["utilization_percent"] for row in gpu]
    if any(isinstance(load, int) and load > 0 for load in loads):
        return True
    return UNKNOWN if not loads or UNKNOWN in loads else False


@dataclass
class IdlePeriod:
    last: Sample
    signals: dict = field(default_factory=dict)
    gpu_ranges: dict = field(default_factory=dict)

    def __post_init__(self):
        self.observe(self.last)

    def observe(self, sample):
        self.last = sample
        observations = {name: getattr(sample, name) for name in STATE_SIGNALS}
        observations["gpu_activity"] = gpu_activity(sample.gpu)
        for name, value in observations.items():
            self.signals.setdefault(name, set()).add(value)
        for gpu in sample.gpu if sample.gpu != UNKNOWN else ():
            ranges = self.gpu_ranges.setdefault(gpu["index"], {})
            for name in GPU_FIELDS:
                if gpu[name] != UNKNOWN:
                    low, high = ranges.get(name, (gpu[name], gpu[name]))
                    ranges[name] = min(low, gpu[name]), max(high, gpu[name])

    def close(self, following):
        duration = self.last.input.seconds
        # Base wall-clock bounds on the same sample so a clock change cannot skew the duration.
        return {"type": "idle_period", "start": (self.last.at - timedelta(seconds=duration)).isoformat(),
                "end": self.last.at.isoformat(), "duration_seconds": duration,
                "next_input_at": (following.at - timedelta(seconds=following.input.seconds)).isoformat(),
                "signals": {name: [v for v in (False, True, UNKNOWN) if v in values]
                            for name, values in self.signals.items()},
                "gpu_ranges": [{"index": index, **{name: ranges.get(name, UNKNOWN) for name in GPU_FIELDS}}
                               for index, ranges in sorted(self.gpu_ranges.items())]}


class Recorder:
    def __init__(self, directory):
        self.directory = directory
        self.previous = None
        self.idle = None

    def record(self, sample):
        # GetLastInputInfo can report an out-of-order tick (for example with SendInput).
        if self.idle and isinstance(sample.input, InputReading) and sample.tick < self.idle.last.tick:
            sample = replace(sample, input=UNKNOWN)
        rows = []
        if sample.state() != self.previous:
            rows.append({"type": "state_change", "at": sample.at.isoformat(), **sample.values()})
        if isinstance(sample.input, InputReading):
            if self.idle and sample.tick == self.idle.last.tick:
                self.idle.observe(sample)
            else:
                if self.idle and self.idle.last.input.seconds > 0:
                    rows.append(self.idle.close(sample))
                self.idle = IdlePeriod(sample)
        if rows:
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / f"away-{sample.at:%Y-%m}.jsonl").open("a", encoding="utf-8") as output:
                for row in rows:
                    output.write(json.dumps(row) + "\n")
        self.previous = sample.state()


def summarize(directory, days, now):
    cutoff = None
    if days is not None:
        first_day = datetime.min.replace(tzinfo=timezone.utc)
        cutoff = now - timedelta(days=min(days, (now - first_day).days))
    by_length = Counter({name: 0 for _, name in BUCKETS})
    by_signal = {name: {} for name in (*STATE_SIGNALS, "gpu_activity")}
    earliest_month = f"away-{cutoff:%Y-%m}.jsonl" if cutoff else ""
    for path in sorted(directory.glob("away-????-??.jsonl")):
        if path.name < earliest_month:
            continue
        with path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # The recorder may still be appending its last line.
                if row.get("type") != "idle_period":
                    continue
                end = datetime.fromisoformat(row["end"])
                if end > now or (cutoff and end < cutoff):
                    continue
                bucket = next(name for limit, name in BUCKETS if row["duration_seconds"] < limit)
                by_length[bucket] += 1
                for name, values in row["signals"].items():
                    for value in values:
                        label = value if value == UNKNOWN else str(value).lower()
                        by_signal[name].setdefault(label, Counter())[bucket] += 1
    return {"idle_periods": sum(by_length.values()), "by_length": by_length, "by_signal": by_signal}


def print_json(value):
    if sys.stdout is not None:  # pythonw has no standard stream unless one was supplied.
        print(json.dumps(value))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="print one sample and exit")
    mode.add_argument("--summary", action="store_true",
                      help="count completed idle periods by confirmed length and observed signals")
    parser.add_argument("--days", type=int, help="include idle periods ending in the last N days")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL, metavar="SECONDS",
                        help="sampling interval (default: %(default)s seconds)")
    args = parser.parse_args(argv)
    if args.days is not None and (not args.summary or args.days < 1):
        parser.error("--days requires --summary and a positive number of days")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive and finite")
    if args.summary:
        print_json(summarize(pc_state.state_directory(), args.days, datetime.now(timezone.utc)))
        return 0
    with ExitStack() as resources:
        signals = WindowsSignals(resources)
        if args.once:
            print_json(signals.sample().values())
            return 0
        recorder = Recorder(pc_state.state_directory())
        try:
            while True:
                started = time.monotonic()
                recorder.record(signals.sample())
                remaining = args.interval - (time.monotonic() - started)
                time.sleep(remaining if remaining > 0 else args.interval)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
