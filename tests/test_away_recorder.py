from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from scripts import away_recorder as away


ORIGIN = datetime(2026, 1, 31, 23, 59, tzinfo=timezone.utc)


def sample(second, idle, **signals):
    reading = away.UNKNOWN if idle == away.UNKNOWN else away.InputReading((second - idle) * 1000, idle)
    return away.Sample(ORIGIN + timedelta(seconds=second), reading, **signals)


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def unavailable(*_):
    raise OSError("fake probe failure")


def test_input_tick_wraps_and_failure_remains_unknown():
    def last_input(info):
        assert info._obj.size == away.C.sizeof(away.LastInputInfo)
        info._obj.tick = 0xFFFFFFFF - 999
        return True

    user = SimpleNamespace(GetLastInputInfo=last_input)
    kernel = SimpleNamespace(GetTickCount64=lambda: 2**32 + 500)
    assert away.last_input(user, kernel) == away.InputReading(2**32 - 1000, 1.5)
    user.GetLastInputInfo = lambda _: False
    assert away.available(away.last_input, user, kernel) == away.UNKNOWN


@pytest.mark.parametrize(("session_end", "power_notification"), [(False, True), (True, True), (True, False)])
def test_display_uses_initial_notification_and_hidden_handle(monkeypatch, session_end, power_notification):
    if not hasattr(away.C, "WINFUNCTYPE"):
        monkeypatch.setattr(away.C, "WINFUNCTYPE", away.C.CFUNCTYPE, raising=False)
    notifications = []
    calls = []
    session_ended = []

    def register(window_class):
        calls.append(window_class._obj.procedure)
        return 1

    def create(*args):
        if session_end:
            assert args[8] is None
        else:
            assert args[8].value == away.W.HWND(-3).value
        assert args[3] == 0
        return 2

    def register_power(hwnd, setting, flags):
        assert hwnd == 2 and bytes(setting._obj) == bytes(away.CONSOLE_DISPLAY) and flags == 0
        return 3 if power_notification else 0

    def peek(*_):
        for value in notifications:
            notification = away.PowerSetting(away.CONSOLE_DISPLAY, 4, value)
            calls[0](2, 0x0218, 0x8013, away.C.addressof(notification))
        notifications.clear()
        return False

    def wait(*_):
        notifications.append(0)

    functions = {
        "RegisterClassW": register, "CreateWindowExW": create, "RegisterPowerSettingNotification": register_power,
        "PeekMessageW": peek, "MsgWaitForMultipleObjectsEx": wait, "GetModuleHandleW": lambda _: 1,
        "UnregisterPowerSettingNotification": lambda _: calls.append("unregister"),
        "DestroyWindow": lambda _: calls.append("destroy"),
        "UnregisterClassW": lambda *_: calls.append("unregister_class"),
        "DispatchMessageW": lambda _: None, "DefWindowProcW": lambda *_: 0,
    }
    monkeypatch.setattr(away, "api", lambda _dll, name, *_: functions[name])
    with ExitStack() as stack:
        callback = session_ended.append if session_end else None
        display = away.ConsoleDisplay(stack, None, None, callback)
        assert display.state == away.UNKNOWN
        if power_notification:
            assert display.read() is True
            notifications.append(2)
            assert display.read() is False
            notifications.append(3)
            assert display.read() == away.UNKNOWN
        else:
            assert display.read() == away.UNKNOWN
        if session_end:
            assert calls[0](1, 0x0011, 0, 0) == 1
            calls[0](1, 0x0016, 0, 0)
            assert session_ended == [None, False]
            calls[0](1, 0x0016, 1, 0)
            assert session_ended == [None, False, True]
    assert calls[1:] == (["unregister"] if power_notification else []) + ["destroy", "unregister_class"]


@pytest.mark.parametrize("notify_end_session", [False, True])
def test_session_switch_preserves_window_only_for_end_session_callback(monkeypatch, notify_end_session):
    active_session = 1
    windows, closed, received, audio_closed = [], [], [], []

    def bind_session(source):
        source.session = 1
        source.console_session = lambda: active_session
        source.user = source.kernel = None
        source.input = lambda: away.InputReading(1, 20)

    class Display:
        def __init__(self, resources, user, kernel, on_end_session):
            self.on_end_session = on_end_session
            windows.append(self)
            resources.callback(closed.append, self)

        def read(self):
            return False

        def pump(self):
            self.on_end_session(True)

    def audio(resources):
        resources.callback(audio_closed.append, True)
        return SimpleNamespace(playing=lambda: True, default_bluetooth=lambda: False)

    monkeypatch.setattr(away, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(away.WindowsSignals, "bind_session", bind_session)
    monkeypatch.setattr(away, "ConsoleDisplay", Display)
    monkeypatch.setattr(away, "CoreAudio", audio)
    with ExitStack() as resources:
        callback = received.append if notify_end_session else None
        source = away.WindowsSignals(resources, on_end_session=callback, gpu=False)
        assert source.sample().audio_playing is True
        first_window, = windows

        active_session = 2
        inactive = source.sample()
        assert inactive.input == inactive.display_off == inactive.audio_playing == away.UNKNOWN
        assert audio_closed == [True]
        assert (source.display is first_window) == notify_end_session
        assert closed == ([] if notify_end_session else [first_window])
        assert received == ([True] if notify_end_session else [])

        active_session = 1
        assert source.sample().audio_playing is True
        assert len(windows) == (1 if notify_end_session else 2)
    assert closed == windows
    assert audio_closed == [True, True]


def test_failed_windows_probes_are_independent(monkeypatch, capsys):
    source = away.WindowsSignals.__new__(away.WindowsSignals)
    source.interactive = True
    source.check_session = lambda: None
    source.input = unavailable
    source.display = SimpleNamespace(read=unavailable)
    source.audio = SimpleNamespace(playing=lambda: False, default_bluetooth=unavailable)
    source.gpu = SimpleNamespace(read=unavailable)
    monkeypatch.setattr(away, "WindowsSignals", lambda _: source)
    monkeypatch.setattr(away.pc_state, "state_directory", unavailable)

    assert away.main(["--once"]) == 0
    actual = json.loads(capsys.readouterr().out)
    assert actual == {"idle_seconds": away.UNKNOWN, "display_off": away.UNKNOWN,
                      "audio_playing": False, "bluetooth_default_output": away.UNKNOWN, "gpu": away.UNKNOWN}


@pytest.mark.parametrize(("enumerator", "expected"), [
    ("USB", False), ("BTHENUM", True), ("SWD", away.UNKNOWN), (None, away.UNKNOWN),
])
def test_bluetooth_uses_the_default_render_endpoint_property(monkeypatch, enumerator, expected):
    @contextmanager
    def com_out(interface, slot, types, *values):
        assert slot == 4
        assert values == ((0, 1) if interface == "enumerator" else (0,))
        yield "device" if interface == "enumerator" else "store"

    text = away.C.create_unicode_buffer(enumerator or "")

    def get_property(store, slot, types, key, value):
        assert store == "store" and slot == 5
        assert bytes(key._obj) == bytes(away.DEVICE_ENUMERATOR_NAME)
        if enumerator is not None:
            value._obj.type = 31
            value._obj.value[0] = away.C.addressof(text)

    monkeypatch.setattr(away, "com_out", com_out)
    monkeypatch.setattr(away, "com_method", get_property)
    audio = away.CoreAudio.__new__(away.CoreAudio)
    audio.enumerator = "enumerator"
    released = []
    audio.clear = lambda value: released.append(value._obj.type)
    assert audio.default_bluetooth() == expected
    assert released == [31 if enumerator is not None else 0]


def test_state_changes_and_completed_idle_period(tmp_path):
    recorder = away.Recorder(tmp_path)
    gpu = [{"index": 0, "utilization_percent": 8, "memory_used_mib": 512, "memory_total_mib": 4096}]
    recorder.record(sample(10, 5, display_off=False))
    recorder.record(sample(20, 15, display_off=False))  # The input age alone is not a change.
    recorder.record(sample(30, 25, display_off=True, audio_playing=True, gpu=gpu))
    recorder.record(sample(40, 0, display_off=False, audio_playing=False, gpu=gpu))

    records = rows(tmp_path / "away-2026-01.jsonl")
    assert [row["type"] for row in records] == ["state_change"] * 3 + ["idle_period"]
    assert [row["idle_seconds"] for row in records[:3]] == [5, 25, 0]
    assert records[-1] == {
        "type": "idle_period",
        "start": sample(5, 0).at.isoformat(),
        "end": sample(30, 0).at.isoformat(),
        "duration_seconds": 25,
        "next_input_at": sample(40, 0).at.isoformat(),
        "signals": {"display_off": [False, True], "audio_playing": [True, away.UNKNOWN],
                    "bluetooth_default_output": [away.UNKNOWN], "gpu_activity": [True, away.UNKNOWN]},
        "gpu_ranges": [{"index": 0, "utilization_percent": [8, 8], "memory_used_mib": [512, 512],
                        "memory_total_mib": [4096, 4096]}],
    }


def test_unknown_input_does_not_close_an_idle_period(tmp_path):
    recorder = away.Recorder(tmp_path)
    recorder.record(sample(10, 10))
    recorder.record(sample(20, away.UNKNOWN))
    recorder.record(sample(30, 30))
    recorder.record(sample(40, 0))
    records = rows(tmp_path / "away-2026-01.jsonl")
    assert [row["idle_seconds"] for row in records[:-1]] == [10, away.UNKNOWN, 30, 0]
    assert records[-1]["duration_seconds"] == 30


def test_rotation_keeps_a_period_that_crosses_midnight(tmp_path):
    recorder = away.Recorder(tmp_path)
    recorder.record(sample(55, 15))
    recorder.record(sample(65, 25, display_off=True))
    recorder.record(sample(80, 1, display_off=False))
    january = rows(tmp_path / "away-2026-01.jsonl")
    february = rows(tmp_path / "away-2026-02.jsonl")
    assert len(january) == 1
    assert [row["type"] for row in february] == ["state_change", "state_change", "idle_period"]
    assert february[-1]["start"].startswith("2026-01")
    assert february[-1]["end"].startswith("2026-02")
    assert february[-1]["duration_seconds"] == 25


@pytest.mark.parametrize(("duration", "bucket"), [
    (14, "0-<15s"), (15, "15-<60s"), (60, "1-<5m"), (300, "5-<15m"),
    (900, "15-<60m"), (3600, "60m+"),
])
def test_summary_buckets_and_signal_counts(tmp_path, duration, bucket):
    recorder = away.Recorder(tmp_path)
    recorder.record(sample(0, 0, display_off=False))
    recorder.record(sample(duration, duration, display_off=True, audio_playing=True))
    recorder.record(sample(duration + 1, 0))
    summary = away.summarize(tmp_path, None, ORIGIN + timedelta(days=1))
    assert summary["idle_periods"] == summary["by_length"][bucket] == 1
    assert summary["by_signal"]["display_off"] == {"false": {bucket: 1}, "true": {bucket: 1}}
    assert summary["by_signal"]["audio_playing"] == {"true": {bucket: 1}, away.UNKNOWN: {bucket: 1}}


def test_summary_days_and_state_location(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(away.pc_state, "state_directory", lambda: tmp_path)
    recorder = away.Recorder(away.pc_state.state_directory())
    recorder.record(sample(0, 1))
    recorder.record(sample(10, 0))
    now = ORIGIN + timedelta(days=2)
    assert away.summarize(tmp_path, 1, now)["idle_periods"] == 0
    assert away.summarize(tmp_path, 2, now)["idle_periods"] == 1
    assert away.main(["--summary"]) == 0
    assert json.loads(capsys.readouterr().out)["idle_periods"] == 1
