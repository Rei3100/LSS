from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from scripts import quiet_sleep as quiet
from scripts.away_recorder import InputReading, Sample, UNKNOWN


QUERY = ("nvidia-smi", "--query-gpu=index,power.min_limit,power.default_limit",
         "--format=csv,noheader,nounits")
MINIMUM = ("nvidia-smi", "-i", "0", "-pl", "82.50")
DEFAULT = ("nvidia-smi", "-i", "0", "-pl", "173.25")
RESET = ("nvidia-smi", "-i", "0", "-rgc")
LOCK = ("nvidia-smi", "-i", "0", "-lgc", "250,850")


def sample(age, *, tick=1, audio=False, display_off=True):
    reading = UNKNOWN if tick is None else InputReading(tick, age)
    return Sample(datetime(2026, 12, 3, tzinfo=timezone.utc), reading, display_off, audio)


@pytest.fixture
def setup(tmp_path):
    def build(*, elevated=True, fail=None, clocks=(250, 850), ignored=None):
        exe = tmp_path / "FanControl.exe"
        policy = quiet.Policy(exe, "quietSleep.json", "userConfig.json",
                              graphics_clocks_mhz=clocks, idle_seconds=3, confirm_seconds=0)
        state = tmp_path / "Configurations" / "CACHE"
        state.parent.mkdir(exist_ok=True)
        calls, events = [], []
        fan_quiet = (str(exe), "-c", policy.quiet_config)
        fan_normal = (str(exe), "-c", policy.normal_config)

        def command(args, *, cwd=None):
            assert cwd == (exe.parent if args[0] == str(exe) else None)
            calls.append(args)
            if args == fail:
                raise OSError("command failed")
            if args[0] == str(exe) and args != ignored:
                state.write_text(json.dumps({"CurrentConfigFileName": args[2]}), encoding="utf-8")
            return "0, 82.50, 173.25\n" if args == QUERY else ""

        def log(event, **fields):
            events.append((event, fields))

        controller = quiet.QuietSleep(policy, elevated=elevated, command=command, log=log)
        return SimpleNamespace(controller=controller, calls=calls, events=events,
                               fan_quiet=fan_quiet, fan_normal=fan_normal)

    return build


def test_enters_only_after_observed_silence_and_input_restores_immediately(setup):
    run = setup()
    controller = run.controller
    assert controller.restore("startup", discover=True)
    assert run.calls == [run.fan_normal, QUERY, DEFAULT, RESET]

    # Input has already been idle on startup. Display state does not affect entry.
    for second in range(3):
        controller.observe(sample(40 + second, display_off=False), second)
        assert not controller.quiet
    controller.observe(sample(43, display_off=False), 3)
    assert controller.quiet
    assert run.calls[-3:] == [run.fan_quiet, MINIMUM, LOCK]
    controller.observe(sample(44), 4)
    assert run.calls.count(MINIMUM) == 1

    # A new tick still exits if input arrived between polls and its age looks idle.
    controller.observe(sample(3, tick=2), 5)
    assert not controller.quiet
    assert run.calls[-3:] == [run.fan_normal, DEFAULT, RESET]
    assert [(event, details["reason"]) for event, details in run.events] == [
        ("restore", "startup"), ("enter", "silent_idle"), ("exit", "input"),
    ]


@pytest.mark.parametrize(("audio", "expected_reason"), [(True, "audio"), (UNKNOWN, "signal_unavailable")])
def test_audio_or_unknown_restarts_silent_span_even_with_display_off(setup, audio, expected_reason):
    run = setup(clocks=None)
    controller = run.controller
    assert controller.restore("startup", discover=True)
    for second in range(6):
        controller.observe(sample(20 + second, audio=audio), second)
        assert not controller.quiet
    for second in (6, 7):
        controller.observe(sample(20 + second), second)
    controller.observe(sample(28, audio=audio), 8)
    for second in range(9, 12):
        controller.observe(sample(20 + second), second)
        assert not controller.quiet
    controller.observe(sample(32), 12)
    assert controller.quiet
    assert run.calls[-2:] == [run.fan_quiet, MINIMUM]
    controller.observe(sample(33, audio=audio), 13)
    assert not controller.quiet
    assert run.events[-1][1]["reason"] == expected_reason


def test_idle_threshold_and_unobserved_gaps(setup):
    run = setup(elevated=False)
    controller = run.controller
    assert controller.restore("startup", discover=True)
    for second in range(4):
        controller.observe(sample(0.25, tick=second), second)
    controller.observe(sample(10, tick=3), 10)
    assert not controller.quiet
    for second in range(11, 14):
        controller.observe(sample(second, tick=3), second)
    assert controller.quiet
    controller.observe(sample(0, tick=None), 14)
    assert not controller.quiet
    assert run.calls == [run.fan_normal, run.fan_quiet, run.fan_normal]
    assert [event for event, _ in run.events].count("gpu_skipped") == 3


@pytest.mark.parametrize("stop_kind", ["exception", "signal", "session_end", "failed_entry"])
def test_monitor_restores_on_start_and_stop(setup, monkeypatch, stop_kind):
    run = setup(fail=MINIMUM if stop_kind == "failed_entry" else None)
    times = iter(range(4))
    monkeypatch.setattr(quiet, "time", SimpleNamespace(monotonic=lambda: next(times), sleep=lambda _: None))
    handlers = {15: None}

    def register(number, handler):
        old = handlers[number]
        handlers[number] = handler
        return old

    monkeypatch.setattr(quiet, "signal", SimpleNamespace(SIGTERM=15, signal=register))

    def open_signals(_, *, on_end_session, gpu):
        assert gpu is False
        assert run.calls == [run.fan_normal, QUERY, DEFAULT, RESET]
        readings = iter(sample(second) for second in range(4))

        def read():
            if (reading := next(readings, None)) is not None:
                return reading
            if stop_kind == "exception":
                raise RuntimeError("unexpected signal reader error")
            if stop_kind == "signal":
                handlers[15](15, None)
            if stop_kind == "session_end":
                on_end_session()
                assert run.calls[-3:] == [run.fan_normal, DEFAULT, RESET]
            return sample(4)

        return SimpleNamespace(sample=read)

    monkeypatch.setattr(quiet, "WindowsSignals", open_signals)
    failure = stop_kind in ("exception", "failed_entry")
    assert quiet.monitor(run.controller) == int(failure)
    assert run.calls[-3:] == [run.fan_normal, DEFAULT, RESET]
    assert run.calls.count(QUERY) == 1
    assert run.calls.count(run.fan_normal) == 2
    assert handlers[15] is None
    reason = {"exception": "exception", "failed_entry": "exception",
              "signal": "shutdown", "session_end": "session_end"}[stop_kind]
    assert [(event, details["reason"]) for event, details in run.events if event == "exit"] == [
        ("exit", reason),
    ]
    assert sum(event == "failure" for event, _ in run.events) == int(failure)


@pytest.mark.parametrize("failed_command", [DEFAULT, QUERY])
def test_restore_logs_failures_and_still_resets_clocks(setup, failed_command):
    run = setup(fail=failed_command)
    assert not run.controller.restore("startup", discover=True)
    assert run.calls[0] == run.fan_normal
    assert run.calls[-1] == (RESET if failed_command == DEFAULT else ("nvidia-smi", "-rgc"))
    assert run.events[-2][1]["ok"] is False
    assert run.events[-1][0] == "failure"


def test_gpu_query_preserves_separate_limits_for_each_device():
    assert quiet.gpu_limits("0, 82.50, 173.25\n2, 45, 65\n") == {
        "0": ("82.50", "173.25"), "2": ("45", "65"),
    }


def test_main_reads_adjacent_policy_and_logs_to_pc_state(tmp_path, monkeypatch):
    policy_path = tmp_path / "quiet_sleep.json"
    policy_path.write_text(json.dumps({"fancontrol_exe": "fan/FanControl.exe",
                                       "quiet_config": "quiet.json", "normal_config": "normal.json"}),
                           encoding="utf-8")
    state = tmp_path / "pc-load"
    monkeypatch.setattr(quiet, "DEFAULT_POLICY", policy_path)
    monkeypatch.setattr(quiet.pc_state, "state_directory", lambda: state)
    monkeypatch.setattr(quiet.ctypes, "windll",
                        SimpleNamespace(shell32=SimpleNamespace(IsUserAnAdmin=lambda: 0)), raising=False)
    calls = []
    def run_hidden(args, *, cwd):
        calls.append((args, cwd))
        (cwd / "Configurations").mkdir(parents=True, exist_ok=True)
        (cwd / "Configurations" / "CACHE").write_text(json.dumps({"CurrentConfigFileName": args[2]}))

    monkeypatch.setattr(quiet, "run_hidden", run_hidden)

    def monitor(controller):
        assert controller.policy.idle_seconds == 900
        return int(not controller.restore("startup", discover=True))

    monkeypatch.setattr(quiet, "monitor", monitor)
    assert quiet.main([]) == 0
    exe = tmp_path / "fan" / "FanControl.exe"
    assert calls == [((str(exe), "-c", "normal.json"), exe.parent)]
    path, = state.glob("quiet-sleep-*.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["type"] for row in rows] == ["gpu_skipped", "restore"]
    assert all(datetime.fromisoformat(row["at"]).tzinfo for row in rows)


def test_child_uses_hidden_startup(monkeypatch):
    def fake_run(args, **options):
        assert args == QUERY
        assert options["creationflags"] == 0x08000000
        assert options["startupinfo"].dwFlags == 1
        assert options["startupinfo"].wShowWindow == 0
        assert options["check"] is True
        return SimpleNamespace(stdout="limits")

    monkeypatch.setattr(quiet, "subprocess", SimpleNamespace(
        STARTUPINFO=lambda: SimpleNamespace(dwFlags=0), STARTF_USESHOWWINDOW=1,
        SW_HIDE=0, CREATE_NO_WINDOW=0x08000000, DEVNULL=-3, run=fake_run,
    ))
    assert quiet.run_hidden(QUERY) == "limits"


def test_restore_fails_when_fancontrol_does_not_load_the_normal_config(setup):
    run = setup()
    run.controller.fan(run.controller.policy.quiet_config)
    run = setup(ignored=run.fan_normal)
    assert run.controller.restore("input") is False
    failures = [fields for event, fields in run.events if event == "failure"]
    assert [failure["action"] for failure in failures] == ["fancontrol"]


def test_failed_restore_stays_pending_and_is_retried(setup, monkeypatch):
    run = setup(fail=DEFAULT)
    now = [0.0]
    monkeypatch.setattr(quiet, "_monotonic", lambda: now[0])
    assert run.controller.restore("input") is False
    assert run.controller.quiet is True
    # Still inside the retry window: no new commands.
    calls = len(run.calls)
    now[0] = 10.0
    assert run.controller.observe(sample(0, tick=2), 1.0) is False
    assert len(run.calls) == calls
    # After the window the restore runs again.
    now[0] = 40.0
    run.controller.observe(sample(0, tick=3), 2.0)
    assert run.calls.count(run.fan_normal) == 2


def test_gpu_rows_without_limits_are_skipped():
    assert quiet.gpu_limits("0, [N/A], [N/A]\n1, 100.00, 200.00\n") == {"1": ("100.00", "200.00")}
