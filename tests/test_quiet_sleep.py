from datetime import datetime, timezone
import json
import subprocess
from types import SimpleNamespace

import pytest

from scripts import quiet_sleep as quiet
from scripts.away_recorder import InputReading, Sample, UNKNOWN


GPU = "GPU-11111111-2222-3333-4444-555555555555"
GPU2 = "GPU-66666666-7777-8888-9999-000000000000"
QUERY = ("nvidia-smi", "--query-gpu=uuid,power.min_limit,power.default_limit,power.limit",
         "--format=csv,noheader,nounits")
MINIMUM = ("nvidia-smi", "-i", GPU, "-pl", "82.50")
DEFAULT = ("nvidia-smi", "-i", GPU, "-pl", "173.25")
RESET = ("nvidia-smi", "-i", GPU, "-rgc")
LOCK = ("nvidia-smi", "-i", GPU, "-lgc", "250,850")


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
        run = SimpleNamespace(
            calls=[], events=[], failures={fail}, unreadable=set(), timeouts=[],
            limits={GPU: ("82.50", "173.25")}, power={GPU: "173.25"}, clocks={},
            fan_quiet=(str(exe), "-c", policy.quiet_config),
            fan_normal=(str(exe), "-c", policy.normal_config), fan_cache=state,
            state_directory=tmp_path / "pc-load",
        )

        def command(args, *, cwd=None, timeout=None):
            assert cwd == (exe.parent if args[0] == str(exe) else None)
            run.calls.append(args)
            if timeout is not None:
                run.timeouts.append(timeout)
            if args in run.failures:
                raise OSError("command failed")
            if args[0] == str(exe) and args != ignored:
                state.write_text(json.dumps({"CurrentConfigFileName": args[2]}), encoding="utf-8")
            if args == QUERY:
                return "\n".join(
                    f"{uuid}, [N/A], [N/A], [N/A]" if uuid in run.unreadable else
                    f"{uuid}, {low}, {default}, {run.power[uuid]}"
                    for uuid, (low, default) in run.limits.items()
                )
            if args[:2] == ("nvidia-smi", "-i"):
                uuid, action = args[2:4]
                if action == "-pl":
                    run.power[uuid] = args[4]
                elif action == "-lgc":
                    run.clocks[uuid] = args[4]
                elif action == "-rgc":
                    run.clocks.pop(uuid, None)
            return ""

        def log(event, **fields):
            run.events.append((event, fields))

        run.controller = quiet.QuietSleep(policy, elevated=elevated, command=command, log=log,
                                          state_directory=run.state_directory)
        return run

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
    assert run.calls[-4:] == [run.fan_normal, QUERY, DEFAULT, RESET]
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
                on_end_session(True)
                assert run.calls[-4:] == [run.fan_normal, QUERY, DEFAULT, RESET]
            return sample(4)

        return SimpleNamespace(sample=read)

    monkeypatch.setattr(quiet, "WindowsSignals", open_signals)
    failure = stop_kind in ("exception", "failed_entry")
    assert quiet.monitor(run.controller) == int(failure)
    assert run.calls[-4:] == [run.fan_normal, QUERY, DEFAULT, RESET]
    assert run.calls.count(QUERY) == 3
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
    assert quiet.gpu_limits(f"{GPU}, 82.50, 173.25, 155\n{GPU2}, 45, 65, 60\n") == {
        GPU: quiet.GpuLimits("82.50", "173.25", "155"), GPU2: quiet.GpuLimits("45", "65", "60"),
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
        assert controller.gpu_state_path == state / quiet.GPU_STATE_FILE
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
    assert run.controller.restore("startup", discover=True) is False
    assert run.controller.retry_at == 30.0
    # Still inside the retry window: no new commands.
    calls = len(run.calls)
    now[0] = 10.0
    assert run.controller.observe(sample(0, tick=2), 1.0) is False
    assert len(run.calls) == calls
    # After the window the sample has no restore reason and does not yet want quiet.
    now[0] = 40.0
    run.failures.clear()
    assert run.controller.observe(sample(2, tick=2), 2.0)
    assert run.calls.count(run.fan_normal) == 2
    assert run.controller.retry_at is None


def test_gpu_rows_without_limits_are_skipped():
    output = f"{GPU}, [N/A], [N/A], [N/A]\n{GPU2}, 100.00, 200.00, 150.00\n"
    assert quiet.gpu_limits(output) == {GPU2: quiet.GpuLimits("100.00", "200.00", "150.00")}


@pytest.mark.parametrize("failed_restore", ["startup", "audio"])
def test_pending_restore_can_reenter_quiet_after_silence(setup, monkeypatch, failed_restore):
    run = setup()
    controller = run.controller
    now = 0
    monkeypatch.setattr(quiet, "_monotonic", lambda: now)
    if failed_restore == "startup":
        run.failures.add(run.fan_normal)
        assert not controller.restore("startup", discover=True)
    else:
        assert controller.restore("startup", discover=True)
        run.power[GPU] = "150"
        for now in range(4):
            controller.observe(sample(40 + now), now)
        assert run.power[GPU] == "82.50"
        now = 4
        run.failures.add(RESET)
        assert not controller.observe(sample(44, audio=True), now)
        assert run.power[GPU] == "150"

    retry_at = controller.retry_at
    run.failures.clear()
    calls = len(run.calls)
    for now in range(now + 1, int(retry_at)):
        assert not controller.observe(sample(40 + now), now)
    assert len(run.calls) == calls
    now = retry_at
    assert controller.observe(sample(40 + now), now)
    assert controller.quiet and controller.retry_at is None
    assert run.calls[calls:] == [QUERY, run.fan_quiet, MINIMUM, LOCK]
    assert run.power[GPU] == "82.50"
    assert run.clocks[GPU] == "250,850"
    assert json.loads(run.fan_cache.read_text())["CurrentConfigFileName"] == controller.policy.quiet_config

    now += 1
    assert controller.observe(sample(0, tick=2), now)
    assert run.power[GPU] == ("150" if failed_restore == "audio" else "173.25")
    assert not controller.gpu_state_path.exists()


@pytest.mark.parametrize("unavailable", ["unreadable", "absent"])
def test_startup_restores_recorded_gpus_and_retries_unavailable_devices(setup, monkeypatch, unavailable):
    run = setup()
    first = run.controller
    run.limits[GPU2] = ("45", "65")
    originals = {GPU: "150", GPU2: "60"}
    run.power.update(originals)
    command = first.command

    def check_state_before_command(args, **kwargs):
        if args[0] == "nvidia-smi" and "-pl" in args:
            assert json.loads(first.gpu_state_path.read_text()) == originals
        return command(args, **kwargs)

    first.command = check_state_before_command
    first.enter()
    assert run.power == {GPU: "82.50", GPU2: "45"}
    assert run.clocks == {GPU: "250,850", GPU2: "250,850"}

    # A fresh monitor sees a different GPU enumeration order and an unavailable device.
    run.limits = {GPU2: run.limits[GPU2], GPU: run.limits[GPU]}
    second_limits = run.limits[GPU2]
    if unavailable == "absent":
        del run.limits[GPU2]
    else:
        run.unreadable.add(GPU2)
    second = quiet.QuietSleep(first.policy, elevated=True, command=command, log=first.log,
                              state_directory=run.state_directory)
    now = 0
    monkeypatch.setattr(quiet, "_monotonic", lambda: now)
    assert not second.restore("startup", discover=True)
    assert run.power == {GPU: "150", GPU2: "45"}
    assert run.clocks == {GPU2: "250,850"}
    assert json.loads(second.gpu_state_path.read_text()) == originals

    run.limits[GPU2] = second_limits
    run.unreadable.clear()
    now = second.retry_at
    assert second.observe(sample(0), now)
    assert run.power == originals
    assert run.clocks == {}
    assert second.retry_at is None
    assert not second.gpu_state_path.exists()


@pytest.mark.parametrize("finish_message", [True, False])
def test_session_query_retries_and_confirmation_or_cancel_is_handled(setup, monkeypatch, finish_message):
    run = setup()
    controller = run.controller
    now = 0
    monkeypatch.setattr(quiet, "_monotonic", lambda: now)
    monkeypatch.setattr(quiet, "time", SimpleNamespace(monotonic=lambda: now, sleep=lambda _: None))
    monkeypatch.setattr(quiet, "signal", SimpleNamespace())
    command = controller.command
    attempts = []

    def fail_twice(args, **kwargs):
        if args == RESET and kwargs.get("timeout") is not None:
            attempts.append(kwargs["timeout"])
            if len(attempts) < 3:
                raise OSError("temporary failure")
        return command(args, **kwargs)

    controller.command = fail_twice

    def open_signals(_, *, on_end_session, gpu):
        def read():
            nonlocal now
            assert now <= 12
            if now == 4:
                on_end_session(None)
                assert attempts == [5, 5, 5]
                assert controller.retry_at is None
                assert not controller.gpu_state_path.exists()
            if now == 8:
                assert run.calls.count(MINIMUM) == 1
                on_end_session(finish_message)
            if now == 12:
                assert not finish_message
                assert run.calls.count(MINIMUM) == 2
                on_end_session(True)
            reading = sample(40 + now)
            now += 1
            return reading

        return SimpleNamespace(sample=read)

    monkeypatch.setattr(quiet, "WindowsSignals", open_signals)
    assert quiet.monitor(controller) == 0
    assert now == (9 if finish_message else 13)
    assert all(0 < timeout <= 5 for timeout in run.timeouts)


@pytest.mark.parametrize("slow", [False, True])
def test_failed_session_restore_keeps_monitoring_within_deadline(setup, monkeypatch, slow):
    run = setup()
    controller = run.controller
    now = 0
    monkeypatch.setattr(quiet, "_monotonic", lambda: now)
    monkeypatch.setattr(quiet, "time", SimpleNamespace(monotonic=lambda: now, sleep=lambda _: None))
    monkeypatch.setattr(quiet, "signal", SimpleNamespace())
    command = controller.command
    attempts = []
    advanced_to_retry = False

    def fail_in_session(args, *, timeout=None, **kwargs):
        nonlocal now
        if args == run.fan_normal and timeout is not None:
            attempts.append(timeout)
            if slow:
                now += timeout
                raise subprocess.TimeoutExpired(args, timeout)
            raise OSError("temporary failure")
        return command(args, **kwargs)

    controller.command = fail_in_session

    def open_signals(_, *, on_end_session, gpu):
        def read():
            nonlocal now, advanced_to_retry
            if now == 4:
                on_end_session(True)
                assert attempts == ([5] if slow else [5, 5, 5])
                assert now == (9 if slow else 4)
                assert controller.gpu_state_path.exists()
                assert controller.retry_at is not None
            elif now >= 5:
                assert not advanced_to_retry
                advanced_to_retry = True
                now = controller.retry_at
            reading = sample(40 + now)
            now += 1
            return reading

        return SimpleNamespace(sample=read)

    monkeypatch.setattr(quiet, "WindowsSignals", open_signals)
    assert quiet.monitor(controller) == 0
    assert controller.retry_at is None
    assert not controller.gpu_state_path.exists()
    assert run.calls.count(MINIMUM) == 1
