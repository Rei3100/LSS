from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import quiet_sleep as quiet
from scripts.away_recorder import InputReading, Sample, UNKNOWN


GPU = "GPU-11111111-2222-3333-4444-555555555555"
GPU2 = "GPU-66666666-7777-8888-9999-000000000000"
NVIDIA_SMI = str(Path(__file__).resolve().with_name("nvidia-smi.exe"))
QUERY = (NVIDIA_SMI, "--query-gpu=uuid,power.min_limit,power.default_limit,power.limit",
         "--format=csv,noheader,nounits")
MINIMUM = (NVIDIA_SMI, "-i", GPU, "-pl", "82.50")
RESTORE_GPU = (NVIDIA_SMI, "-i", GPU, "-pl", "173.25")
RESET = (NVIDIA_SMI, "-i", GPU, "-rgc")
LOCK = (NVIDIA_SMI, "-i", GPU, "-lgc", "250,850")
RESTORE_GPU2 = (NVIDIA_SMI, "-i", GPU2, "-pl", "60")
RESET_GPU2 = (NVIDIA_SMI, "-i", GPU2, "-rgc")


def test_installation_procedure_lists_installed_files():
    staging, _, installation = quiet.__doc__.partition("Run step 2")
    for path in quiet.INSTALLED_FILES:
        assert f"'{path}'" in staging
        assert f"'{path}'" in installation


def test_installed_quiet_sleep_help(tmp_path):
    checkout = Path(__file__).resolve().parents[1]
    for path in quiet.INSTALLED_FILES:
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkout / path, destination)

    env = {"SystemRoot": os.environ["SystemRoot"]} if os.name == "nt" else {}
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(tmp_path / "scripts" / "quiet_sleep.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert result.returncode == 0, result.stderr


def sample(age, *, tick=1, audio=False, display_off=True):
    reading = UNKNOWN if tick is None else InputReading(tick, age)
    return Sample(datetime(2026, 12, 3, tzinfo=timezone.utc), reading, display_off, audio)


@pytest.fixture
def setup(tmp_path):
    def build(*, elevated=True, fail=None, clocks=(250, 850), ignored=None):
        exe = tmp_path / "FanControl.exe"
        policy = quiet.Policy(exe, "quietSleep.json", "userConfig.json", nvidia_smi=NVIDIA_SMI,
                              graphics_clocks_mhz=clocks, idle_seconds=3, confirm_seconds=0)
        state = tmp_path / "Configurations" / "CACHE"
        state.parent.mkdir(exist_ok=True)
        run = SimpleNamespace(
            calls=[], events=[], failures={fail}, timeouts=[],
            limits={GPU: ("82.50", "173.25")}, power={GPU: "173.25"}, clocks={},
            fan_quiet=(str(exe), "-c", policy.quiet_config),
            fan_normal=(str(exe), "-c", policy.normal_config), fan_cache=state,
            state_directory=tmp_path / "state",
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
                    f"{uuid}, {low}, {default}, {run.power[uuid]}"
                    for uuid, (low, default) in run.limits.items()
                )
            if args[:2] == (NVIDIA_SMI, "-i"):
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
    assert controller.restore("startup")
    assert run.calls == [run.fan_normal]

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
    assert run.calls[-3:] == [run.fan_normal, RESTORE_GPU, RESET]
    assert [(event, details["reason"]) for event, details in run.events] == [
        ("restore", "startup"), ("enter", "silent_idle"), ("exit", "input"),
    ]


@pytest.mark.parametrize(("audio", "expected_reason"), [(True, "audio"), (UNKNOWN, "signal_unavailable")])
def test_audio_or_unknown_restarts_silent_span_even_with_display_off(setup, audio, expected_reason):
    run = setup(clocks=None)
    controller = run.controller
    run.clocks[GPU] = "1200,1700"
    assert controller.restore("startup")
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
    assert all("-rgc" not in args for args in run.calls)
    assert run.clocks == {GPU: "1200,1700"}
    assert run.events[-1][1]["reason"] == expected_reason


def test_idle_threshold_and_unobserved_gaps(setup):
    run = setup(elevated=False)
    controller = run.controller
    assert controller.restore("startup")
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
        assert run.calls == [run.fan_normal]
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
                assert run.calls[-3:] == [RESTORE_GPU, RESET, run.fan_normal]
            return sample(4)

        return SimpleNamespace(sample=read)

    monkeypatch.setattr(quiet, "WindowsSignals", open_signals)
    failure = stop_kind in ("exception", "failed_entry")
    assert quiet.monitor(run.controller) == int(failure)
    if stop_kind == "failed_entry":
        assert run.calls[-2:] == [run.fan_normal, RESTORE_GPU]
        assert RESET not in run.calls
    elif stop_kind != "session_end":
        assert run.calls[-3:] == [run.fan_normal, RESTORE_GPU, RESET]
    assert run.calls.count(QUERY) == 1
    assert run.calls.count(run.fan_normal) == 2
    assert handlers[15] is None
    reason = {"exception": "exception", "failed_entry": "exception",
              "signal": "shutdown", "session_end": "session_end"}[stop_kind]
    assert [(event, details["reason"]) for event, details in run.events if event == "exit"] == [
        ("exit", reason),
    ]
    assert sum(event == "failure" for event, _ in run.events) == int(failure)


def test_startup_without_gpu_record_does_not_call_nvidia_smi(setup, monkeypatch):
    run = setup()
    run.clocks[GPU] = "1200,1700"
    assert not run.controller.gpu_state_path.exists()

    def stop_before_first_sample():
        assert run.calls == [run.fan_normal]
        raise KeyboardInterrupt

    monkeypatch.setattr(quiet, "signal", SimpleNamespace())
    monkeypatch.setattr(quiet, "WindowsSignals",
                        lambda *args, **kwargs: SimpleNamespace(sample=stop_before_first_sample))
    assert quiet.monitor(run.controller) == 0

    assert run.calls == [run.fan_normal, run.fan_normal]
    assert run.clocks == {GPU: "1200,1700"}
    assert not run.controller.gpu_state_path.exists()


def test_gpu_query_preserves_separate_limits_for_each_device():
    assert quiet.gpu_limits(f"{GPU}, 82.50, 173.25, 155\n{GPU2}, 45, 65, 60\n") == {
        GPU: quiet.GpuLimits("82.50", "173.25", "155"), GPU2: quiet.GpuLimits("45", "65", "60"),
    }


@pytest.mark.parametrize(("key", "value"), [
    ("nvidia_smi", None),
    ("nvidia_smi", "nvidia-smi"),
    ("nvidia_smi", "bin/nvidia-smi.exe"),
    ("fancontrol_exe", "FanControl.exe"),
    ("fancontrol_exe", "fan/FanControl.exe"),
])
def test_policy_requires_absolute_executable_paths(tmp_path, key, value):
    policy_path = tmp_path / "quiet_sleep.json"
    values = {
        "fancontrol_exe": str(tmp_path / "FanControl.exe"),
        "nvidia_smi": NVIDIA_SMI,
        "quiet_config": "quiet.json",
        "normal_config": "normal.json",
    }
    if value is None:
        del values[key]
    else:
        values[key] = value
    policy_path.write_text(json.dumps(values), encoding="utf-8")

    message = "must be a nonempty string" if value is None else "must be an absolute path"
    with pytest.raises(ValueError, match=f"{key} {message}"):
        quiet.Policy.load(policy_path)


@pytest.mark.parametrize("elevated", [False, True])
def test_main_uses_installed_state_for_gpu_record_and_logs(tmp_path, monkeypatch, elevated):
    installed = tmp_path / "quiet-sleep"
    scripts = installed / "scripts"
    scripts.mkdir(parents=True)
    policy_path = scripts / "quiet_sleep.json"
    exe = scripts / "fan" / "FanControl.exe"
    policy_path.write_text(json.dumps({"fancontrol_exe": str(exe), "nvidia_smi": NVIDIA_SMI,
                                       "quiet_config": "quiet.json", "normal_config": "normal.json"}),
                           encoding="utf-8")
    state = installed / "state"
    pc_load_state = tmp_path / "pc-load"
    monkeypatch.setattr(quiet, "__file__", str(scripts / "quiet_sleep.py"))
    monkeypatch.setattr(quiet, "DEFAULT_POLICY", policy_path)
    monkeypatch.setattr(quiet.pc_state, "state_directory", lambda: pc_load_state)
    monkeypatch.setattr(quiet.ctypes, "windll",
                        SimpleNamespace(shell32=SimpleNamespace(IsUserAnAdmin=lambda: elevated)), raising=False)
    restore_power = (NVIDIA_SMI, "-i", GPU, "-pl", "150")
    gpu_state = state / quiet.GPU_STATE_FILE
    quiet.pc_state.write_state(gpu_state, {GPU: {"power_limit": "150", "locked": False}})
    pc_load_record = pc_load_state / quiet.GPU_STATE_FILE
    other_state = {GPU: {"power_limit": "99", "locked": False}}
    quiet.pc_state.write_state(pc_load_record, other_state)
    calls = []

    def run_hidden(args, *, cwd=None):
        calls.append((args, cwd))
        if cwd is not None:
            (cwd / "Configurations").mkdir(parents=True, exist_ok=True)
            (cwd / "Configurations" / "CACHE").write_text(json.dumps({"CurrentConfigFileName": args[2]}))

    monkeypatch.setattr(quiet, "run_hidden", run_hidden)

    def monitor(controller):
        assert controller.policy.idle_seconds == 900
        assert controller.gpu_state_path == gpu_state
        return int(not controller.restore("startup"))

    monkeypatch.setattr(quiet, "monitor", monitor)
    assert quiet.main([]) == 0
    assert calls == ([((str(exe), "-c", "normal.json"), exe.parent)]
                     + ([(restore_power, None)] if elevated else []))
    assert gpu_state.exists() == (not elevated)
    assert json.loads(pc_load_record.read_text()) == other_state
    assert list(pc_load_state.iterdir()) == [pc_load_record]
    path, = state.glob("quiet-sleep-*.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["type"] for row in rows] == (["restore"] if elevated else ["gpu_skipped", "restore"])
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


def test_failed_startup_fan_restore_stays_pending_and_is_retried(setup, monkeypatch):
    run = setup()
    run.failures.add(run.fan_normal)
    now = [0.0]
    monkeypatch.setattr(quiet, "_monotonic", lambda: now[0])
    assert run.controller.restore("startup") is False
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
    assert run.calls == [run.fan_normal, run.fan_normal]
    assert run.controller.retry_at is None


def test_gpu_rows_without_limits_are_skipped():
    output = f"{GPU}, [N/A], [N/A], [N/A]\n{GPU2}, 100.00, 200.00, 150.00\n"
    assert quiet.gpu_limits(output) == {GPU2: quiet.GpuLimits("100.00", "200.00", "150.00")}


@pytest.mark.parametrize("failed_restore", ["startup", "audio"])
def test_pending_restore_can_reenter_quiet_after_silence(setup, monkeypatch, failed_restore):
    run = setup()
    controller = run.controller
    run.power[GPU] = "150"
    expected_power = "150"
    now = 0
    monkeypatch.setattr(quiet, "_monotonic", lambda: now)
    if failed_restore == "startup":
        run.failures.add(run.fan_normal)
        assert not controller.restore("startup")
    else:
        assert controller.restore("startup")
        for now in range(4):
            controller.observe(sample(40 + now), now)
        assert run.power[GPU] == "82.50"
        now = 4
        run.failures.add(RESET)
        assert not controller.observe(sample(44, audio=True), now)
        assert run.power[GPU] == "150"
        run.power[GPU] = expected_power = "200"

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
    assert json.loads(controller.gpu_state_path.read_text()) == {
        GPU: {"power_limit": expected_power, "locked": True},
    }
    assert json.loads(run.fan_cache.read_text())["CurrentConfigFileName"] == controller.policy.quiet_config

    now += 1
    assert controller.observe(sample(0, tick=2), now)
    assert run.power[GPU] == expected_power
    assert not controller.gpu_state_path.exists()


@pytest.mark.parametrize("failed_command", [None, RESTORE_GPU2, RESET_GPU2])
def test_startup_restores_recorded_gpus_without_query_and_retries_failed_commands(
    setup, monkeypatch, failed_command,
):
    run = setup()
    first = run.controller
    run.limits[GPU2] = ("45", "65")
    originals = {GPU: "150", GPU2: "60"}
    run.power.update(originals)
    command = first.command

    def check_state_before_command(args, **kwargs):
        if args == MINIMUM:
            assert json.loads(first.gpu_state_path.read_text()) == {
                uuid: {"power_limit": power, "locked": False} for uuid, power in originals.items()
            }
        return command(args, **kwargs)

    first.command = check_state_before_command
    first.enter()
    assert run.power == {GPU: "82.50", GPU2: "45"}
    assert run.clocks == {GPU: "250,850", GPU2: "250,850"}
    assert json.loads(first.gpu_state_path.read_text()) == {
        uuid: {"power_limit": power, "locked": True} for uuid, power in originals.items()
    }

    run.calls.clear()
    run.failures.update({QUERY, failed_command})
    second = quiet.QuietSleep(first.policy, elevated=True, command=command, log=first.log,
                              state_directory=run.state_directory)
    now = 0
    monkeypatch.setattr(quiet, "_monotonic", lambda: now)
    assert second.restore("startup") == (failed_command is None)
    assert run.calls == [run.fan_normal, (NVIDIA_SMI, "-i", GPU, "-pl", "150"),
                         RESTORE_GPU2, RESET, RESET_GPU2]
    if failed_command is not None:
        assert run.power == {GPU: "150", GPU2: "45" if failed_command == RESTORE_GPU2 else "60"}
        assert json.loads(second.gpu_state_path.read_text()) == {
            GPU2: ({"power_limit": "60", "locked": True, "power_restored": True}
                   if failed_command == RESET_GPU2 else {"power_limit": "60", "locked": False}),
        }
        run.failures.remove(failed_command)
        now = second.retry_at
        assert second.observe(sample(0), now)

    assert QUERY not in run.calls
    assert run.calls.count(RESTORE_GPU2) == (2 if failed_command == RESTORE_GPU2 else 1)
    assert run.calls.count(RESET) == 1
    assert run.calls.count(RESET_GPU2) == (2 if failed_command == RESET_GPU2 else 1)
    assert run.power == originals
    assert run.clocks == {}
    assert second.retry_at is None
    assert not second.gpu_state_path.exists()


def test_retry_for_failed_second_gpu_preserves_new_limit_on_restored_gpu(setup, monkeypatch):
    run = setup(fail=RESTORE_GPU2)
    controller = run.controller
    run.limits[GPU2] = ("45", "65")
    run.power[GPU2] = "60"
    controller.enter()

    now = 0
    monkeypatch.setattr(quiet, "_monotonic", lambda: now)
    assert not controller.restore("input")
    assert run.power == {GPU: "173.25", GPU2: "45"}
    remaining = {GPU2: {"power_limit": "60", "locked": False}}
    assert json.loads(controller.gpu_state_path.read_text()) == remaining

    run.power[GPU] = "200"
    run.calls.clear()
    now = controller.retry_at
    assert not controller.observe(sample(0), now)
    assert run.calls == [run.fan_normal, RESTORE_GPU2]
    assert run.power == {GPU: "200", GPU2: "45"}
    assert json.loads(controller.gpu_state_path.read_text()) == remaining


@pytest.mark.parametrize("write_fails", [False, True], ids=["saved", "write-failed"])
def test_clock_reset_retry_preserves_new_power_limit(setup, monkeypatch, write_fails):
    run = setup(fail=RESET)
    controller = run.controller
    controller.enter()
    original = {"power_limit": "173.25", "locked": True}

    def fail_write(*args):
        raise OSError("cannot save restored power limit")

    with monkeypatch.context() as patch:
        if write_fails:
            patch.setattr(quiet.pc_state, "write_state", fail_write)
        assert not controller.restore("input")
    assert run.calls[-3:] == [run.fan_normal, RESTORE_GPU, RESET]
    assert run.power[GPU] == "173.25"
    assert run.clocks[GPU] == "250,850"
    assert json.loads(controller.gpu_state_path.read_text()) == {
        GPU: original if write_fails else {**original, "power_restored": True},
    }

    run.power[GPU] = "200"
    run.failures.clear()
    run.calls.clear()
    if not write_fails:
        # A new controller must honor the saved flag without any in-memory state.
        controller = quiet.QuietSleep(controller.policy, elevated=True, command=controller.command,
                                      log=controller.log, state_directory=run.state_directory)
    assert controller.restore("retry" if write_fails else "startup")
    assert run.calls == [run.fan_normal, RESET]
    assert run.power[GPU] == "200"
    assert run.clocks == {}
    assert not controller.gpu_state_path.exists()


def test_failed_reentry_write_keeps_restored_power_limit_in_memory(setup, monkeypatch):
    run = setup(fail=RESET)
    controller = run.controller
    controller.enter()

    def fail_write(*args):
        raise OSError("cannot save GPU state")

    with monkeypatch.context() as patch:
        patch.setattr(quiet.pc_state, "write_state", fail_write)
        assert not controller.restore("input")
        assert run.power[GPU] == "173.25"
        run.power[GPU] = "200"
        with pytest.raises(OSError, match="cannot save GPU state"):
            controller.enter()

    run.failures.clear()
    run.calls.clear()
    assert controller.restore("retry")
    assert run.calls == [run.fan_normal, RESET]
    assert run.power[GPU] == "200"
    assert run.clocks == {}
    assert not controller.gpu_state_path.exists()


def test_legacy_gpu_record_migrates_without_resetting_clocks(setup):
    run = setup(fail=RESTORE_GPU2)
    controller = run.controller
    run.clocks[GPU2] = "1200,1700"
    quiet.pc_state.write_state(controller.gpu_state_path, {GPU2: "60"})

    assert not controller.restore("startup")
    assert json.loads(controller.gpu_state_path.read_text()) == {
        GPU2: {"power_limit": "60", "locked": False},
    }
    run.failures.clear()
    assert controller.restore("retry")
    assert run.calls == [run.fan_normal, RESTORE_GPU2] * 2
    assert run.clocks == {GPU2: "1200,1700"}
    assert not controller.gpu_state_path.exists()


def test_recorded_lock_is_reset_even_after_the_clock_policy_is_cleared(setup):
    run = setup(clocks=None)
    controller = run.controller
    quiet.pc_state.write_state(controller.gpu_state_path, {
        GPU: {"power_limit": "173.25", "locked": True},
    })
    assert controller.restore("startup")
    assert run.calls == [run.fan_normal, RESTORE_GPU, RESET]


def test_failed_power_restore_saves_successful_clock_reset(setup):
    run = setup(fail=RESTORE_GPU)
    controller = run.controller
    controller.enter()

    assert not controller.restore("input")
    assert run.clocks == {}
    assert json.loads(controller.gpu_state_path.read_text()) == {
        GPU: {"power_limit": "173.25", "locked": False},
    }


def test_partial_entry_keeps_the_record_of_a_failed_clock_lock(setup):
    lock_gpu2 = (NVIDIA_SMI, "-i", GPU2, "-lgc", "250,850")
    run = setup(fail=lock_gpu2)
    controller = run.controller
    run.limits[GPU2] = ("45", "65")
    run.power[GPU2] = "60"
    run.clocks[GPU2] = "1200,1700"

    with pytest.raises(OSError, match="command failed"):
        controller.enter()
    assert json.loads(controller.gpu_state_path.read_text()) == {
        GPU: {"power_limit": "173.25", "locked": True},
        GPU2: {"power_limit": "60", "locked": True},
    }
    assert controller.restore("exception")
    assert run.calls[-5:] == [run.fan_normal, RESTORE_GPU, RESTORE_GPU2, RESET, RESET_GPU2]


def test_successful_clock_lock_can_be_restored_if_saving_its_flag_fails(setup, monkeypatch):
    run = setup()
    controller = run.controller
    write_state = quiet.pc_state.write_state

    def fail_after_lock(path, state):
        if state[GPU]["locked"]:
            raise OSError("cannot save clock lock")
        write_state(path, state)

    monkeypatch.setattr(quiet.pc_state, "write_state", fail_after_lock)
    with pytest.raises(OSError, match="cannot save clock lock"):
        controller.enter()
    assert controller.restore("exception")
    assert run.calls[-3:] == [run.fan_normal, RESTORE_GPU, RESET]
    assert run.clocks == {}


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
            assert run.power[GPU] == "173.25"
            assert run.clocks == {}
            attempts.append(timeout)
            if slow:
                now += timeout
                raise subprocess.TimeoutExpired(args, timeout)
            raise OSError("temporary failure")
        return command(args, timeout=timeout, **kwargs)

    controller.command = fail_in_session

    def open_signals(_, *, on_end_session, gpu):
        def read():
            nonlocal now, advanced_to_retry
            if now == 4:
                on_end_session(True)
                assert attempts == ([5] if slow else [5, 5, 5])
                assert now == (9 if slow else 4)
                assert not controller.gpu_state_path.exists()
                assert controller.retry_at is not None
                run.power[GPU] = "200"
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
    assert advanced_to_retry
    assert controller.retry_at is None
    assert not controller.gpu_state_path.exists()
    assert run.calls.count(MINIMUM) == 1
    assert run.calls.count(RESTORE_GPU) == 1
    assert run.calls.count(RESET) == 1
    assert run.calls[-1] == run.fan_normal
    assert run.power[GPU] == "200"
    assert all(0 < timeout <= 5 for timeout in run.timeouts)


def test_session_restore_runs_remaining_commands_after_deadline(setup, monkeypatch):
    run = setup()
    controller = run.controller
    run.limits[GPU2] = ("45", "65")
    run.power[GPU2] = "60"
    controller.enter()

    now = 0
    deadline = 5
    monkeypatch.setattr(quiet, "_monotonic", lambda: now)
    command = controller.command
    calls = []

    def time_out_first_gpu(args, *, timeout, **kwargs):
        nonlocal now
        calls.append((args, timeout))
        if args == RESTORE_GPU:
            now += timeout + 0.25
            raise subprocess.TimeoutExpired(args, timeout)
        return command(args, timeout=timeout, **kwargs)

    controller.command = time_out_first_gpu
    assert not controller.restore("session_end", deadline=deadline)
    assert calls == [(RESTORE_GPU, 5), (RESTORE_GPU2, 1), (RESET, 1), (RESET_GPU2, 1),
                     (run.fan_normal, 1)]
    assert run.power == {GPU: "82.50", GPU2: "60"}
    assert run.clocks == {}
    assert json.loads(run.fan_cache.read_text())["CurrentConfigFileName"] == controller.policy.normal_config
    assert json.loads(controller.gpu_state_path.read_text()) == {
        GPU: {"power_limit": "173.25", "locked": False},
    }


def test_user_gpu_limit_is_preserved_at_startup_and_restored_after_quiet(setup):
    run = setup()
    controller = run.controller
    run.power[GPU] = "220"

    assert controller.restore("startup")
    assert run.power[GPU] == "220"

    for now in range(4):
        controller.observe(sample(40 + now), now)
    assert controller.quiet
    assert run.power[GPU] == "82.50"
    state = json.loads(controller.gpu_state_path.read_text())
    assert state[GPU]["power_limit"] == "220"

    assert controller.observe(sample(0, tick=2), 4)
    assert not controller.quiet
    assert run.power[GPU] == "220"
    assert not controller.gpu_state_path.exists()


def test_log_that_cannot_be_written_does_not_raise(tmp_path):
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("x", encoding="utf-8")
    quiet.log_event(blocked, "restore", ok=True)
