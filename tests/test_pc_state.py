import ctypes
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts import batch, dev_launch, gpu_run, pc_state, strata_process_job, whatsnext
from scripts import gpu_lease


@pytest.fixture(autouse=True)
def local_state(monkeypatch, tmp_path):
    import dev_quiet_mode

    monkeypatch.setattr(pc_state, "state_directory", lambda: tmp_path / "pc-load")
    monkeypatch.setattr(dev_quiet_mode, "POLICY", tmp_path / "quiet.json")


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(pc_state, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    return clock


def samples(monkeypatch, *readings):
    remaining = iter(readings)
    monkeypatch.setattr(pc_state, "sample_load", lambda _timeout: next(remaining))


def test_idle_and_unknown_pass_immediately(monkeypatch, clock, capsys):
    samples(monkeypatch, dict.fromkeys(pc_state.RESOURCES, 0), {})
    assert pc_state.main(["--needs", ",".join(pc_state.RESOURCES)]) == 0
    assert pc_state.main(["--needs", "gpu,cpu"]) == 0
    assert clock.now == 0
    assert not capsys.readouterr().out


def test_spike_does_not_defer(monkeypatch, clock):
    samples(monkeypatch, *([{"gpu": 90}] * 6), {"gpu": 0})
    assert pc_state.main(["--needs", "gpu"]) == 0
    assert clock.now == 6 * pc_state.SAMPLE_INTERVAL


def test_recent_sustained_history_is_checked_against_a_fresh_sample(monkeypatch, clock):
    clock.now = 100
    monkeypatch.setattr(pc_state, "saved_observation",
                        lambda: {"at": 99, "since": {"gpu": 99 - pc_state.SUSTAINED_SECONDS}})
    samples(monkeypatch, {"gpu": 90}, {"gpu": 0})
    assert pc_state.check(["gpu"]) == pc_state.DEFERRED
    assert pc_state.check(["gpu"]) == 0
    assert clock.now == 100


def test_stale_history_does_not_make_a_spike_sustained(monkeypatch, clock):
    clock.now = 100
    monkeypatch.setattr(pc_state, "saved_observation",
                        lambda: {"at": 90, "since": {"gpu": 30}})
    samples(monkeypatch, {"gpu": 90}, {"gpu": 0})
    assert pc_state.check(["gpu"]) == 0
    assert clock.now == 101


@pytest.mark.parametrize(("resource", "other", "value"), [
    ("gpu", "cpu", 90), ("gpu-memory", "gpu", 12), ("cpu", "gpu", 90),
    ("memory", "disk", 90), ("disk", "memory", 128),
])
def test_only_sustained_matching_resource_defers(monkeypatch, clock, capsys, resource, other, value):
    monkeypatch.setattr(pc_state, "sample_load", lambda _timeout: {resource: value, other: 0})
    assert pc_state.main(["--needs", other]) == 0
    assert clock.now == 0
    assert pc_state.main(["--needs", resource]) == pc_state.DEFERRED
    assert clock.now == pc_state.SUSTAINED_SECONDS
    assert f"Deferred: sustained owner load on {resource}" in capsys.readouterr().out


def test_counter_aggregation_excludes_development_and_descendants(monkeypatch):
    monkeypatch.setattr(pc_state.os, "cpu_count", lambda: 4)

    def process(pid, parent, name, cpu, ram, io):
        return dict(IDProcess=pid, CreatingProcessID=parent, Name=name,
                    PercentProcessorTime=cpu, WorkingSetPrivate=ram,
                    IOReadBytesPersec=io, IOWriteBytesPersec=0)

    gib = pc_state.GIB
    reads = 32 * 1024**2
    data = {
        "development": {101, 102, 103},
        "processes": [
            process(101, 4, "CoDeX#1", 360, 8 * gib, 8 * reads),
            process(102, 101, "worker", 180, 2 * gib, 4 * reads),
            process(103, 102, "helper", 100, gib, 2 * reads),
            process(104, 4, "game", 80, 2 * gib, reads),
            process(105, 4, "player", 20, gib, 0),
        ],
        "engines": [
            {"Name": f"pid_{pid}_adapter_eng_{engine}", "UtilizationPercentage": value}
            for pid, engine, value in [
                (103, "0_engtype_3D", 95), (104, "0_engtype_3D", 40), (105, "0_engtype_3D", 5),
                (104, "1_engtype_VideoDecode", 20), (103, "1_engtype_VideoDecode", 99),
            ]
        ],
        "gpu_memory": [
            {"Name": f"pid_{pid}_adapter", "DedicatedUsage": ram, "SharedUsage": 0}
            for pid, ram in [(102, 8 * gib), (104, 2 * gib), (105, gib)]
        ],
        "adapter_memory": [{"Name": "adapter", "DedicatedUsage": 11 * gib}],
        "system": [{"TotalVisibleMemorySize": 16 * gib // 1024}],
        "disks": [{"Name": "_Total", "DiskReadBytesPersec": reads, "DiskWriteBytesPersec": 0}],
    }
    load = pc_state.owner_load(data)
    assert load == {
        "gpu": 45, "gpu-memory": 3, "cpu": 25, "memory": 18.75, "disk": 32,
    }
    assert (load.gpu_3d, load.video_decode, load.total_memory_bytes) == (45, 20, 16 * gib)
    # The desktop compositor's 3D work repeats the apps' own drawing and is not counted as 3D activity.
    data["processes"].append(process(106, 4, "dwm", 0, 0, 0))
    data["engines"].append({"Name": "pid_106_adapter_eng_0_engtype_3D", "UtilizationPercentage": 30})
    assert pc_state.owner_load(data).gpu_3d == 45
    data["processes"].pop()
    data["engines"].pop()
    data["engines"][3]["UtilizationPercentage"] = None
    assert pc_state.owner_load(data).video_decode is None
    data["gpu_memory"][1]["DedicatedUsage"] = None
    assert pc_state.owner_load(data)["gpu-memory"] == 1
    assert "gpu-memory" in pc_state.owner_load(data).incomplete
    assert pc_state.owner_load(data)["gpu"] == 45
    data["processes"] = data["processes"][:3]
    data["disks"][0]["DiskReadBytesPersec"] = 0
    assert pc_state.owner_load(data) == dict.fromkeys(pc_state.RESOURCES, 0)
    data["engines"] = None
    load = pc_state.owner_load(data)
    assert load["gpu"] is load.gpu_3d is load.video_decode is None


def test_vram_use_keeps_other_development_jobs_and_deduplicates_shared_usage():
    gib = pc_state.GIB
    data = {
        "development": {101, 102, 103},
        "processes": [{"IDProcess": pid} for pid in (101, 102, 103, 104)],
        "gpu_memory": [{"Name": f"pid_{pid}_adapter", "DedicatedUsage": usage * gib}
                       for pid, usage in ((101, 6), (102, 6), (103, 8), (104, 3.5))],
        # The trial's two processes share their 6 GiB allocation.
        "adapter_memory": [{"Name": "adapter", "DedicatedUsage": 17.5 * gib}],
        "system": [{"TotalDedicatedVideoMemory": 20 * gib}],
    }
    load = pc_state.owner_load(data)
    assert load.used_vram_gib == 17.5
    assert load.trial_vram_credit_gib == 0

    def running(baseline=11.5):
        return pc_state.owner_load(
            data, own_pids={101, 102}, vram_baseline=None if baseline is None else {"adapter": baseline * gib})

    assert running().used_vram_gib == 17.5
    assert running().trial_vram_credit_gib == 6
    assert running(baseline=8).trial_vram_credit_gib == 6  # largest process bounds a larger delta
    assert running(baseline=14).trial_vram_credit_gib == 3.5  # delta bounds the largest process
    assert running(baseline=18).trial_vram_credit_gib == 0
    assert running(baseline=None).trial_vram_credit_gib is None
    del data["gpu_memory"][-1]["DedicatedUsage"]
    assert running().trial_vram_credit_gib == 6  # usage outside the Job comes from the adapter
    del data["gpu_memory"][0]["DedicatedUsage"]
    assert running().trial_vram_credit_gib is None
    data["gpu_memory"] = []
    assert running().trial_vram_credit_gib is None
    del data["adapter_memory"][0]["DedicatedUsage"]
    assert pc_state.owner_load(data).used_vram_gib is None
    assert running().used_vram_gib is None
    assert running().trial_vram_credit_gib is None


def test_known_video_decode_activity_survives_a_missing_owner_counter():
    load = pc_state.owner_load({
        "processes": [{"IDProcess": 101}, {"IDProcess": 102}],
        "engines": [
            {"Name": "pid_101_adapter_eng_0_engtype_VideoDecode", "UtilizationPercentage": 25},
            {"Name": "pid_102_adapter_eng_0_engtype_VideoDecode"},
        ],
    })
    assert load.video_decode == 25
    assert "video_decode" in load.incomplete


def test_wait_returns_on_first_clear_sample(monkeypatch, clock, capsys):
    high_samples = int(pc_state.SUSTAINED_SECONDS / pc_state.SAMPLE_INTERVAL) + 1
    samples(monkeypatch, *([{"gpu": 90}] * high_samples), {"gpu": 0})
    assert pc_state.main(["--needs", "gpu", "--wait", "--timeout", "20"]) == 0
    assert clock.now == pc_state.SUSTAINED_SECONDS + pc_state.SAMPLE_INTERVAL
    assert "Deferred" in capsys.readouterr().out


def test_development_job_excludes_orphan_and_counts_same_name_owner(monkeypatch):
    name = "Local\\LSS-Owned-test"
    monkeypatch.setattr(strata_process_job, "job_members", lambda observed: [102] if observed == name else [])
    with pc_state.registered_job(name):
        # PID 101 was the exited parent of 102. The owner's Python is 103.
        assert 102 in pc_state.development_pids()
        assert 103 not in pc_state.development_pids()
        data = {"development": pc_state.development_pids(), "processes": [
            {"IDProcess": 102, "Name": "python", "CreatingProcessID": 101, "PercentProcessorTime": 80},
            {"IDProcess": 103, "Name": "python", "PercentProcessorTime": 30},
        ]}
        monkeypatch.setattr(pc_state.os, "cpu_count", lambda: 1)
        assert pc_state.owner_load(data)["cpu"] == 30
    assert 102 not in pc_state.development_pids()


def test_missing_counters_preserve_high_cpu_and_physical_disk(monkeypatch, clock):
    monkeypatch.setattr(pc_state.os, "cpu_count", lambda: 1)
    data = {"processes": [{"IDProcess": 104, "PercentProcessorTime": 90}, {"IDProcess": 105}],
            "disks": [{"Name": "_Total", "DiskReadBytesPersec": 128 * 1024**2}]}
    load = pc_state.owner_load(data)
    assert (load["cpu"], load["disk"]) == (90, 128)
    assert {"cpu", "disk"} <= load.incomplete
    monkeypatch.setattr(pc_state, "sample_load", lambda _: load)
    assert pc_state.check(["cpu", "disk"]) == pc_state.DEFERRED
    assert clock.now == pc_state.SUSTAINED_SECONDS


def test_missing_counter_is_resampled_only_if_it_could_change_decision(monkeypatch, clock):
    partial = pc_state.Load()
    partial["cpu"] = 10
    partial.incomplete.add("cpu")
    samples(monkeypatch, partial, partial)
    assert pc_state.check(["cpu"]) == 0
    assert clock.now == pc_state.SAMPLE_INTERVAL


def test_physical_disk_total_ignores_process_network_io_across_drives():
    mib = 1024**2
    data = {"development": {201}, "processes": [
        {"IDProcess": 201, "IOReadBytesPersec": 128 * mib},
        {"IDProcess": 202, "IOReadBytesPersec": 80 * mib},
    ], "disks": [
        {"Name": "0 C:", "DiskReadBytesPersec": 48 * mib, "DiskWriteBytesPersec": 0},
        {"Name": "1 D:", "DiskReadBytesPersec": 80 * mib, "DiskWriteBytesPersec": 0},
        {"Name": "_Total", "DiskReadBytesPersec": 128 * mib, "DiskWriteBytesPersec": 0},
    ]}
    assert pc_state.owner_load(data)["disk"] == 128
    for row in data["disks"]:
        row["DiskReadBytesPersec"] = 0
    assert pc_state.owner_load(data)["disk"] == 0


def test_physical_disk_subtracts_only_attributed_job_storage_across_drives():
    mib = 1024**2
    before = {"outer": ({10, 11}, (0, 0)), "inner": ({11}, (0, 0)),
              "network": ({20}, (0, 0))}
    after = {"outer": ({10, 11}, (48 * mib, 8 * mib)), "inner": ({11}, (48 * mib, 8 * mib)),
             "network": ({20}, (0, 0))}
    rates = pc_state.storage_rates(before, after, 1)
    assert rates == (48 * mib, 8 * mib)
    disks = [{"Name": "0 C:", "DiskReadBytesPersec": 80 * mib, "DiskWriteBytesPersec": 0},
             {"Name": "1 D:", "DiskReadBytesPersec": 48 * mib, "DiskWriteBytesPersec": 8 * mib},
             {"Name": "_Total", "DiskReadBytesPersec": 128 * mib, "DiskWriteBytesPersec": 8 * mib}]
    assert pc_state.disk_load(disks, rates) == (80, False)


@pytest.mark.skipif(os.name != "nt", reason="Windows storage accounting")
def test_live_nested_job_attributes_physical_storage_once(tmp_path):
    import subprocess
    import sys

    path = tmp_path / "disk-probe.bin"
    script = """
import sys
from scripts.strata_process_job import OwnedProcessJob
job = OwnedProcessJob()
try:
    writer = 'import os,sys; f=open(sys.argv[1],"wb",buffering=0); f.write(bytes(1048576)); os.fsync(f.fileno()); f.close()'
    result = job.start([sys.executable, "-c", writer, sys.argv[1]]).wait(timeout=5)
    print(job.name, flush=True)
    sys.stdin.readline()
    raise SystemExit(result)
finally:
    job.close()
"""
    job = strata_process_job.OwnedProcessJob()
    try:
        child = job.start([sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE, stdin=subprocess.PIPE)
        inner_name = child.stdout.readline().decode().strip()
        assert inner_name.startswith("Local\\LSS-Owned-")
        _, outer_bytes = strata_process_job.inspect_job(job.name, storage=True)
        _, inner_bytes = strata_process_job.inspect_job(inner_name, storage=True)
        assert child.communicate(input=b"done\n", timeout=5)[0] == b""
        assert child.returncode == 0
        assert outer_bytes is not None and outer_bytes[1] >= 1048576
        assert inner_bytes is None
    finally:
        job.close()


@pytest.mark.parametrize("timeout, expected, end", [(20, 0, 17), (14.5, 3, 14.5)])
def test_wait_tracks_a_new_conflicting_resource_and_times_out_during_classification(
        monkeypatch, clock, timeout, expected, end):
    monkeypatch.setattr(pc_state, "sample_load", lambda _: {
        "gpu": 90 if clock.now < 13 else 0,
        "cpu": 90 if 9 <= clock.now < 17 else 0,
    })
    assert pc_state.check(["gpu", "cpu"], wait=True, timeout=timeout) == expected
    assert clock.now == end


def test_wait_stops_at_timeout(monkeypatch, clock, capsys):
    monkeypatch.setattr(pc_state, "sample_load", lambda _timeout: {"gpu": 90})
    assert pc_state.main(["--needs", "gpu", "--wait", "--timeout", "15.5"]) == pc_state.DEFERRED
    assert clock.now == 15.5
    assert "timed out" in capsys.readouterr().out


def test_gpu_launcher_checks_declared_needs_before_acquiring_lease(monkeypatch, tmp_path):
    events = []

    @contextmanager
    def acquire(index, **kwargs):
        assert index == 0
        events.append("acquire")
        try:
            yield
        finally:
            events.append("release")

    def reject(needs, *, report):
        assert needs == ("gpu", "gpu-memory", "cpu", "disk", "memory")
        events.append("defer")
        return pc_state.DEFERRED

    monkeypatch.setattr(gpu_lease, "WindowsMutexLease", lambda: SimpleNamespace(acquire=acquire))
    monkeypatch.setattr(gpu_run, "wait_for_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(gpu_run, "HOLDER", tmp_path / "holder.json")
    monkeypatch.setattr(pc_state, "check", reject)
    marker = tmp_path / "deferred.json"
    args = SimpleNamespace(purpose="test", needs=("cpu", "disk", "memory"), defer_marker=marker)
    assert gpu_run._run_reserved(args, ["unused"], {}) == pc_state.DEFERRED
    assert events == ["defer"]
    assert json.loads(marker.read_text())["reason"].startswith("sustained")
    assert not gpu_run.HOLDER.exists()


def test_whatsnext_includes_load_in_one_line(monkeypatch, capsys):
    monkeypatch.setattr(whatsnext, "storage_report", lambda *args, **kwargs: {})
    monkeypatch.setattr(whatsnext, "snapshot", lambda *args, **kwargs: {})
    monkeypatch.setattr(whatsnext.pc_state, "sample_load", lambda *args: {"gpu": 10})
    monkeypatch.setattr("sys.argv", ["whatsnext.py"])
    whatsnext.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert '"owner_load": "gpu=10.0 %, gpu-memory=UNKNOWN' in lines[0]


def test_gpu_revalidates_after_acquiring_and_waits_outside(monkeypatch):
    events = []

    @contextmanager
    def acquire(*args, **kwargs):
        events.append("acquire")
        try:
            yield
        finally:
            events.append("release")

    readings = iter((0, 0, 0, pc_state.DEFERRED))
    monkeypatch.setattr(gpu_lease, "WindowsMutexLease", lambda: SimpleNamespace(acquire=acquire))
    monkeypatch.setattr(gpu_run, "wait_for_memory", lambda *args, **kwargs: events.append("wait memory"))
    monkeypatch.setattr(pc_state, "check", lambda *args, **kwargs: events.append("check") or next(readings))
    monkeypatch.setattr(gpu_run, "memory_headroom", lambda: (events.append("fresh memory") or float("inf"), float("inf")))
    monkeypatch.setattr(gpu_run, "_run_with_lease", lambda *args: events.append("run") or 0)
    assert gpu_run._run_reserved(SimpleNamespace(purpose="test"), ["unused"], {}) == 0
    # Owner load is checked before the memory wait, and again with the lease held, by the same
    # sustained-load rule.
    assert events == ["check", "wait memory", "acquire", "fresh memory", "check", "run", "release"]
    # The check with the lease held takes one sample and does not wait.
    once = []
    monkeypatch.setattr(pc_state, "check", lambda *args, **kwargs: once.append(kwargs.get("once", False))
                        or events.append("check") or next(readings))
    readings = iter((0, pc_state.DEFERRED))
    # Sustained load found with the lease held defers instead of looping.
    events.clear()
    assert gpu_run._run_reserved(SimpleNamespace(purpose="test"), ["unused"], {}) == pc_state.DEFERRED
    assert events == ["check", "wait memory", "acquire", "fresh memory", "check", "release"]
    assert once == [False, True]


def test_a_single_sample_check_admits_alternating_load(monkeypatch):
    loads = iter([{"gpu": 90.0, "cpu": 0.0}, {"gpu": 0.0, "cpu": 90.0}] * 10)

    def sample(*args):
        load = pc_state.Load()
        load.update({name: 0.0 for name in pc_state.RESOURCES})
        load.update(next(loads))
        return load

    monkeypatch.setattr(pc_state, "sample_load", sample)
    monkeypatch.setattr(pc_state, "saved_observation", lambda: {})
    monkeypatch.setattr(pc_state, "publish_observation", lambda current: None)
    monkeypatch.setattr(pc_state.time, "sleep", lambda seconds: pytest.fail("a single-sample check must not wait"))
    assert pc_state.check(("gpu", "cpu"), report=lambda line: None, once=True) == 0


@pytest.mark.skipif(os.name != "nt", reason="Windows API")
def test_failed_memory_api_is_an_explicit_error(monkeypatch):
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: SimpleNamespace(GlobalMemoryStatusEx=lambda _: 0))
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5)
    with pytest.raises(OSError) as exc:
        gpu_run.wait_for_memory("test")
    assert exc.value.winerror == 5


@pytest.mark.parametrize("defer_at", ["load", "quiet", "lease", "lease_load", "no_match"])
def test_gpu_batch_stops_predecessor_only_after_admission(monkeypatch, tmp_path, defer_at):
    import dev_quiet_mode

    events = []
    held = True
    first_acquire = True
    row = {}

    @contextmanager
    def acquire(*args, **kwargs):
        nonlocal first_acquire
        assert not held, "the predecessor still owns the mutex"
        events.append("lease")
        if first_acquire and defer_at == "lease":
            pc_state.write_state(dev_quiet_mode.POLICY, {"schema": 1, "enabled": True})
        first_acquire = False
        yield

    if defer_at == "quiet":
        pc_state.write_state(dev_quiet_mode.POLICY, {"schema": 1, "enabled": True})
    loads = iter({
        "load": (pc_state.DEFERRED, 0),
        "quiet": (0,),
        "lease": (0,),
        "lease_load": (0,),
        "no_match": (0, pc_state.DEFERRED, 0, 0),
    }[defer_at])
    monkeypatch.setattr(gpu_lease, "WindowsMutexLease", lambda: SimpleNamespace(acquire=acquire))
    monkeypatch.setattr(gpu_run, "wait_for_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(gpu_run, "memory_headroom", lambda: (float("inf"), float("inf")))
    monkeypatch.setattr(gpu_run, "HOLDER", tmp_path / "holder.json")
    monkeypatch.setattr(pc_state, "check", lambda *args, **kwargs: events.append("check") or next(loads))
    monkeypatch.setattr(gpu_run.subprocess, "Popen", lambda *args, **kwargs: events.append("start"))
    monkeypatch.setattr(gpu_run, "_run_capped", lambda *args, **kwargs: 0)

    def stop(patterns):
        nonlocal held
        assert patterns == ["predecessor"]
        held = False
        events.append("stop")
        return [] if defer_at == "no_match" else [101]

    def launch(command, *args, **kwargs):
        return gpu_run.main(command[2:])

    stopped_before_retry = defer_at == "lease"

    def pause(seconds):
        assert seconds == (30 if defer_at in ("quiet", "lease") else pc_state.SAMPLE_INTERVAL)
        assert events == {
            "load": ["check"], "quiet": [], "lease": ["stop", "lease"],
            "no_match": ["check", "stop", "lease", "check"],
        }[defer_at]
        if stopped_before_retry:
            assert row["stopped"] == [101]
        events.append("retry")
        dev_quiet_mode.POLICY.unlink(missing_ok=True)

    import storage_budget
    from contextlib import nullcontext

    monkeypatch.setenv(storage_budget.TOKEN_ENV, "test")
    monkeypatch.setattr(storage_budget, "reserve",
                        lambda *args, **kwargs: nullcontext(SimpleNamespace(child_env=dict)))
    monkeypatch.setattr(batch, "stop_matching", stop)
    # In "load" and "no_match" no predecessor is running, so the step waits for the owner's load;
    # otherwise the running predecessor is replaced without that check.
    running = [] if defer_at in ("load", "no_match") else [101]
    monkeypatch.setattr(batch, "matching_pids", lambda patterns: running)
    monkeypatch.setattr(batch, "run_command", launch)
    monkeypatch.setattr(batch.time, "sleep", pause)
    step = {"name": "gpu", "gpu": True, "stop_first": ["predecessor"]}
    assert batch._run_step(step, ["unused"], tmp_path, tmp_path / "log", 0.3, tmp_path,
                           tmp_path / "receipt.json", {"owner": {}}, row, lambda: None) == 0
    assert events == {
        "load": ["check", "retry", "check", "stop", "lease", "start"],
        "quiet": ["retry", "stop", "lease", "start"],
        "lease": ["stop", "lease", "retry", "lease", "start"],
        "lease_load": ["stop", "lease", "start"],
        "no_match": ["check", "stop", "lease", "check", "retry",
                     "check", "stop", "lease", "check", "start"],
    }[defer_at]
    assert row == ({} if defer_at == "no_match" else {"stopped": [101]})
    assert not list(tmp_path.glob("receipt.*"))


@pytest.mark.parametrize("required, child_code", [(True, 0), (False, 3), (True, 3)])
def test_batch_retries_only_launcher_deferral_and_reports_pending(monkeypatch, tmp_path, required, child_code):
    import sys

    class Lock:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    import codex_focus
    import storage_tiers
    monkeypatch.setattr(codex_focus, "admit", lambda *args: None)
    monkeypatch.setattr(storage_tiers, "Lock", Lock)
    monkeypatch.setattr(whatsnext.process_state, "observe", lambda _: "RUNNING")

    queue = tmp_path / "q.json"
    queue.write_text(json.dumps({"done": "DONE", "steps": [
        {"name": "infer", "cmd": [sys.executable, "-c", "pass"], "gpu": True, "required": required,
         "needs": "cpu,disk"},
        {"name": "next", "cmd": [sys.executable, "-c", "pass"]},
    ]}))
    calls = []

    def run_command(command, cwd, log, duty, **kwargs):
        if "--defer-marker" not in command:
            assert duty == 0.3
            calls.append("next")
            return 0
        assert duty == 1.0
        calls.append("infer")
        assert whatsnext.deferred_batches() == []
        assert command[command.index("--needs") + 1] == "cpu,disk"
        if calls == ["infer"]:
            marker = command[command.index("--defer-marker") + 1]
            gpu_run._deferred(SimpleNamespace(defer_marker=type(queue)(marker)), "test contention")
            return pc_state.DEFERRED
        return child_code

    def pause(seconds):
        assert not (tmp_path / "DONE").exists()
        assert whatsnext.deferred_batches() == [
            {"receipt": str(tmp_path / "q.receipt.json"), "step": "infer", "reason": "test contention"}]

    monkeypatch.setattr(batch, "run_command", run_command)
    monkeypatch.setattr(batch.time, "sleep", pause)
    failed = required and child_code != 0
    assert batch.run_queue(queue) == int(failed)
    assert calls == (["infer", "infer"] if failed else ["infer", "infer", "next"])
    receipt = json.loads((tmp_path / "q.receipt.json").read_text())
    assert receipt["status"] == ("failed infer rc=3" if failed else "ok")
    assert receipt["steps"][0]["rc"] == child_code
    assert (tmp_path / "DONE").is_file()
    assert whatsnext.deferred_batches() == []


def test_shared_cpu_policy_clamps_launcher_flags_and_parallelism(monkeypatch):
    monkeypatch.setattr(dev_launch.os, "cpu_count", lambda: 9)
    assert dev_launch.parallel_limit() == 4
    if os.name == "nt":
        import subprocess
        assert dev_launch.creation_flags() == subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    cargo, environment = dev_launch.prepare(["cargo.exe", "build", "--jobs", "9"], {"CARGO_BUILD_JOBS": "20"})
    assert cargo[-2:] == ["--jobs", "4"]
    assert environment["CARGO_BUILD_JOBS"] == "4"
    pytest_cmd, environment = dev_launch.prepare(
        ["python.exe", "-m", "pytest", "-n", "auto"], {"PYTEST_ADDOPTS": "-n8 -q"})
    assert pytest_cmd[-2:] == ["-n", "4"]
    assert environment["PYTEST_ADDOPTS"] == "-n4 -q"
    assert dev_launch.prepare(["pytest", "-n2"], {})[0][-1] == "-n2"
    assert dev_launch.prepare(["pytest", "-n", "auto"], {"PYTEST_XDIST_AUTO_NUM_WORKERS": "1"})[0][-1] == "1"


def test_cpu_policy_can_uncap_only_on_a_known_clear_reading(monkeypatch):
    monkeypatch.setattr(dev_launch, "CPU", dev_launch.CpuPolicy(uncap_when_clear=True))
    monkeypatch.setattr(dev_launch.os, "cpu_count", lambda: 8)
    for sample, expected in [({"cpu": None}, 4), ({"cpu": 90}, 4), ({"cpu": 0}, None)]:
        monkeypatch.setattr(pc_state, "observe_load", lambda: sample)
        assert dev_launch.parallel_limit() == expected

def test_non_wait_passes_after_overlapping_short_spikes(monkeypatch, clock):
    monkeypatch.setattr(pc_state, "sample_load", lambda _: {
        "gpu": 90 if clock.now < 11 else 0,
        "cpu": 90 if 10 <= clock.now < 16 else 0,
    })
    assert pc_state.check(["gpu", "cpu"]) == 0
    assert clock.now == 16


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
def test_live_job_attribution_survives_parent_exit():
    import subprocess
    import sys

    job = strata_process_job.OwnedProcessJob()
    try:
        with pc_state.registered_job(job.name):
            child = job.start([sys.executable, "-c", (
                "import subprocess,sys; "
                "worker=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'],"
                "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); print(worker.pid)"
            )], stdout=subprocess.PIPE)
            output, _ = child.communicate(timeout=5)
            assert child.returncode == 0
            members = pc_state.development_pids()
            assert int(output) in members
            assert child.pid not in members
    finally:
        job.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
@pytest.mark.parametrize("scenario", ["worker-exit", "watch-timeout", "watch-start-failure"])
def test_in_process_gpu_job_attributes_child_after_launcher_exits(tmp_path, monkeypatch, scenario):
    import _winapi
    import subprocess
    import sys

    monkeypatch.setenv(strata_process_job.WATCH_TIMEOUT_ENV, "3" if scenario == "watch-timeout" else "15")
    pid_file = tmp_path / "pid"
    stop_file = tmp_path / "stop"
    script = tmp_path / "launch.py"
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import os, sys, time\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "for _ in range(150):\n"
        "    if Path(sys.argv[2]).exists():\n        break\n"
        "    time.sleep(0.1)\n", encoding="utf-8")
    script.write_text(
        "import subprocess, sys, time\nfrom pathlib import Path\n"
        "with open(sys.argv[2] + '.log', 'w') as log:\n"
        "    child = subprocess.Popen([sys.executable, *sys.argv[1:]], "
        "creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL, stdout=log, stderr=log)\n"
        "for _ in range(50):\n"
        "    if Path(sys.argv[2]).exists():\n        break\n"
        "    if child.poll() is not None:\n        raise RuntimeError(Path(sys.argv[2] + '.log').read_text())\n"
        "    time.sleep(0.1)\n", encoding="utf-8")
    driver = tmp_path / "driver.py"
    driver.write_text(
        f"import sys\nsys.path.insert(0, {str(gpu_run.ROOT)!r})\n"
        f"holder = {str(tmp_path / 'holder')!r}\nstate = {str(tmp_path / 'pc-load')!r}\n"
        f"scenario = {scenario!r}\n"
        + """
from pathlib import Path
from scripts import gpu_run, pc_state, strata_process_job

start_watcher = strata_process_job._start_job_watcher
def report_watcher(*args):
    watcher = start_watcher(*args)
    print(watcher.pid, flush=True)
    return watcher

strata_process_job._start_job_watcher = report_watcher
if scenario == "watch-start-failure":
    strata_process_job.__file__ = str(Path(state) / "missing-watcher.py")
gpu_run.HOLDER = Path(holder)
pc_state.state_directory = lambda: Path(state)
gpu_run._check_quiet_mode = lambda args: None
gpu_run._run_reserved = gpu_run._run_with_lease
gpu_run.__file__ = __file__
sys.exit(gpu_run.main())
""", encoding="utf-8")
    watcher_handle = worker_handle = None
    try:
        root = subprocess.run([sys.executable, str(driver), "--purpose", "test", "--in-process", "--",
                               sys.executable, str(script), str(worker), str(pid_file), str(stop_file)],
                              capture_output=True, text=True, timeout=10,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        if scenario == "watch-start-failure":
            assert root.returncode != 0
            assert "Job watcher did not open" in root.stderr
            assert not pid_file.exists()
            assert list((tmp_path / "pc-load").glob("job-*.json")) == []
            return
        assert root.returncode == 0, root.stderr
        watcher_pid = int(root.stdout)
        worker_pid = int(pid_file.read_text())
        watcher_handle = _winapi.OpenProcess(0x100000, False, watcher_pid)  # SYNCHRONIZE
        worker_handle = _winapi.OpenProcess(0x100000, False, worker_pid)
        monkeypatch.setattr(pc_state, "state_directory", lambda: tmp_path / "pc-load")
        assert {worker_pid, watcher_pid} <= pc_state.development_pids()
        if scenario == "watch-timeout":
            assert _winapi.WaitForSingleObject(watcher_handle, 5000) == _winapi.WAIT_OBJECT_0
            assert _winapi.WaitForSingleObject(worker_handle, 0) == _winapi.WAIT_TIMEOUT
    finally:
        stop_file.touch()
        try:
            if worker_handle is not None:
                assert _winapi.WaitForSingleObject(worker_handle, 5000) == _winapi.WAIT_OBJECT_0
            if watcher_handle is not None:
                assert _winapi.WaitForSingleObject(watcher_handle, 5000) == _winapi.WAIT_OBJECT_0
                assert list(pc_state.registered_jobs()) == []
        finally:
            for handle in (worker_handle, watcher_handle):
                if handle is not None:
                    _winapi.CloseHandle(handle)


def test_registered_process_uses_creation_identity_and_child_age(monkeypatch):
    from scripts import process_state

    readings = [{"IDProcess": 801, "ElapsedTime": 10},
                {"IDProcess": 802, "CreatingProcessID": 801, "ElapsedTime": 2},
                {"IDProcess": 803, "CreatingProcessID": 801, "ElapsedTime": 30}]
    identity = {"pid": 801, "created": "test"}
    monkeypatch.setattr(process_state, "identity", lambda: identity)
    monkeypatch.setattr(process_state, "observe", lambda value: "RUNNING" if value == identity else "REPLACED")
    with pc_state.registered_process():
        assert pc_state.development_pids(readings) & {801, 802, 803} == {801, 802}
        monkeypatch.setattr(process_state, "observe", lambda _: "REPLACED")
        assert pc_state.development_pids(readings).isdisjoint({801, 802, 803})

def test_storage_query_ignores_jobs_without_enabled_accounting(monkeypatch):
    calls = []

    def inspect(name, *, storage):
        calls.append((name, storage))
        return [11], (2, 5)

    monkeypatch.setattr(strata_process_job, "inspect_job", inspect)
    with pc_state.registered_job("outer", storage=True), pc_state.registered_job("inner"):
        assert pc_state.job_storage() == {"outer": ({11}, (2, 5))}
    assert calls == [("outer", True)]


def test_gpu_step_stops_its_predecessor_before_waiting_for_memory(monkeypatch, tmp_path):
    events = []

    @contextmanager
    def acquire(*args, **kwargs):
        yield

    import scripts.batch as batch_module
    request = tmp_path / "stop.json"
    pc_state.write_state(request, {"patterns": ["predecessor"]})
    monkeypatch.setattr(gpu_lease, "WindowsMutexLease", lambda: SimpleNamespace(acquire=acquire))
    monkeypatch.setattr(gpu_run, "wait_for_memory", lambda *args, **kwargs: events.append("wait memory"))
    monkeypatch.setattr(pc_state, "check", lambda *args, **kwargs: events.append("check") or 0)
    monkeypatch.setattr(batch_module, "stop_matching", lambda patterns: events.append("stop") or [101])
    monkeypatch.setattr(gpu_run, "memory_headroom", lambda: (float("inf"), float("inf")))
    monkeypatch.setattr(gpu_run, "_run_with_lease", lambda *args: events.append("run") or 0)
    args = SimpleNamespace(purpose="test", stop_request=request)
    assert gpu_run._run_reserved(args, ["unused"], {}) == 0
    assert events == ["check", "stop", "wait memory", "run"]


def test_a_batch_gpu_step_leaves_the_memory_wait_to_gpu_run(monkeypatch, tmp_path):
    import storage_budget
    from contextlib import nullcontext

    import gpu_run as plain_gpu_run  # batch imports it by this name

    waited = []
    monkeypatch.setenv(storage_budget.TOKEN_ENV, "test")
    monkeypatch.setattr(storage_budget, "command", lambda command, **kwargs: command)
    monkeypatch.setattr(plain_gpu_run, "wait_for_memory", lambda *args, **kwargs: waited.append(True))
    monkeypatch.setattr(storage_budget, "owned_child", lambda *args, **kwargs: nullcontext(SimpleNamespace(pid=1)))
    monkeypatch.setattr(plain_gpu_run, "_run_capped", lambda *args: 0)
    for wait_memory in (False, True):
        waited.clear()
        assert batch.run_command(["python", "-c", "pass"], tmp_path, tmp_path / "log.txt", 1.0,
                                 wait_memory=wait_memory) == 0
        assert waited == ([True] if wait_memory else [])



def test_gpu_batch_stops_predecessor_before_reserving_storage(monkeypatch, tmp_path):
    events = []
    running = [101]
    monkeypatch.setattr(pc_state, "check", lambda *args, **kwargs: events.append("check") or 0)
    monkeypatch.setattr(batch, "matching_pids", lambda patterns: running)
    monkeypatch.setattr(batch, "stop_matching", lambda patterns: events.append("stop") or [101])
    # The outer storage reservation happens inside run_command; the predecessor's reservation is gone by then.
    monkeypatch.setattr(batch, "run_command", lambda *args, **kwargs: events.append("reserve and run") or 0)
    row = {}
    step = {"name": "gpu", "gpu": True, "stop_first": ["predecessor"], "storage_gb": 10}
    assert batch._run_step(step, ["unused"], tmp_path, tmp_path / "log", 0.3, tmp_path,
                           tmp_path / "receipt.json", {"owner": {}}, row, lambda: None) == 0
    # A running predecessor is replaced without an owner-load check: its own load (registered or not,
    # GPU or disk) must not keep its successor waiting.
    assert events == ["stop", "reserve and run"]
    assert row == {"stopped": [101]}
    # With nothing to replace, the step waits for the owner's load first.
    events.clear()
    running.clear()
    row.clear()
    assert batch._run_step(step, ["unused"], tmp_path, tmp_path / "log", 0.3, tmp_path,
                           tmp_path / "receipt.json", {"owner": {}}, row, lambda: None) == 0
    assert events == ["check", "stop", "reserve and run"]


def test_validation_that_cannot_wait_ignores_owner_load_but_not_quiet_mode(monkeypatch):
    events = []

    @contextmanager
    def acquire(*args, **kwargs):
        yield

    monkeypatch.setattr(gpu_lease, "WindowsMutexLease", lambda: SimpleNamespace(acquire=acquire))
    monkeypatch.setattr(gpu_run, "wait_for_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(gpu_run, "memory_headroom", lambda: (float("inf"), float("inf")))
    monkeypatch.setattr(pc_state, "check", lambda *args, **kwargs: events.append("check") or pc_state.DEFERRED)
    monkeypatch.setattr(gpu_run, "_run_with_lease", lambda *args: events.append("run") or 0)
    args = SimpleNamespace(purpose="validation", ignore_owner_load=True)
    assert gpu_run._run_reserved(args, ["unused"], {}) == 0
    assert events == ["run"]
    monkeypatch.setattr(gpu_run, "_check_quiet_mode", lambda *args, **kwargs: pc_state.DEFERRED)
    assert gpu_run._run_reserved(args, ["unused"], {}) == pc_state.DEFERRED


def test_a_plain_gpu_run_child_counts_as_development(monkeypatch, tmp_path):
    import sys
    registered = []

    @contextmanager
    def register():
        registered.append("in")
        yield
        registered.append("out")

    monkeypatch.setattr(gpu_run, "HOLDER", tmp_path / "holder.json")
    monkeypatch.setattr(pc_state, "registered_process", register)
    monkeypatch.setattr(gpu_run.subprocess, "Popen", lambda *args, **kwargs: registered.append("start"))
    monkeypatch.setattr(gpu_run, "_run_capped", lambda *args, **kwargs: 0)
    args = SimpleNamespace(purpose="plain", in_process=False, owned_job=False, duty=0.25, period=1.0,
                           normal_priority=False, cap_receipt=None)
    assert gpu_run._run_with_lease(args, [sys.executable, "-c", "pass"], {}) == 0
    assert registered == ["in", "start", "out"]


def test_processes_sharing_a_name_keep_their_own_counters():
    rows = pc_state.instance_rows({
        "IDProcess": [("python", 10), ("python", 11), ("game", 12)],
        "PercentProcessorTime": [("python", 1.0), ("python", 90.0), ("game", None)],
    })
    assert rows == [{"Name": "python", "IDProcess": 10, "PercentProcessorTime": 1.0},
                    {"Name": "python", "IDProcess": 11, "PercentProcessorTime": 90.0},
                    {"Name": "game", "IDProcess": 12}]


def test_shared_dedicated_memory_is_capped_at_the_adapter_usage():
    gib = 1024 ** 3
    rows = [{"Name": "pid_10_luid_a_phys_0", "DedicatedUsage": 4 * gib},
            {"Name": "pid_11_luid_a_phys_0", "DedicatedUsage": 4 * gib}]
    adapters = [{"Name": "luid_a_phys_0", "DedicatedUsage": 3 * gib}]
    # Two owner processes report the same 4 GiB shared allocation; the adapter holds only 3 GiB.
    assert pc_state.gpu_load(rows, {10: {}, 11: {}}, memory=True, adapters=adapters) == (3.0, False)
    # Without the adapter reading the per-process total is only an upper bound: unknown, incomplete.
    assert pc_state.gpu_load(rows, {10: {}, 11: {}}, memory=True) == (None, True)
    # Development's own dedicated memory on the adapter is not the owner's.
    shared = [{"Name": "pid_10_luid_a_phys_0", "DedicatedUsage": 4.25 * gib},
              {"Name": "pid_11_luid_a_phys_0", "DedicatedUsage": 4.25 * gib},
              {"Name": "pid_20_luid_a_phys_0", "DedicatedUsage": 7.75 * gib}]
    adapter = [{"Name": "luid_a_phys_0", "DedicatedUsage": 12 * gib}]
    assert pc_state.gpu_load(shared, {10: {}, 11: {}}, memory=True, adapters=adapter) == (4.25, False)
    # An unreadable development row leaves the owner's share unknown as well.
    unread = [*shared[:2], {"Name": "pid_20_luid_a_phys_0"}]
    assert pc_state.gpu_load(unread, {10: {}, 11: {}}, memory=True, adapters=adapter) == (None, True)


def test_an_unknown_gpu_memory_reading_does_not_defer(monkeypatch):
    gib = 1024 ** 3
    readings = []

    def sample(*args, **kwargs):
        load = pc_state.Load()
        load.update({"gpu": 0.0, "gpu-memory": None})
        load.incomplete = {"gpu-memory"}
        readings.append(load)
        return load

    monkeypatch.setattr(pc_state, "sample_load", sample)
    monkeypatch.setattr(pc_state, "saved_observation", lambda: {})
    monkeypatch.setattr(pc_state, "publish_observation", lambda current: None)
    assert pc_state.check(pc_state.GPU_NEEDS, report=lambda line: None) == 0
