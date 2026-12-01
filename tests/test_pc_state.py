from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts import gpu_run, pc_state, whatsnext
from workers.separation.an_separation import gpu_lease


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
    samples(monkeypatch, {"gpu": 90}, {"gpu": 95}, {"gpu": 0})
    assert pc_state.main(["--needs", "gpu"]) == 0
    assert clock.now == 2 * pc_state.SAMPLE_INTERVAL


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
        "processes": [
            process(101, 4, "CoDeX#1", 360, 8 * gib, 8 * reads),
            process(102, 101, "worker", 180, 2 * gib, 4 * reads),
            process(103, 102, "helper", 100, gib, 2 * reads),
            process(104, 4, "game", 80, 2 * gib, reads),
            process(105, 4, "player", 20, gib, 0),
        ],
        "engines": [
            {"Name": f"pid_{pid}_adapter_eng_{engine}", "UtilizationPercentage": value}
            for pid, engine, value in [(103, 0, 95), (104, 0, 40), (105, 0, 5), (104, 1, 20)]
        ],
        "gpu_memory": [
            {"Name": f"pid_{pid}_adapter", "DedicatedUsage": ram, "SharedUsage": 0}
            for pid, ram in [(102, 8 * gib), (104, 2 * gib), (105, gib)]
        ],
        "system": [{"TotalVisibleMemorySize": 16 * gib // 1024}],
        "disks": [{"Name": "_Total", "DiskReadBytesPersec": 15 * reads, "DiskWriteBytesPersec": 0}],
    }
    assert pc_state.owner_load(data) == {
        "gpu": 45, "gpu-memory": 3, "cpu": 25, "memory": 18.75, "disk": 32,
    }
    data["gpu_memory"][1]["DedicatedUsage"] = None
    assert pc_state.owner_load(data)["gpu-memory"] is None
    assert pc_state.owner_load(data)["gpu"] == 45
    data["processes"] = data["processes"][:3]
    assert pc_state.owner_load(data) == dict.fromkeys(pc_state.RESOURCES, 0)
    data["engines"] = None
    assert pc_state.owner_load(data)["gpu"] is None


def test_wait_returns_on_first_clear_sample(monkeypatch, clock, capsys):
    high_samples = int(pc_state.SUSTAINED_SECONDS / pc_state.SAMPLE_INTERVAL) + 1
    samples(monkeypatch, *([{"gpu": 90}] * high_samples), {"gpu": 0})
    assert pc_state.main(["--needs", "gpu", "--wait", "--timeout", "20"]) == 0
    assert clock.now == pc_state.SUSTAINED_SECONDS + pc_state.SAMPLE_INTERVAL
    assert "Deferred" in capsys.readouterr().out


def test_reused_parent_pid_does_not_exclude_older_owner_process():
    processes = [
        dict(IDProcess=101, CreatingProcessID=4, Name="cargo", ElapsedTime=1),
        dict(IDProcess=102, CreatingProcessID=101, Name="player", ElapsedTime=30),
    ]
    excluded = pc_state.development_pids(processes)
    assert 101 in excluded
    assert 102 not in excluded


def test_wait_stops_at_timeout(monkeypatch, clock, capsys):
    monkeypatch.setattr(pc_state, "sample_load", lambda _timeout: {"gpu": 90})
    assert pc_state.main(["--needs", "gpu", "--wait", "--timeout", "7.5"]) == pc_state.DEFERRED
    assert clock.now == 7.5
    assert "timed out" in capsys.readouterr().out


def test_gpu_launcher_releases_lease_without_starting_when_deferred(monkeypatch, tmp_path):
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
        assert needs == ("gpu", "gpu-memory")
        events.append("defer")
        return pc_state.DEFERRED

    monkeypatch.setattr(gpu_lease, "WindowsMutexLease", lambda: SimpleNamespace(acquire=acquire))
    monkeypatch.setattr(gpu_run, "wait_for_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(gpu_run, "HOLDER", tmp_path / "holder.json")
    monkeypatch.setattr(pc_state, "check", reject)
    assert gpu_run._run_reserved(SimpleNamespace(purpose="test"), ["unused"], {}) == pc_state.DEFERRED
    assert events == ["acquire", "defer", "release"]
    assert not gpu_run.HOLDER.exists()


def test_whatsnext_includes_load_in_one_line(monkeypatch, capsys):
    monkeypatch.setattr(whatsnext, "space", lambda: ({}, []))
    monkeypatch.setattr(whatsnext, "snapshot", lambda *args, **kwargs: {})
    monkeypatch.setattr(whatsnext, "inventory", lambda: [])
    monkeypatch.setattr(whatsnext.pc_state, "sample_load", lambda: {"gpu": 10})
    monkeypatch.setattr("sys.argv", ["whatsnext.py"])
    whatsnext.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert '"owner_load": "gpu=10.0 %, gpu-memory=UNKNOWN' in lines[0]
