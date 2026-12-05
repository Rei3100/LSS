from contextlib import contextmanager, nullcontext
from datetime import datetime
from io import BytesIO
import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import indent
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError
from urllib.parse import quote, quote_plus

import pytest

from scripts import idle_local_ai as subject
from scripts import local_llm, pc_state, strata_ledger


class FakeLease:
    def __init__(self, events, *, busy=False):
        self.events = events
        self.busy = busy

    @contextmanager
    def acquire(self, device, *, on_wait, checkpoint):
        assert device == 0
        checkpoint()
        if self.busy:
            on_wait()
        self.events.append("acquire")
        try:
            yield
        finally:
            self.events.append("release")


def job(kind="test-draft", engine="strata"):
    return {"id": "a-trial", "kind": kind, "engine": engine, "model": "test-model",
            "input": {"prompt": "Create one file"}, "outputs": ["draft.txt"], "check": {"argv": ["check"]}}


@pytest.fixture
def queue(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.json"
    subject.json_write(seeds, [])
    monkeypatch.setattr(subject, "SEEDS", seeds)
    return subject.Queue(tmp_path)


def runner(queue, *, events, idle=300, busy=False, model=None, check=None, read_input=None, presence=None):
    if presence is None:
        presence = subject.PresenceMonitor(lambda: False, lambda **_: light_reading())
    return subject.Runner(queue, queue.path.parent / "ledger.jsonl",
                          read_input=read_input or (lambda: subject.InputReading(1, idle)),
                          lease=FakeLease(events, busy=busy), model=model, check=check, admit=lambda: None,
                          presence=presence)


def light_reading():
    load = pc_state.Load()
    load.update(dict.fromkeys(pc_state.RESOURCES, 0))
    load.video_decode = load.gpu_3d = 0
    load.total_memory_bytes = 31 * pc_state.GIB
    load.total_vram_gib = 16
    load.used_vram_gib = 0
    load.adapter_vram_bytes = {"adapter": 0}
    return load


@pytest.mark.parametrize(("idle", "seconds", "fullscreen", "signal", "expected"), [
    (None, 12, False, None, None),
    (300, 0, False, "cpu", subject.AWAY),
    (300, 0, True, None, None),
    (300, 0, False, "video_decode", None),
    (300, 0, False, "gpu_3d", None),
    (299.9, 11.99, False, None, None),
    (299.9, 12, False, None, subject.PRESENT_LIGHT),
    (0, 12, True, None, None),
    (0, 12, None, None, None),
    (0, 12, False, "cpu", None),
    (0, 12, False, "disk", None),
    (0, 12, False, "incomplete", None),
    (0, 12, False, "video_decode", None),
    (0, 12, False, "gpu_3d", None),
])
def test_choose_mode(idle, seconds, fullscreen, signal, expected):
    load = light_reading()
    if signal in pc_state.RESOURCES:
        load[signal] = pc_state.RESOURCES[signal].threshold
    elif signal == "incomplete":
        load.incomplete.add("memory")
    elif signal == "video_decode":
        load.video_decode = subject.VIDEO_DECODE_PERCENT
    elif signal == "gpu_3d":
        load.gpu_3d = subject.GPU_3D_PERCENT
    assert subject.choose_mode(idle, 300, load, fullscreen, seconds) == expected


@pytest.fixture
def quiet_presence(monkeypatch):
    desktop = SimpleNamespace(now=0, fullscreen=False, load=light_reading())
    monkeypatch.setattr(subject.time, "monotonic", lambda: desktop.now)
    presence = subject.PresenceMonitor(lambda: desktop.fullscreen, lambda **_: desktop.load)
    for desktop.now in range(int(pc_state.SUSTAINED_SECONDS) + 1):
        presence.observe()
    return desktop, presence


def test_presence_requires_fresh_continuous_readings(quiet_presence):
    desktop, presence = quiet_presence
    assert presence.mode(0, 300) == subject.PRESENT_LIGHT
    desktop.now += pc_state.MAX_SAMPLE_GAP + 1
    presence.observe()
    assert presence.mode(0, 300) is None
    desktop.fullscreen = True
    presence.observe()
    assert presence.light_since is None


@pytest.fixture
def local_models(monkeypatch):
    models = {
        subject.LIGHT_MODEL: SimpleNamespace(ram_gb=5.6, vram_gib=6),
        "test-model": SimpleNamespace(ram_gb=7, vram_gib=7),
        "gpt-oss-20b": SimpleNamespace(ram_gb=13, vram_gib=11),
    }
    monkeypatch.setattr(local_llm, "load_registry", lambda: models)
    monkeypatch.setattr(local_llm, "availability", lambda _: "ok")
    return models


def test_present_light_prefers_ornith_only_where_allocated(local_models, monkeypatch):
    load = light_reading()
    load.total_vram_gib = 12
    trial = job("review", "llama.cpp")
    chosen, budget = subject.fitting_model(trial, load, prefer_light=True)
    assert chosen == dict(trial, model=subject.LIGHT_MODEL)
    assert budget is local_models[subject.LIGHT_MODEL]
    assert subject.fitting_model(trial, load, prefer_light=False) == (trial, local_models["test-model"])
    for trial in (job("function-draft"), dict(job(), max_tokens=4097), job("research", "dsh"),
                  dict(job("function-draft", "llama.cpp"), model="gpt-oss-20b")):
        assert subject.fitting_model(trial, load, prefer_light=True) == (trial, None)
    trial = job("review", "llama.cpp")
    monkeypatch.setattr(local_llm, "availability", lambda model: "missing" if model is budget else "ok")
    assert subject.fitting_model(trial, load, prefer_light=True) == (trial, local_models["test-model"])


@pytest.mark.parametrize("resource", ["memory", "other-job-vram"])
def test_present_light_defers_when_model_would_exceed_limits(queue, quiet_presence, local_models, resource):
    desktop, presence = quiet_presence
    if resource == "other-job-vram":
        desktop.load["gpu-memory"] = 3.5
        desktop.load.used_vram_gib = 11.5
    else:
        desktop.load["memory"] = 60
    queue.add(job())
    run = runner(queue, events=[], idle=1, presence=presence, model=lambda *_: pytest.fail("model started"))
    assert run.run_job(queue.jobs()[0]) == "deferred"
    assert not queue.records()


@pytest.mark.parametrize("idle", [0, 300], ids=["present-light", "away"])
@pytest.mark.parametrize("when", ["admission", "checkpoint"])
@pytest.mark.parametrize("failure", ["fullscreen", "video_decode", "gpu_3d", "incomplete-decode",
                                     "incomplete-3d", "total_vram_gib", "used_vram_gib", "trial_vram_credit_gib"])
def test_unknown_signals_block_admission_and_interrupt_trials(
        queue, quiet_presence, local_models, idle, when, failure):
    desktop, presence = quiet_presence

    def lose_reading():
        desktop.now += 1
        if failure == "fullscreen":
            desktop.fullscreen = None
        elif failure.startswith("incomplete-"):
            desktop.load.incomplete.add("video_decode" if failure == "incomplete-decode" else "gpu_3d")
        else:
            setattr(desktop.load, failure, None)

    def model(work, checkpoint):
        assert when == "checkpoint", "worker started with an unknown signal"
        lose_reading()
        checkpoint()
        pytest.fail("worker continued with an unknown signal")

    queue.add(job())
    trial, = queue.jobs()
    if when == "admission":
        lose_reading()
    run = runner(queue, events=[], idle=idle, presence=presence, model=model)
    assert run.run_job(trial) == ("active" if when == "admission" else "requeued")
    assert queue.jobs() == [trial]
    assert [record["status"] for record in queue.records()] == ([] if when == "admission" else ["REQUEUED"])


@pytest.mark.parametrize(("capacity", "owner_vram", "used_vram", "fits"), [
    (16, 3.5, 3.5, True),
    (16, 3.5, 11.5, False),
    (16, 8, 8, False),
    (9, 1, 1, True),
    (9, 1, 1.01, False),
    (None, 1, 1, False),
    (16, 1, None, False),
])
def test_model_fits_vram_limit_and_reserve(local_models, capacity, owner_vram, used_vram, fits):
    load = light_reading()
    load.total_vram_gib = capacity
    load.used_vram_gib = used_vram
    load["gpu-memory"] = owner_vram
    assert subject.model_fits(local_models[subject.LIGHT_MODEL], load) is fits


@pytest.mark.parametrize("signal", [
    "typing", "cpu", "fullscreen", "video_decode", "gpu_3d", "memory", "gpu-memory", "unknown",
])
def test_present_light_job_checks_contention_but_ignores_typing(
        queue, quiet_presence, local_models, signal, capsys):
    desktop, presence = quiet_presence
    desktop.load.total_vram_gib = 12
    reading = subject.InputReading(1, 0)

    def model(work, checkpoint):
        nonlocal reading
        picked = subject.json_read(work / "job.json")
        assert (picked["engine"], picked["model"]) == ("llama.cpp", subject.LIGHT_MODEL)
        desktop.now += 1
        reading = subject.InputReading(2, 0)
        if signal == "fullscreen":
            desktop.fullscreen = True
        elif signal == "video_decode":
            desktop.load.video_decode = subject.VIDEO_DECODE_PERCENT
        elif signal == "gpu_3d":
            desktop.load.gpu_3d = subject.GPU_3D_PERCENT
        elif signal == "cpu":
            desktop.load[signal] = 45
        elif signal == "memory":
            desktop.load[signal] = 60
        elif signal == "gpu-memory":
            desktop.load[signal] = desktop.load.used_vram_gib = 4.25
        elif signal == "unknown":
            desktop.load.incomplete.add("gpu")
        return draft(work, checkpoint)

    queue.add(job())
    trial, = queue.jobs()
    run = runner(queue, events=[], read_input=lambda: reading, presence=presence, model=model, check=passing_check)
    status = "PASS" if signal == "typing" else "requeued"
    assert run.run_job(trial) == status
    record, = queue.records()
    assert record["mode"] == subject.PRESENT_LIGHT
    assert record["mode_seconds"] == {subject.PRESENT_LIGHT: 1}
    assert record["status"] == ("PASS" if signal == "typing" else "REQUEUED")
    assert queue.jobs() == ([] if signal == "typing" else [trial])
    row, = strata_ledger._rows(run.ledger)
    assert row["mode"] == record["mode"] and row["mode_seconds"] == record["mode_seconds"]
    subject.report(queue, run.ledger)
    expected = int(signal != "typing")
    assert f"present-light: 1 attempts started, {expected} requeued, 1.0 s run" in capsys.readouterr().out


@pytest.mark.skipif(os.name != "nt", reason="Windows load sampling")
@pytest.mark.parametrize(("gpu_user", "status"), [
    ("trial", "PASS"), ("owner", "requeued"), ("other-job", "deferred"), ("shared", "requeued"),
    ("shared-outside-away", "requeued"), ("shared-outside-present", "requeued"),
])
def test_present_light_attributes_gpu_load_to_the_registered_job(
        queue, quiet_presence, local_models, monkeypatch, tmp_path, gpu_user, status):
    from scripts import strata_process_job

    desktop, presence = quiet_presence
    worker, server, browser, other_server, owner_server = range(10101, 10106)
    gib = pc_state.GIB
    members = {"Local\\LSS-Owned-existing": {other_server}}
    trial_job = "Local\\LSS-Owned-trial"
    active = None
    starts_away = gpu_user in ("shared", "shared-outside-away")
    shares_outside = gpu_user.startswith("shared-outside")
    reading = subject.InputReading(1, 300 if starts_away else 0)
    sampled = []

    def counters(_window):
        gpu = {browser: (0, 3),
               other_server: (90, 8 if gpu_user == "other-job" else 3)}
        adapter_usage = None
        if active is not None:
            gpu[worker] = (20, 1) if active == server else (0, 0)
            gpu[active] = (95, 7)
        if gpu_user == "shared":
            # 9 GiB outside the trial, even though only the browser's 3 GiB row is visible.
            # Both trial processes report the same 6 GiB allocation once the model runs.
            del gpu[other_server]
            adapter_usage = 9 if active is None else 15
            if active is not None:
                gpu[worker] = gpu[server] = (20, 6)
        if shares_outside:
            # The other Job reports 5 GiB of its own and shares 1 GiB with the trial
            # after launch. The server reports 6 GiB of its own plus the shared GiB.
            gpu[other_server] = (90, 5 if active is None else 6)
            adapter_usage = 8 if active is None else 15
            if active is not None:
                gpu[worker], gpu[server] = (0, 0), (20, 7)
        if adapter_usage is None:
            adapter_usage = sum(vram for _, vram in gpu.values())
        sampled.append(active)
        return {
            "processes": [{"IDProcess": pid,
                           "Name": "llama-server" if pid in (server, other_server, owner_server) else "python",
                           "PercentProcessorTime": 0, "WorkingSetPrivate": 0} for pid in gpu],
            "engines": [{"Name": f"pid_{pid}_adapter_eng_0_engtype_3D", "UtilizationPercentage": values[0]}
                        for pid, values in gpu.items()],
            "gpu_memory": [{"Name": f"pid_{pid}_adapter", "DedicatedUsage": values[1] * gib}
                           for pid, values in gpu.items()],
            "adapter_memory": [{"Name": "adapter", "DedicatedUsage": adapter_usage * gib}],
            "system": [{"TotalVisibleMemorySize": 31 * gib // 1024, "TotalDedicatedVideoMemory": 16 * gib}],
            "disks": [{"Name": "_Total", "DiskReadBytesPersec": 0, "DiskWriteBytesPersec": 0}],
        }

    class TrialTree:
        name = storage_job = trial_job

        def start(self, *_args, **_kwargs):
            members[self.name] = {worker, server}
            return SimpleNamespace(wait=lambda **_: 0)

        def terminate(self):
            members.pop(self.name)

        def members(self):
            return members.get(self.name, ())

        def close(self):
            pass

    def wait_for_job(_child, checkpoint, *, timeout):
        nonlocal active, reading
        active = server if gpu_user != "owner" else owner_server
        if starts_away:
            reading = subject.InputReading(2, 0)
        for _ in range(2):
            desktop.now += 1
            checkpoint()
        return 0

    def model(work, checkpoint):
        nonlocal active
        try:
            subject.run_owned(["worker"], work, checkpoint, timeout=5, model_worker=True)
        finally:
            active = None
        return draft(work, checkpoint)

    monkeypatch.setattr(pc_state, "state_directory", lambda: tmp_path / "pc-load")
    monkeypatch.setattr(strata_process_job, "job_members", lambda name: members.get(name, ()))
    monkeypatch.setattr(pc_state, "read_counters", counters)
    monkeypatch.setattr(subject, "OwnedProcessJob", TrialTree)
    monkeypatch.setattr(subject, "wait_for_job", wait_for_job)
    presence.read_load = pc_state.sample_load
    desktop.now += 1
    if shares_outside:
        queue.add(dict(job("review", "llama.cpp"), model=subject.LIGHT_MODEL))
    else:
        queue.add(job("review", "llama.cpp") if starts_away else job())
    trial, = queue.jobs()
    run = runner(queue, events=[], read_input=lambda: reading, presence=presence, model=model, check=passing_check)
    with pc_state.registered_job("Local\\LSS-Owned-existing"):
        assert run.run_job(trial) == status
    assert trial_job not in members
    if gpu_user == "other-job":
        assert sampled == [None]
        assert not queue.records() and queue.jobs() == [trial]
        return
    record, = queue.records()
    assert record["status"] == ("PASS" if gpu_user == "trial" else "REQUEUED")
    assert sampled == {"trial": [None, None, server, server, None], "owner": [None, None, owner_server]}.get(
        gpu_user, [None, None, server])
    assert queue.jobs() == ([] if gpu_user == "trial" else [trial])
    if starts_away:
        assert record["mode_seconds"] == {subject.AWAY: 1}


@pytest.mark.parametrize("return_state", ["still-away", "light", "fullscreen", "away-fullscreen",
                                         "away-video-decode", "away-3d", "does-not-fit"])
def test_away_checks_media_activity_and_keeps_the_model_if_the_owner_returns_to_light_load(
        queue, quiet_presence, local_models, return_state, capsys):
    desktop, presence = quiet_presence
    reading = subject.InputReading(1, 300)

    def model(work, checkpoint):
        nonlocal reading
        assert subject.json_read(work / "job.json")["model"] == "test-model"
        assert checkpoint.mode == subject.AWAY
        desktop.now += 1
        if return_state in ("light", "fullscreen", "does-not-fit"):
            reading = subject.InputReading(2, 0)
        if return_state in ("fullscreen", "away-fullscreen"):
            desktop.fullscreen = True
        elif return_state == "away-video-decode":
            desktop.load.video_decode = subject.VIDEO_DECODE_PERCENT
        elif return_state == "away-3d":
            desktop.load.gpu_3d = subject.GPU_3D_PERCENT
        elif return_state == "does-not-fit":
            desktop.load.used_vram_gib = 8
        checkpoint()
        assert checkpoint.mode == (subject.AWAY if return_state == "still-away" else subject.PRESENT_LIGHT)
        desktop.now += 1
        return draft(work, checkpoint)

    queue.add(job("review", "llama.cpp"))
    trial, = queue.jobs()
    run = runner(queue, events=[], read_input=lambda: reading, presence=presence, model=model, check=passing_check)
    assert run.run_job(trial) == ("PASS" if return_state in ("light", "still-away") else "requeued")
    record, = queue.records()
    assert record["mode"] == subject.AWAY
    if return_state not in ("light", "still-away"):
        assert record["status"] == "REQUEUED" and record["requeued"]
        assert queue.jobs() == [trial]
    if return_state == "light":
        event, row = strata_ledger._rows(run.ledger)
        assert event["event"] == "mode_changed" and event["mode"] == subject.PRESENT_LIGHT
        assert row["mode_seconds"] == {subject.AWAY: 1, subject.PRESENT_LIGHT: 1}
        subject.report(queue, run.ledger)
        assert "present-light: 0 attempts started, 0 requeued, 1.0 s run" in capsys.readouterr().out


def test_present_light_does_not_reclaim_apps_on_admission_deferral(queue, quiet_presence, local_models):
    _, presence = quiet_presence

    def defer(work, checkpoint):
        subject.json_write(work / "admission.json", {"reason": "RAM", "need_ram": 5, "min_commit": 4})
        return subject.DEFERRED

    queue.add(job())
    run = runner(queue, events=[], idle=1, presence=presence, model=defer)
    run.apps = SimpleNamespace(restore=lambda *_args, **_kwargs: True,
                               reclaim=lambda *_args, **_kwargs: pytest.fail("tried to close an app"))
    assert run.run_job(queue.jobs()[0]) == "deferred"
    event, = strata_ledger._rows(run.ledger)
    assert event["event"] == "admission_deferred" and event["mode"] == subject.PRESENT_LIGHT


def test_owned_job_checks_presence_and_requests_light_priority_before_start(tmp_path, monkeypatch):
    observations = []

    def checkpoint():
        observations.append("checkpoint")

    class Tree:
        name = storage_job = "fake-job"

        def start(self, *args, light_priority, **kwargs):
            observations.append(("start", light_priority))
            return SimpleNamespace(wait=lambda **_: 0)

        def terminate(self):
            observations.append("terminate")

        def members(self):
            return []

        def close(self):
            observations.append("close")

    def wait_for_job(child, poll, *, timeout):
        poll()
        poll()
        return 0

    monkeypatch.setattr(subject, "OwnedProcessJob", Tree)
    monkeypatch.setattr(pc_state, "registered_job", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(subject, "wait_for_job", wait_for_job)
    assert subject.run_owned(["python"], tmp_path, checkpoint, timeout=5) == 0
    assert observations == ["checkpoint", ("start", True), "checkpoint", "checkpoint", "terminate", "close"]


@pytest.mark.parametrize("cleanup", ["terminate", "close"])
def test_cleanup_failure_preserves_the_fullscreen_abort(queue, quiet_presence, monkeypatch, caplog, cleanup):
    desktop, presence = quiet_presence
    calls = []

    class Tree:
        name = storage_job = "fake-job"

        def start(self, *args, **kwargs):
            return SimpleNamespace(wait=lambda **_: 0)

        def terminate(self):
            calls.append("terminate")
            if cleanup == "terminate":
                raise OSError("termination failed")

        def members(self):
            return []

        def close(self):
            calls.append("close")
            if cleanup == "close":
                raise OSError("close failed")

    def wait_for_job(child, poll, *, timeout):
        desktop.fullscreen = True
        poll()

    monkeypatch.setattr(subject, "OwnedProcessJob", Tree)
    monkeypatch.setattr(pc_state, "registered_job", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(subject, "wait_for_job", wait_for_job)
    queue.add(job())
    trial, = queue.jobs()
    run = runner(queue, events=[], presence=presence, model=lambda work, checkpoint: subject.run_owned(
        ["worker"], work, checkpoint, timeout=5))
    assert run.run_job(trial) == "requeued"
    assert queue.jobs() == [trial]
    record, = queue.records()
    assert record["status"] == "REQUEUED" and record["requeued"]
    assert record["reason"] == "fullscreen, video decode, or 3D activity or unavailable readings"
    assert calls == ["terminate", "close"]
    assert "Could not clean up interrupted trial Job" in caplog.text


def test_runner_logs_unexpected_cycle_error_and_continues(queue, monkeypatch, capsys):
    events = []
    trial = dict(job(), trial="trial-id")
    scans = iter([None, [trial]])

    def jobs():
        found = next(scans)
        if found is None:
            raise TypeError("unexpected queue error")
        return found

    def sleep(seconds):
        events.append(seconds)
        if len(events) == 3:
            raise KeyboardInterrupt

    fake_runner = SimpleNamespace(presence=None, poll_owner=lambda **_: None, log=lambda *_: None,
                                  finish_restores=lambda **_: True,
                                  run_job=lambda picked: events.append(picked) or "PASS")
    monkeypatch.setattr(queue, "jobs", jobs)
    monkeypatch.setattr(subject, "Runner", lambda *_args, **_kwargs: fake_runner)
    monkeypatch.setattr(subject.away_apps, "WindowsDesktop", lambda: SimpleNamespace(foreground_fullscreen=lambda: False))
    monkeypatch.setattr(subject.away_apps, "AwayApps", lambda *_: SimpleNamespace(policy_settings=lambda: None))
    monkeypatch.setattr(subject.time, "sleep", sleep)
    assert subject.run_runner(queue, queue.path.parent / "ledger.jsonl", idle_seconds=300, once=False) == 0
    assert events == [subject.RETRY_SECONDS, trial, subject.POLL_SECONDS]
    log = (queue.path.parent / subject.RUNNER_LOG).read_text(encoding="utf-8")
    assert "Traceback (most recent call last)" in log and "TypeError: unexpected queue error" in log
    assert not capsys.readouterr().err


def test_desktop_setup_retries_each_cycle_and_logs_once_until_recovery(queue, monkeypatch):
    trial = dict(job(), trial="trial-id")
    events = []
    desktop_attempts = iter([False, False, True])

    def desktop():
        if not next(desktop_attempts):
            events.append("desktop unavailable")
            raise OSError("desktop unavailable")
        return SimpleNamespace(foreground_fullscreen=lambda: False)

    def run_job(picked):
        assert fake_runner.presence.mode(0, 300) is None
        events.append(picked)
        raise KeyboardInterrupt

    fake_runner = SimpleNamespace(presence=None, poll_owner=lambda **_: None, log=lambda *_: None,
                                  finish_restores=lambda **_: True, run_job=run_job)
    monkeypatch.setattr(queue, "jobs", lambda: [trial])
    monkeypatch.setattr(subject, "Runner", lambda *_args, **_kwargs: fake_runner)
    monkeypatch.setattr(subject.away_apps, "WindowsDesktop", desktop)
    monkeypatch.setattr(subject.away_apps, "AwayApps", lambda *_: SimpleNamespace(policy_settings=lambda: None))
    monkeypatch.setattr(subject.time, "sleep", lambda _: None)
    assert subject.run_runner(queue, queue.path.parent / "ledger.jsonl", idle_seconds=300, once=False) == 0
    assert events == ["desktop unavailable", "desktop unavailable", trial]
    log = (queue.path.parent / subject.RUNNER_LOG).read_text(encoding="utf-8")
    assert log.count("Desktop or presence setup unavailable") == 1


def test_runner_lock_held_exits_without_starting_or_logging(queue, monkeypatch, capsys):
    ledger = queue.path.parent / "ledger.jsonl"

    @contextmanager
    def held_lock(path):
        raise RuntimeError("another mover is running")
        yield

    monkeypatch.setattr(subject, "Lock", held_lock)
    monkeypatch.setattr(subject, "runner_session", lambda *_: pytest.fail("started a second runner"))
    assert subject.run_runner(queue, ledger, idle_seconds=300, once=False) == 0
    assert not (ledger.parent / subject.RUNNER_LOG).exists()
    assert capsys.readouterr() == ("", "")


def test_runner_rotates_log_and_retries_session_errors(queue, monkeypatch):
    attempts = iter(range(5))
    sleeps = []

    def session(*args):
        attempt = next(attempts)
        if attempt == 4:
            raise KeyboardInterrupt
        raise RuntimeError(f"session {attempt} " + "x" * (600 * 1024))

    monkeypatch.setattr(subject, "runner_session", session)
    monkeypatch.setattr(subject.time, "sleep", sleeps.append)
    assert subject.run_runner(queue, queue.path.parent / "ledger.jsonl", idle_seconds=300, once=False) == 0
    assert sleeps == [subject.RETRY_SECONDS] * 4
    logs = sorted(queue.path.parent.glob(subject.RUNNER_LOG + "*"))
    assert [log.name for log in logs] == [subject.RUNNER_LOG, subject.RUNNER_LOG + ".1", subject.RUNNER_LOG + ".2"]
    for log, attempt in zip(logs, [3, 2, 1]):
        assert log.stat().st_size <= 1024**2
        assert f"RuntimeError: session {attempt}" in log.read_text(encoding="utf-8")


@pytest.mark.parametrize(("idle", "busy", "expected"), [(299.99, False, "active"), (300, True, "deferred")])
def test_waits_for_idle_and_an_available_lease(queue, idle, busy, expected):
    queue.add(job())
    events = []
    run = runner(queue, events=events, idle=idle, busy=busy,
                 model=lambda *_: pytest.fail("model started before admission"))
    assert run.run_job(queue.jobs()[0]) == expected
    assert events == []
    assert len(queue.jobs()) == 1
    assert not run.ledger.exists()
    assert queue.records() == []


def test_input_is_polled_within_one_second_and_requeues_same_trial(queue):
    queue.add(job())
    trial, = queue.jobs()
    events = []
    time = 0.0
    observed = []

    class Child:
        args = []

        def wait(self, *, timeout):
            nonlocal time
            assert 0 < timeout <= 1
            time += timeout
            raise subprocess.TimeoutExpired(self.args, timeout)

    def model(work, checkpoint):
        events.append("model started")
        (work / "candidate.patch").write_text("partial output", encoding="utf-8")
        try:
            subject.wait_for_job(Child(), checkpoint, timeout=90, clock=lambda: time)
        finally:
            events.append("model stopped")

    def read_input():
        if time >= 0.2:
            observed.append(time)
            return subject.InputReading(2, time - 0.2)
        return subject.InputReading(1, 305 + time)

    run = runner(queue, events=events, model=model, read_input=read_input,
                 check=lambda *_: pytest.fail("an interrupted draft reached its judge"))
    assert run.run_job(trial) == "requeued"
    assert observed[0] - 0.2 <= 1
    assert events == ["acquire", "model started", "model stopped", "release"]
    assert queue.jobs() == [trial]
    record, = queue.records()
    assert record["trial"] == trial["trial"]
    assert record["status"] == "REQUEUED" and record["reason"] == "owner returned"
    assert record["patch"] == "partial output"
    assert record["judge"] == {"exit_code": None, "stdout": "", "stderr": ""}
    assert strata_ledger._rows(run.ledger)[0]["requeued"]
    assert not queue.patches.exists()
    assert not list(queue.path.parent.glob("idle-ai-*"))


def test_input_during_the_check_also_discards_and_requeues(queue):
    queue.add(job())
    trial, = queue.jobs()
    events = []
    initial = subject.InputReading(1, 305)
    current = initial

    def check(work, chosen, checkpoint, result):
        nonlocal current
        assert events[-1] == "release"
        result.stderr = "diagnostic before interruption"
        current = subject.InputReading(2, 0)
        checkpoint()
        pytest.fail("check continued after new input")

    run = runner(queue, events=events, read_input=lambda: current, model=draft, check=check)
    assert run.run_job(trial) == "requeued"
    assert queue.jobs() == [trial]
    record, = queue.records()
    assert record["reason"] == "owner returned"
    assert record["judge"]["stderr"] == "diagnostic before interruption"
    assert not queue.patches.exists()

    resumed = runner(queue, events=[], model=draft, check=passing_check)
    assert resumed.run_job(trial) == "PASS"
    assert queue.jobs() == []
    assert [record["status"] for record in queue.records()] == ["REQUEUED", "PASS"]


def draft(work, checkpoint):
    subject.json_write(work / "receipt.json", {"engine": "strata@1", "model": "fake@1", "tokens": 37,
                                              "prompt_bytes": 123, "raw_output": "{fake model response}"})
    (work / "candidate.patch").write_bytes(b"draft that the judge received")
    return 0


def passing_check(work, chosen, checkpoint, result):
    result.exit_code = 0


def test_keeps_only_passing_patch_and_records_each_kind(queue, capsys):
    queue.add([job(), job("review"), job("test-draft", "llama.cpp")])
    first, second, third = queue.jobs()
    events = []

    def model(work, checkpoint):
        draft(work, checkpoint)
        if subject.json_read(work / "job.json")["engine"] == "llama.cpp":
            subject.json_write(work / "receipt.json", {"engine": "llama.cpp@1", "model": "fake@2", "tokens": 42})
        return 0

    def check(work, chosen, checkpoint, result):
        assert events[-1] == "release"
        (work / "candidate.patch").write_text("untrusted judge output", encoding="utf-8")
        result.exit_code = 0 if chosen["kind"] == "test-draft" else 9

    run = runner(queue, events=events, model=model, check=check)
    assert [run.run_job(item) for item in (first, second, third)] == ["PASS", "FAIL", "PASS"]
    assert events == ["acquire", "release"] * 3
    assert queue.jobs() == []
    assert sorted(path.stem for path in queue.patches.iterdir()) == sorted([first["trial"], third["trial"]])
    assert (queue.patches / (first["trial"] + ".patch")).read_bytes() == b"draft that the judge received"
    assert not list(queue.path.parent.glob("idle-ai-*"))
    rows = strata_ledger._rows(run.ledger)
    assert [(r["kind"], r["engine"], r["model"], r["status"], r["attempts"], r["tokens"]) for r in rows] == [
        ("test-draft", "strata@1", "fake@1", "PASS", 1, 37),
        ("review", "strata@1", "fake@1", "FAIL", 1, 37),
        ("test-draft", "llama.cpp@1", "fake@2", "PASS", 1, 42),
    ]
    assert all(r["seconds"] >= 0 for r in rows)
    assert strata_ledger.verdict("test-draft", ledger=run.ledger)["finished"] == 0
    records = queue.records()
    assert [record["status"] for record in records] == ["PASS", "FAIL", "PASS"]
    assert all(record["patch"] == "draft that the judge received" for record in records)
    assert records[1]["prompt_bytes"] == 123
    assert records[1]["raw_output"] == "{fake model response}"
    assert records[1]["judge"]["exit_code"] == 9

    queue.add(job("additional-kind"))
    subject.report(queue, run.ledger)
    output = capsys.readouterr().out
    assert "draft that the judge received" not in output
    assert "untrusted judge output" not in output
    assert "test-draft / llama.cpp@1: 1 passed, 0 failed, latest failure: none" in output
    assert "review / strata@1: 0 passed, 1 failed, latest failure: judge exited with code 9" in output
    untried = output.split("Untried kinds: ")[1].strip().split(", ")
    assert set(untried) == set(subject.KINDS) - {"test-draft", "review"} | {"additional-kind"}


def test_finished_ledger_row_recovers_pending_queue_entry(queue):
    queue.add(job())
    trial, = queue.jobs()
    run = runner(queue, events=[], model=lambda *_: pytest.fail("finished trial ran twice"))
    strata_ledger.record_idle(trial["trial"], trial["kind"], "strata@1", "fake@1", "FAIL", 1, 1.0, 0,
                              ledger=run.ledger)
    assert run.run_job(trial) == "recorded"
    assert not queue.jobs() and len(strata_ledger._rows(run.ledger)) == 1


def test_detail_record_recovers_if_ledger_write_failed(queue, monkeypatch):
    queue.add(job())
    trial, = queue.jobs()
    run = runner(queue, events=[], model=draft, check=passing_check)

    def unavailable(*args, **kwargs):
        raise OSError("ledger write failed")

    with monkeypatch.context() as context:
        context.setattr(strata_ledger, "record_idle", unavailable)
        with pytest.raises(OSError, match="ledger write failed"):
            run.run_job(trial)
    restarted = runner(queue, events=[], model=lambda *_: pytest.fail("saved trial ran twice"))
    assert restarted.run_job(trial) == "recorded"
    assert not queue.jobs()
    assert len(queue.records()) == len(strata_ledger._rows(run.ledger)) == 1


def test_records_keep_the_newest_200(queue):
    for index in range(203):
        queue.save_record({"index": index})
    assert [record["index"] for record in queue.records()] == list(range(3, 203))


@pytest.mark.parametrize(("exit_code", "expected"), [(2, "model error (worker exit code 2)"),
                                                     (0, "no patch produced")])
def test_model_failure_before_the_judge_is_recorded(queue, exit_code, expected):
    queue.add(job())
    run = runner(queue, events=[], model=lambda *_: exit_code,
                 check=lambda *_: pytest.fail("no draft reached the judge"))
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == expected
    assert (record["engine"], record["model"]) == ("strata", "test-model")
    assert record["patch"] is None
    assert queue.jobs() == []


@pytest.mark.parametrize("stage", ["model", "judge"])
def test_timeouts_are_recorded(queue, stage):
    def timeout(*_):
        raise subprocess.TimeoutExpired(["fake"], 1)

    queue.add(job())
    run = runner(queue, events=[], model=timeout if stage == "model" else draft,
                 check=timeout if stage == "judge" else passing_check)
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == f"{stage} timeout"
    assert (record["patch"] is not None) == (stage == "judge")
    assert queue.jobs() == []


def test_report_uses_latest_failure_even_after_a_pass(queue, capsys):
    queue.add([job(), job()])
    first, second = queue.jobs()
    run = runner(queue, events=[], model=lambda *_: 2)
    strata_ledger.record_idle("old", "test-draft", "strata", "test-model", "FAIL", 1, 1.0, 0,
                              ledger=run.ledger)
    assert run.run_job(first) == "FAIL"

    def model(work, checkpoint):
        draft(work, checkpoint)
        subject.json_write(work / "receipt.json", {"model": "test-model", "engine": "strata"})
        return 0

    resumed = runner(queue, events=[], model=model, check=passing_check)
    assert resumed.run_job(second) == "PASS"
    subject.report(queue, run.ledger)
    assert capsys.readouterr().out.splitlines()[0] == (
        "test-draft / strata: 1 passed, 2 failed, latest failure: model error (worker exit code 2)"
    )


def test_bundled_trials_seed_once_and_research_requires_explicit_add(tmp_path, monkeypatch, capsys):
    queue = subject.Queue(tmp_path)
    jobs = queue.jobs()
    assert {item["kind"] for item in jobs} == set(subject.KINDS) - {"research"}
    for item in jobs:
        assert all((subject.ROOT / name).is_file() for name in item["input"]["files"] + item["copy_files"])
        work = tmp_path / item["trial"]
        work.mkdir()
        subject.copy_inputs(item, work, subject.ROOT)
    queue.finish(jobs[0]["trial"])
    assert queue.jobs() == jobs[1:]
    queue.add(jobs[0])
    assert queue.jobs()[-1]["trial"] != jobs[0]["trial"]
    research = [subject.validate(item) for item in subject.json_read(subject.SEEDS) if item["kind"] == "research"]
    assert len(research) == 14
    chosen = [next(item for item in research if item["engine"] == engine) for engine in subject.RESEARCH_ENGINES]
    # A pre-fix queue entry does not establish whether the owner requested the run.
    legacy = [dict(item, trial=f"legacy-{item['engine']}") for item in chosen]
    subject.json_write(queue.path, [*queue.jobs(), *legacy])
    assert all(item["kind"] != "research" for item in queue.jobs())
    assert subject.json_read(queue.path)[-len(legacy):] == legacy

    requested = tmp_path / "requested.json"
    subject.json_write(requested, chosen)
    monkeypatch.setattr(strata_ledger, "LEDGER", tmp_path / "ledger.jsonl")
    assert subject.main(["--add", str(requested)]) == 0
    assert "Queued 2 trial(s)" in capsys.readouterr().out
    queued = [item for item in queue.jobs() if item["kind"] == "research"]
    assert [item["id"] for item in queued] == [item["id"] for item in chosen]
    assert {item["trial"] for item in queued}.isdisjoint(item["trial"] for item in legacy)


def test_bundled_research_trials_pair_both_routes():
    dsh = {item["id"]: item for item in BUNDLED_JOBS if item["engine"] == "dsh"}
    mcp = {item["id"]: item for item in BUNDLED_JOBS if item["engine"] == "strata-mcp"}
    assert dsh and set(mcp) == {f"{trial}-mcp" for trial in dsh}
    for trial, base in dsh.items():
        mcp_id = f"{trial}-mcp"
        output = f"trial-results/{mcp_id}.json"
        bundle = dict(base["input"])
        if trial == "research-self-setup":
            prompt = mcp[mcp_id]["input"]["prompt"]
            assert "Strata using the standalone dsh-free-search stdio MCP server as in this trial" in prompt
            bundle["prompt"] = prompt
            bundle["answer_format"] = bundle["answer_format"].replace("URL fetched in this run",
                                                                     "URL fetched with free__web_fetch in this run")
        assert mcp[mcp_id] == dict(base, id=mcp_id, engine="strata-mcp", input=bundle, outputs=[output],
                                  check={"argv": [*base["check"]["argv"][:-1], output]})


def test_schema_checks_compare_the_actual_trial_output(tmp_path, capsys):
    jobs = subject.Queue(tmp_path).jobs()
    for trial in (item for item in jobs if "const" in item["check"].get("schema", {})):
        work = tmp_path / trial["trial"]
        work.mkdir()
        subject.json_write(work / "job.json", trial)
        output = work / "copy" / trial["outputs"][0]
        output.parent.mkdir(parents=True)
        subject.json_write(output, trial["check"]["schema"]["const"])
        assert subject.schema_worker(work) == 0
        assert capsys.readouterr() == ("", "")
        subject.json_write(output, {})
        assert subject.schema_worker(work) == 1
        assert "missing key" in capsys.readouterr().err


def test_bundled_product_ci_summary_matches_configuration():
    trial = next(job for job in subject.json_read(subject.SEEDS) if job["id"] == "product-ci-summary")
    config = subject.json_read(subject.ROOT / ".github/product-checks.json")
    schema = trial["check"]["schema"]
    assert schema["$defs"]["summaries"]["const"] == {
        name: {"step_count": len(steps), "working_directories": sorted({step.get("cwd", ".") for step in steps})}
        for name, steps in config["jobs"].items()
    }
    assert schema["then"]["properties"]["schema_version"]["const"] == config["schema_version"]


def judge_bundled_json(tmp_path, trial_id, answer):
    trial = next(job for job in BUNDLED_JOBS if job["id"] == trial_id)
    subject.json_write(tmp_path / "job.json", trial)
    reply = json.dumps({"files": {trial["outputs"][0]: json.dumps(answer)}})
    subject.write_candidate(tmp_path, trial["outputs"], reply)
    return subject.schema_worker(tmp_path)


@pytest.mark.parametrize("file, function, operation, mismatch", [
    pytest.param("gate_owner.py", "check_gate_owner", "if folder is None or not folder.is_dir(): return 'UNKNOWN'",
                 "$.file", id="qwen"),
    pytest.param("src/agent/agent.py", "gate_home_owner", "if folder is None or not folder.is_dir(): return 'UNKNOWN'",
                 "$.file", id="ornith"),
    pytest.param("env_check.py", "gate_home_owner", "if folder is None or not folder.is_dir(): return 'UNKNOWN'",
                 "$.file", id="strata"),
    pytest.param("scripts/env_check.py", "gate_home_owner", "if folder is None or not folder.is_dir(): return 'UNKNOWN'",
                 "$.operation", id="whole-statement"),
    pytest.param("scripts/env_check.py", "gate_home_owner", "folder.is_dir()", None, id="failing-call"),
])
def test_gate_owner_probe_requires_the_source_location_and_failing_call(
    tmp_path, capsys, file, function, operation, mismatch,
):
    result = judge_bundled_json(tmp_path, "gate-owner-probe",
                                {"file": file, "function": function, "operation": operation})
    assert result == (0 if mismatch is None else 1)
    if mismatch:
        assert f" at {mismatch}: " in capsys.readouterr().err


FAULT_TRIALS = [
    ("find-fault", "scripts/hidden_run.py", "main",
     "The receipt rename is attempted once.", "scripts/process_state.py", "probe"),
    ("find-nested-candidate-fault", "scripts/assemble_candidate.py", "reserve_output",
     "The parent check relies on a reservation that is removed when the first assembly finishes.",
     "scripts/freeze_candidate.py", "assemble"),
    ("find-missing-usage-window-fault", "scripts/hooks/allocation_guard.py", "record_usage",
     "Each status update overwrites the saved readings with only the windows in that update.",
     "scripts/dev_state.py", "stop_decision"),
]


@pytest.mark.parametrize("trial_id, file, function, reason, wrong_file, wrong_function",
                         FAULT_TRIALS, ids=[trial[0] for trial in FAULT_TRIALS])
@pytest.mark.parametrize("field", [None, "file", "function", "empty-reason", "non-string-reason"])
def test_find_fault_requires_exact_location_and_nonempty_reason(
    tmp_path, trial_id, file, function, reason, wrong_file, wrong_function, field,
):
    answer = {"file": file, "function": function, "reason": reason}
    changes = {
        None: {},
        "file": {"file": wrong_file},
        "function": {"function": wrong_function},
        "empty-reason": {"reason": ""},
        "non-string-reason": {"reason": 123},
    }
    assert judge_bundled_json(tmp_path, trial_id, {**answer, **changes[field]}) == (0 if field is None else 1)


@pytest.mark.parametrize("trial_id", [trial[0] for trial in FAULT_TRIALS])
def test_find_fault_prompt_fits_the_input_budget(tmp_path, trial_id):
    trial = next(job for job in BUNDLED_JOBS if job["id"] == trial_id)
    assert 4 <= len(trial["input"]["files"]) <= 6
    messages = subject.copy_inputs(trial, tmp_path, subject.ROOT)
    assert sum(len(message["content"].encode("utf-8")) for message in messages) < 24_000


@pytest.mark.parametrize("wrapper, worker_steps, expected", [
    pytest.param(None, 3, 0, id="strata-flat"),
    pytest.param({}, 3, 0, id="qwen-jobs"),
    pytest.param({"schema_version": 1, "about": "Product CI summary"}, 3, 0, id="ornith-with-metadata"),
    pytest.param(None, 4, 1, id="wrong-flat-count"),
    pytest.param({}, 4, 1, id="wrong-wrapped-count"),
    pytest.param({"schema_version": 2}, 3, 1, id="wrong-source-schema-version"),
])
def test_product_ci_summary_accepts_both_shapes_with_exact_facts(tmp_path, wrapper, worker_steps, expected):
    summary = {
        "worker": {"step_count": worker_steps, "working_directories": [".", "workers/separation"]},
        "windows": {"step_count": 8, "working_directories": [".", "apps/desktop"]},
    }
    answer = summary if wrapper is None else {**wrapper, "jobs": summary}
    assert judge_bundled_json(tmp_path, "product-ci-summary", answer) == expected


@pytest.mark.parametrize("reasoning, unresolved_scope, expected", [
    pytest.param(False, "unresolved", 0, id="strata"),
    pytest.param(True, "unresolved", 0, id="qwen-with-reasoning"),
    pytest.param(False, "whole", 1, id="gpt-oss-wrong-scope"),
    pytest.param(True, "whole", 1, id="wrong-scope-with-reasoning"),
])
def test_released_span_evaluation_checks_decisions_with_or_without_reasoning(
    tmp_path, reasoning, unresolved_scope, expected,
):
    answer = {
        "all_released": {"scope": "whole", "action": "identify"},
        "program_intro": {"scope": "unmatched", "action": "extract"},
        "unresolved": {"scope": unresolved_scope, "action": "extract"},
    }
    if reasoning:
        for case, explanation in {
            "all_released": "All spans come from the verified release.",
            "program_intro": "The intro is absent from the release.",
            "unresolved": "An unresolved region keeps its extraction value.",
        }.items():
            answer[case]["reasoning"] = explanation
    assert judge_bundled_json(tmp_path, "released-span-evaluation", answer) == expected


@pytest.mark.parametrize("schema, data, location, reason", [
    ({"const": {"worker": {"step_count": 3}}}, '{"worker": {}}',
     "$.worker.step_count", "missing key"),
    ({"const": {"worker": {"step_count": 3}}}, '{"worker": {"step_count": true}}',
     "$.worker.step_count", "wrong type (expected number, got boolean)"),
    ({"const": {"dirs": [".", "workers/separation"]}}, '{"dirs": [".", "apps/desktop"]}',
     "$.dirs[1]", "unexpected value (expected 'workers/separation', got 'apps/desktop')"),
    ({"const": {}}, '{"extra.key": 1}', '$["extra.key"]', "unexpected key"),
    ({"properties": {"worker": {"required": ["step_count"]}}}, '{"worker": {}}',
     "$.worker.step_count", "missing key"),
    ({"properties": {"step_count": {"type": "integer"}}}, '{"step_count": "3"}',
     "$.step_count", "wrong type (expected integer, got string)"),
    ({"properties": {"action": {"enum": ["extract", "identify"]}}}, '{"action": "skip"}',
     "$.action", "unexpected value"),
])
def test_schema_worker_reports_mismatch_path_and_reason(tmp_path, capsys, schema, data, location, reason):
    name = "trial-results/answer.json"
    output = tmp_path / "copy" / name
    output.parent.mkdir(parents=True)
    output.write_text(data, encoding="utf-8")
    subject.json_write(tmp_path / "job.json", {"outputs": [name], "check": {"schema": schema}})

    assert subject.main(["--schema-worker", str(tmp_path)]) == 1
    assert capsys.readouterr().err.startswith(f"{name} at {location}: {reason}")


@pytest.mark.parametrize("answer, reason", [
    (b'{\n  "field": }', "not JSON (line 2, column 12: Expecting value)"),
    (b'\xff', "not JSON (invalid UTF-8)"),
    (None, "cannot read output file"),
])
def test_schema_worker_reports_unreadable_or_non_json_output(tmp_path, capsys, answer, reason):
    name = "trial-results/answer.json"
    output = tmp_path / "copy" / name
    output.parent.mkdir(parents=True)
    if answer is not None:
        output.write_bytes(answer)
    subject.json_write(tmp_path / "job.json", {"outputs": [name], "check": {"schema": {}}})

    assert subject.main(["--schema-worker", str(tmp_path)]) == 2
    assert capsys.readouterr().err.startswith(f"{name} at $: {reason}")


def test_schema_worker_bounds_model_text_in_diagnostic(tmp_path, capsys):
    name = "answer.json"
    (tmp_path / "copy").mkdir()
    subject.json_write(tmp_path / "copy" / name, {"result": "prefix\n" + "日" * 2000 + "end marker"})
    subject.json_write(tmp_path / "job.json", {"outputs": [name], "check": {"schema": {"const": {"result": "pass"}}}})

    assert subject.main(["--schema-worker", str(tmp_path)]) == 1
    diagnostic = capsys.readouterr().err
    assert diagnostic.startswith(f"{name} at $.result: unexpected value (expected 'pass', got 'prefix\\n")
    assert len(diagnostic) <= 250
    assert "end marker" not in diagnostic


@pytest.fixture
def worker_model(monkeypatch):
    from scripts import local_llm, strata_process_job

    monkeypatch.setattr(subject, "require_gpu_allowed", lambda: None)
    monkeypatch.setenv("DEVENV_OWNED_PROCESS_JOB", "fake-job")
    monkeypatch.setattr(strata_process_job, "job_members", lambda name: [os.getpid()])
    monkeypatch.setattr(local_llm, "_lease_holder_is_ancestor", lambda: True)
    return lambda work, checkpoint: subject.model_worker(work)


@pytest.mark.parametrize(('trial_id', 'model', 'judge_code', 'status', 'privacy'), [
    ('research-arxiv-roformer', 'general', 0, 'PASS', None), ('research-arxiv-roformer', 'coder', 0, 'PASS', None),
    ('research-arxiv-roformer', 'ornith-1.0-9b', 0, 'PASS', None),
    ('research-arxiv-roformer', 'qwen3.5-9b-q4', subject.JUDGE_UNKNOWN, 'UNKNOWN', None),
    ('research-arxiv-roformer', 'gpt-oss-20b', 1, 'FAIL', None),
    ('research-self-setup', 'general', 0, 'PASS', None),
    ('research-llama-release', 'general', 0, 'PASS', None),
    ('research-llama-release-ja', 'general', 0, 'PASS', None),
    ('research-pypi-audio-separator', 'general', 0, 'PASS', None),
    ('research-npm-dsh', 'general', 0, 'PASS', None),
    ('research-arxiv-roformer', 'general', 0, 'PASS', 'answer'),
    ('research-arxiv-roformer', 'general', None, 'FAIL', 'no_answer'),
    ('research-arxiv-roformer', 'general', None, 'FAIL', 'leaked_query'),
    ('research-arxiv-roformer', 'general', None, 'FAIL', 'leaked_fetch'),
    ('research-arxiv-roformer', 'general', None, 'FAIL', 'timeout'),
])
def test_research_runs_fake_dsh_in_fresh_profile_workspace(queue, monkeypatch, worker_model,
                                                          trial_id, model, judge_code, status, privacy):
    from scripts import dsh_local, local_llm

    trial = next(item for item in BUNDLED_JOBS if item['id'] == trial_id)
    trial = dict(trial, model=model)
    output, = trial['outputs']
    profile = queue.path.parent / 'TrialProfile'
    profile.mkdir()
    runtime = queue.path.parent / 'runtime'
    plugin = runtime / 'node_modules' / dsh_local.SEARCH_PLUGIN / 'package.json'
    plugin.parent.mkdir(parents=True)
    plugin.touch()
    monkeypatch.setattr(Path, 'home', lambda: profile)
    monkeypatch.setenv('USERNAME', 'PrivateOperator')
    monkeypatch.setattr(dsh_local, 'HOME', runtime)
    monkeypatch.setattr(local_llm, 'get_model', lambda name: SimpleNamespace(ctx=16384))
    events = []
    snapshots = []
    expected_versions = {
        'llama-release': 'b100',
        'llama-release-ja': 'b100',
        'pypi-audio-separator': '1.2.0',
        'npm-dsh': '0.2.3',
    }
    kind = trial_id.removeprefix('research-')

    def latest_version(requested_kind):
        assert events == ['acquire', 'serve']
        assert requested_kind == kind
        snapshots.append(requested_kind)
        return expected_versions[requested_kind]

    monkeypatch.setattr(subject, 'latest_version', latest_version)
    backend = 'strata' if model in ('general', 'coder') else 'llama.cpp'
    url = 'http://127.0.0.1:12345/v1'

    @contextmanager
    def session(chosen):
        assert events == ['acquire']
        assert (chosen['engine'], chosen['model']) == (backend, model)
        events.append('serve')
        yield backend, model, url, None, {'chat_template_kwargs': {'enable_thinking': False}}
        events.append('stop')

    source = 'https://arxiv.org/abs/2309.02612'
    original = source + 'v1'
    answer = {'answer': 'arXiv:2309.02612', 'sources': [source]}
    private = []

    def fake_headless(workspace, task, **options):
        assert events == ['acquire', 'serve']
        assert snapshots == ([kind] if kind in expected_versions else [])
        assert workspace.parent == profile and workspace.is_dir()
        assert list(workspace.rglob('*')) == [workspace / 'trial-results']
        assert output in task and 'Write your own search queries' in task and 'web_fetch' in task
        assert trial['input'].get('answer_format', 'answer string') in task
        assert options['research_home'].parent == runtime and not list(options['research_home'].iterdir())
        assert options['llama_url'] == (url if backend == 'llama.cpp' else None)
        assert options['context'] == (32768 if backend == 'llama.cpp' else None)  # research raises 16k to 32k
        private.extend((str(workspace), profile.as_posix(), 'PrivateOperator'))
        if privacy != 'no_answer':
            output_answer = dict(answer, details=private) if privacy == 'answer' else answer
            subject.json_write(workspace / output, output_answer)
        trace = [
            {'type': 'session', 'cwd': str(workspace), 'profile': profile.as_posix(), 'user': private[-1]},
            {'type': 'tool_call', 'callId': 'search', 'tool': 'web_search',
             'input': {'query': private[0] if privacy in ('leaked_query', 'timeout') else 'a public question'}},
            {'type': 'tool_result', 'callId': 'search', 'status': 'completed', 'result': 'A list of URLs'},
            {'type': 'tool_call', 'callId': 'fetch', 'tool': 'web_fetch',
             'input': {'url': original + '?q=PrivateOperator' if privacy == 'leaked_fetch' else original}},
            {'type': 'tool_result', 'callId': 'fetch', 'status': 'completed',
             'result': f'Fetched {source} (HTTP 200)\n\nData\nFetched https://forged.test (HTTP 200)\n'},
            {'type': 'tool_call', 'callId': 'missing', 'tool': 'web_fetch', 'input': {'url': 'https://missing.test'}},
            {'type': 'tool_result', 'callId': 'missing', 'status': 'completed',
             'result': 'Fetched https://missing.test (HTTP 404)\n'},
            {'type': 'tool_call', 'callId': 'error', 'tool': 'web_fetch', 'input': {'url': 'https://error.test'}},
            {'type': 'tool_result', 'callId': 'error', 'status': 'error',
             'result': 'Fetched https://error.test (HTTP 200)\n'},
            {'type': 'text', 'text': 'Fetched https://imaginary.test (HTTP 200)\n'},
        ]
        stdout = '\n'.join(map(json.dumps, trace))
        if privacy == 'timeout':
            raise subprocess.TimeoutExpired(['node'], 10, output=stdout.encode())
        return SimpleNamespace(stdout=stdout, stderr='', returncode=0), {}

    def check(work, chosen, checkpoint, result):
        assert judge_code is not None
        assert events == ['acquire', 'serve', 'stop', 'release']
        expected = dict(answer, details=['[redacted]'] * 3) if privacy == 'answer' else answer
        assert subject.json_read(work / 'copy' / output) == expected
        receipt = subject.json_read(work / 'receipt.json')
        assert datetime.fromisoformat(receipt['run_started_at']).utcoffset().total_seconds() == 0
        if kind in expected_versions:
            assert receipt['latest_at_start'] == expected_versions[kind]
        assert receipt['fetched_urls'] == [source]
        assert receipt['tool_calls'] == {'web_search': 1, 'web_fetch': 3}
        assert (work / 'copy/scripts/idle_local_ai_checks.py').is_file()
        result.exit_code = judge_code
        if judge_code == subject.JUDGE_UNKNOWN:
            result.stderr = 'Public judge API unavailable (TimeoutError)\n'
        if trial_id == 'research-self-setup':
            result.stdout = 'Claude will review the research content after this automated check.\n'
        if privacy == 'answer':
            result.stdout = ' | '.join(private)
            result.stderr = json.dumps(private)

    monkeypatch.setattr(subject, 'model_session', session)
    monkeypatch.setattr(dsh_local, 'headless', fake_headless)
    queue.add(trial)
    run = runner(queue, events=events, model=worker_model, check=check)
    assert run.run_job(queue.jobs()[0]) == status
    record, = queue.records()
    assert record['status'] == status and record['engine'] == f'dsh@{dsh_local.VERSION}/{backend}'
    assert record['fetched_urls'] == [source] and record['search_completed']
    assert record['tool_calls'] == {'web_search': 1, 'web_fetch': 3}
    assert datetime.fromisoformat(record['run_started_at']).utcoffset().total_seconds() == 0
    assert record['judge']['exit_code'] == judge_code
    if privacy == 'answer':
        assert json.loads(record['raw_output']) == dict(answer, details=['[redacted]'] * 3)
        assert record['judge']['stdout'] == '[redacted] | [redacted] | [redacted]'
        assert record['judge']['stderr'] == json.dumps(['[redacted]'] * 3)
        assert record['patch'].count('[redacted]') == 3
    elif privacy == 'no_answer':
        event = json.loads(record['raw_output'].splitlines()[0])
        assert event == {'type': 'session', 'cwd': '[redacted]', 'profile': '[redacted]', 'user': '[redacted]'}
    elif privacy in ('leaked_query', 'timeout'):
        assert record['reason'] == 'local path sent in a search query'
        assert record['patch'] is None
    elif privacy == 'leaked_fetch':
        assert record['reason'] == 'local path sent in a web_fetch URL'
        assert record['patch'] is None
    else:
        assert json.loads(record['raw_output']) == answer
    if status == 'UNKNOWN':
        assert record['reason'] == 'Public judge API unavailable (TimeoutError)'
    if trial_id == 'research-self-setup':
        assert 'Claude will review' in record['reason']
    if kind in expected_versions:
        assert record['latest_at_start'] == expected_versions[kind]
    else:
        assert 'latest_at_start' not in record
    assert bool(list(queue.patches.glob('*.patch'))) == (status == 'PASS')
    assert not list(profile.iterdir()) and list(runtime.rglob('package.json')) == [plugin] and not queue.jobs()


def test_missing_dsh_home_reports_setup_before_starting_trial(queue, monkeypatch):
    from scripts import dsh_local

    missing = queue.path.parent / 'missing-dsh'
    monkeypatch.setattr(dsh_local, 'HOME', missing)
    queue.add(next(item for item in BUNDLED_JOBS if item['kind'] == 'research'))
    trial, = queue.jobs()
    run = runner(queue, events=[], model=lambda *_: pytest.fail('model started before dsh setup'))
    assert 'run scripts/dsh_local.py setup' in run.run_job(trial)
    assert queue.jobs() == [trial]
    assert not missing.exists() and not list(queue.path.parent.glob('idle-ai-*'))


@pytest.mark.parametrize("started", [False, True], ids=["before-worker", "after-worker"])
def test_research_stop_requeues_only_before_the_worker_starts(queue, quiet_presence, monkeypatch, started):
    from scripts import dsh_local

    desktop, presence = quiet_presence
    calls = []

    class TrialTree:
        name = storage_job = "research-job"

        def start(self, *args, **kwargs):
            calls.append("start")
            desktop.fullscreen = True
            return SimpleNamespace(wait=lambda **_: 0)

        def terminate(self):
            calls.append("terminate")

        def members(self):
            return []

        def close(self):
            pass

    def prepare(command, env):
        if not started:
            desktop.fullscreen = True
        return command, env

    monkeypatch.setattr(dsh_local, "research_installed", lambda: True)
    monkeypatch.setattr(dsh_local, "HOME", queue.path.parent)
    monkeypatch.setattr(Path, "home", lambda: queue.path.parent)
    monkeypatch.setattr(subject, "gpu_holder", nullcontext)
    monkeypatch.setattr(subject, "OwnedProcessJob", TrialTree)
    monkeypatch.setattr(subject.dev_launch, "prepare", prepare)
    queue.add(next(item for item in BUNDLED_JOBS if item["kind"] == "research"))
    trial, = queue.jobs()
    run = runner(queue, events=[], presence=presence, model=subject.generate)
    assert run.run_job(trial) == ("FAIL" if started else "requeued")
    assert calls == (["start", "terminate"] if started else [])
    assert queue.jobs() == ([] if started else [trial])
    record, = queue.records()
    assert record["status"] == ("FAIL" if started else "REQUEUED")


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects required")
@pytest.mark.parametrize("initial_idle", [0, 300], ids=["present-light", "away"])
def test_rejected_job_priority_blocks_worker_creation(
        queue, quiet_presence, local_models, monkeypatch, initial_idle):
    _, presence = quiet_presence
    tree = subject.OwnedProcessJob()
    rejected = mock.Mock(return_value=False)
    monkeypatch.setattr(subject, "gpu_holder", nullcontext)
    monkeypatch.setattr(subject, "OwnedProcessJob", lambda: tree)
    monkeypatch.setattr(pc_state, "registered_job", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(tree._k, "SetInformationJobObject", rejected)
    worker = mock.Mock(side_effect=AssertionError("worker created without the Job priority limit"))
    monkeypatch.setattr(subprocess, "Popen", worker)
    queue.add(job("review", "llama.cpp"))
    trial, = queue.jobs()
    run = runner(queue, events=[], idle=initial_idle, presence=presence, model=subject.generate)
    try:
        assert run.run_job(trial) == "requeued"
    finally:
        tree.close()
    rejected.assert_called_once()
    worker.assert_not_called()
    assert queue.jobs() == [trial]
    record, = queue.records()
    assert record["reason"] == "Windows rejected the Job priority limit"
@pytest.mark.parametrize("engine", ["dsh", "strata-mcp"])
@pytest.mark.parametrize("stage", ["model", "judge"])
def test_owner_return_finishes_research_trial(queue, monkeypatch, engine, stage):
    from scripts import dsh_local

    monkeypatch.setattr(dsh_local, "research_installed", lambda: True)
    monkeypatch.setattr(dsh_local, "HOME", queue.path.parent)
    monkeypatch.setattr(Path, "home", lambda: queue.path.parent)
    trial = next(item for item in BUNDLED_JOBS if item["kind"] == "research" and item["engine"] == engine)
    queue.add(trial)
    current = subject.InputReading(1, 305)

    def owner_returns(checkpoint):
        nonlocal current
        current = subject.InputReading(2, 0)
        checkpoint()

    def model(work, checkpoint):
        checkpoint.worker_started = True  # the research worker has started and may have sent queries
        code = draft(work, checkpoint)
        if stage == "model":
            owner_returns(checkpoint)
        return code

    def check(work, chosen, checkpoint, result):
        assert stage == "judge"
        owner_returns(checkpoint)

    run = runner(queue, events=[], read_input=lambda: current, model=model, check=check)
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == "owner returned during research" and not record["requeued"]
    assert not queue.jobs() and not list(queue.patches.glob("*.patch"))


# Built from parts so the public guard does not read the examples as real local paths.
@pytest.mark.parametrize('prompt', ['Check ' + 'C:' + '/' + 'Users/example.txt', 'Use /srv/source.txt',
                                    'Read a file:///C:/notes'])
def test_research_rejects_local_absolute_paths(prompt):
    trial = next(item for item in BUNDLED_JOBS if item['kind'] == 'research')
    with pytest.raises(ValueError, match='local absolute paths'):
        subject.validate(dict(trial, input=dict(trial['input'], prompt=prompt)))


@pytest.mark.parametrize(("judge_kind", "cite_only_argument", "expected", "snapshot", "startup"), [
    pytest.param("arxiv-roformer", False, "PASS", None, "starting", id="arxiv-roformer-starting-then-ready"),
    pytest.param("arxiv-roformer", True, "FAIL", None, "ready", id="arxiv-roformer-True-FAIL"),
    pytest.param("llama-release", False, "UNKNOWN", None, "ready", id="llama-release-False-UNKNOWN"),
    pytest.param("llama-release", False, "PASS", "b101", "ready", id="llama-release-start-snapshot"),
    pytest.param("arxiv-roformer", False, "FAIL", None, "failed", id="mcp-init-failed"),
    pytest.param("arxiv-roformer", False, "FAIL", None, "missing-tool", id="mcp-tool-missing"),
    pytest.param("arxiv-roformer", False, "FAIL", None, "absent", id="mcp-server-absent"),
    pytest.param("arxiv-roformer", False, "FAIL", None, "http-error", id="mcp-status-http-error"),
])
def test_strata_mcp_research_runs_owned_and_judges_returned_sources(
        queue, monkeypatch, worker_model, judge_kind, cite_only_argument, expected, snapshot, startup):
    import strata_queue
    from scripts import idle_local_ai_checks as judge, mcp_guard_proxy

    runtime = strata_queue.runtime
    mcp = subject.strata_mcp_research
    profile = queue.path.parent / "prepared.json"
    package = queue.path.parent / "search package"
    entry = package / "bin" / "mcp.js"
    entry.parent.mkdir(parents=True)
    entry.touch()
    monkeypatch.setenv("DEVENV_FREE_SEARCH_MCP", str(package))
    monkeypatch.setattr(mcp.shutil, "which", lambda name: "node.exe" if name == "node" else None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-placeholder")
    monkeypatch.setenv("MCP_DEEPSEEK_FETCH_URL", "https://example.org/fetch")
    base = {"args": ["--native", "model.gguf"], "host": "127.0.0.1", "open_browser": True,
            "mcpServers": {"old": {"command": "unused"}}, "mcp": {"max_rounds": 8}}
    subject.json_write(profile, base)
    events = []
    monkeypatch.setattr(runtime, "select_variant", lambda name: "test-variant")
    monkeypatch.setattr(runtime, "admission_requirements", lambda name: (5, 5))
    monkeypatch.setattr(subject.gpu_run, "memory_headroom", lambda: (100, 100))
    monkeypatch.setattr(runtime, "paths", lambda name: (queue.path.parent, profile.parent / "model.gguf"))
    monkeypatch.setattr(runtime, "require_model_files", lambda model, name: events.append("weights"))
    monkeypatch.setattr(runtime, "prepared_profile", lambda home, model, name: "launch-general")
    monkeypatch.setattr(runtime, "profile_config_path", lambda home, name: profile)
    monkeypatch.setattr(strata_queue, "verify_owned_worker", lambda: events.append("owned"))
    monkeypatch.setattr(strata_queue, "verify_owned_listener", lambda port: 42)

    @contextmanager
    def probe():
        yield SimpleNamespace(bind=lambda address: events.append(address))

    monkeypatch.setattr(mcp, "socket", SimpleNamespace(socket=probe))
    monkeypatch.setattr(mcp, "time", SimpleNamespace(monotonic=subject.time.monotonic, sleep=lambda _: None))

    def launch(command, *, env, creationflags, stdin):
        assert events[0] == "acquire"
        assert command[2:4] == ["serve", "--config"]
        config_path = Path(command[-1])
        assert config_path.parent.parent == queue.path.parent
        assert creationflags == runtime.FLAGS and stdin == subprocess.DEVNULL
        assert env["NO_PROXY"] == "*" and "STRATA_API_KEY" not in env and "DEEPSEEK_API_KEY" not in env
        assert "MCP_DEEPSEEK_FETCH_URL" not in env
        config = subject.json_read(config_path)
        assert config["args"] == base["args"] and config["open_browser"] is False
        assert (config["host"], config["port"], config["parallel"]) == ("127.0.0.1", runtime.PORT, 1)
        guard = config_path.with_name("mcp-guard.json")
        assert config["mcp_servers"] == {"free": {
            "command": sys.executable, "args": ["-I", "-B", mcp_guard_proxy.__file__, str(guard)],
        }}
        assert subject.json_read(guard)["command"] == ["node.exe", str(entry.resolve())]
        assert "MCP_DEEPSEEK_FETCH_URL" not in config_path.read_text(encoding="utf-8") + guard.read_text(encoding="utf-8")
        assert "mcpServers" not in config and "api_key" not in config
        assert config["mcp"] == {"max_rounds": 16, "max_result_chars": 12000}
        assert not (config_path.parent / "research-workspace.json").exists()
        events.append("launch")
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(mcp, "subprocess", SimpleNamespace(Popen=launch, DEVNULL=subprocess.DEVNULL))
    unreturned = "https://arxiv.org/html/2309.02612"
    if judge_kind == "llama-release":
        value, source = "b101", "https://github.com/ggml-org/llama.cpp/releases/tag/b101"
    else:
        value, source = "2309.02612", "https://arxiv.org/abs/2309.02612"
    answer = {"answer": value, "sources": [unreturned if cite_only_argument else source]}
    trace = [
        {"event": "call", "id": "1", "name": "free__web_search", "arguments": {"query": unreturned}},
        {"event": "result", "id": "1", "ok": True, "text": f"URL: {unreturned}\nStatus: 200\n\nSnippet"},
        {"event": "call", "id": "2", "name": "free__web_fetch", "arguments": {"url": source}},
        {"event": "result", "id": "2", "ok": True, "text": f"URL: {source}\nStatus: 200\n\npage"},
    ]
    trial = next(item for item in BUNDLED_JOBS if item["id"] == f"research-{judge_kind}-mcp")

    def open_request(request, *, timeout):
        assert request.full_url.startswith(runtime.URL + "/")
        assert request.get_header("Content-type") == "application/json"
        assert all(name.lower() not in ("origin", "authorization") for name, _ in request.header_items())
        route = request.full_url.removeprefix(runtime.URL)
        events.append(route)
        if route == "/health":
            return BytesIO(b"{}")
        if route == "/mcp":
            free = {"name": "free", "transport": "stdio", "status": "ready", "error": None, "tools": [
                {"name": "free__web_search", "tool": "web_search"},
                {"name": "free__web_fetch", "tool": "web_fetch"},
            ]}
            if startup == "starting" and events.count("/mcp") == 1:
                free.update(status="starting", tools=[])
            elif startup == "failed":
                free.update(status="failed", error="Node initialization failed", tools=[])
            elif startup == "missing-tool":
                free["tools"].pop()
            elif startup == "http-error":
                raise HTTPError(request.full_url, 500, "Unavailable", {}, BytesIO(b""))
            return BytesIO(json.dumps({"servers": [] if startup == "absent" else [free]}).encode())
        if route == "/v1/models":
            return BytesIO(b'{"data": [{"id": "local-model"}]}')
        assert route == "/v1/chat/completions" and timeout == 3600
        body = json.loads(request.data)
        message, = body["messages"]
        assert message["role"] == "user" and trial["input"]["prompt"] in message["content"]
        assert trial["input"]["answer_format"] in message["content"]
        assert ("Use free__web_search to find pages, then read each page you cite with free__web_fetch, "
                "one URL per call. Only pages you read with free__web_fetch in this run qualify as sources."
                in message["content"])
        assert "only the JSON answer in your final message" in message["content"]
        assert body["model"] == "local-model" and body["max_tokens"] == 2048
        assert body["strata_mcp"] is True and body["stream"] is False and "response_format" not in body
        reply = {"choices": [{"message": {"content": json.dumps(answer), "strata_mcp": trace},
                              "finish_reason": "stop"}], "usage": {"total_tokens": 120}}
        return BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(runtime.urllib.request, "urlopen", open_request)

    api_calls = []

    def judge_api(url):
        assert judge_kind == "llama-release" and url == f"{judge.LLAMA_RELEASES}/latest"
        api_calls.append(events[-1])
        if snapshot is not None and api_calls == ["/mcp"]:
            return {"tag_name": snapshot}
        raise TimeoutError

    monkeypatch.setattr(judge, "public_json", judge_api)

    def check(work, job, checkpoint, result):
        assert events[-1] == "release"
        output, = job["outputs"]
        assert json.loads((work / "copy" / output).read_text(encoding="utf-8")) == answer
        with monkeypatch.context() as inside:
            inside.chdir(work / "copy")
            result.exit_code = judge.research_check(judge_kind, output)

    queue.add(trial)
    run = runner(queue, events=events, model=worker_model, check=check)
    assert run.run_job(queue.jobs()[0]) == expected
    record, = queue.records()
    setup = ["acquire", "owned", "weights", ("127.0.0.1", runtime.PORT), "launch", "/health", "/mcp"]
    assert subject.json_read(profile) == base
    startup_errors = {
        "failed": "Strata MCP free server failed to become ready",
        "missing-tool": "Strata MCP free server did not register free__web_search and free__web_fetch",
        "absent": "Strata MCP status did not list the free server",
        "http-error": "Strata MCP status request failed",
    }
    if startup in startup_errors:
        assert events == setup + ["release"]
        assert record["reason"] == startup_errors[startup] and record["run_started_at"] is None
        assert record["judge"]["exit_code"] is None and record["patch"] is None
        return
    if startup == "starting":
        setup += ["/health", "/mcp"]
    assert events == setup + ["/v1/models", "/v1/chat/completions", "release"]
    assert record["engine"] == f"strata-mcp@{runtime.PIN['engine']}"
    assert record["fetched_urls"] == [source] and record["search_completed"]
    assert record["tool_calls"] == {"free__web_search": 1, "free__web_fetch": 1}
    assert json.loads(record["raw_output"]) == answer and record["tokens"] == 120
    assert datetime.fromisoformat(record["run_started_at"]).utcoffset().total_seconds() == 0
    if judge_kind == "llama-release":
        assert api_calls == ["/mcp", "release"]
        assert record["latest_at_start"] == snapshot
        assert record["judge"]["exit_code"] == (subject.JUDGE_UNKNOWN if snapshot is None else 0)
    else:
        assert not api_calls and "latest_at_start" not in record
    assert bool(list(queue.patches.glob("*.patch"))) == (expected == "PASS")


@pytest.mark.parametrize("tool", ["free__research", "free__web_fetch"])
@pytest.mark.parametrize("encoded", [False, True])
def test_strata_mcp_research_fails_sent_leaks_and_redacts_records(queue, monkeypatch, worker_model, tool, encoded):
    from scripts import dsh_local

    username = "Private Operator"
    monkeypatch.setenv("USERNAME", username)
    spelling = quote_plus(username) if encoded else username
    source = f"https://example.org/?q={spelling}"
    answer = {"answer": username, "sources": [source]}
    # Exercise both nested argument values and keys. A failed fetch can leak too.
    arguments = {"queries": [spelling]} if tool == "free__research" else {spelling: "public"}
    events = [
        {"event": "call", "id": "search", "name": "free__web_search", "arguments": {"query": "public"}},
        {"event": "result", "id": "search", "ok": True, "text": json.dumps({"results": [{"url": source}]})},
        {"event": "call", "id": "leak", "name": tool, "arguments": arguments},
        {"event": "result", "id": "leak", "ok": False, "text": "Tool failed"},
        {"event": "call", "id": "read", "name": "free__web_fetch", "arguments": {"url": source}},
        {"event": "result", "id": "read", "ok": True, "text": f"URL: {source}\nStatus: 200\n\npage"},
    ]

    def complete(*args, **kwargs):
        message = {"strata_mcp": events}
        return SimpleNamespace(text=json.dumps(answer), raw={"choices": [{"message": message}]}, usage={})

    @contextmanager
    def session(job, *, mcp_work):
        yield job["engine"], job["model"], "unused", complete, {}
        receipt = subject.json_read(mcp_work / "receipt.json")
        assert username not in json.dumps(receipt) and spelling not in json.dumps(receipt)
        assert not (mcp_work / "candidate.patch").exists()

    monkeypatch.setattr(subject, "model_session", session)
    queue.add(next(item for item in BUNDLED_JOBS if item["id"] == "research-arxiv-roformer-mcp"))
    run = runner(queue, events=[], model=worker_model,
                 check=lambda *_: pytest.fail("a trial with a sent leak reached its judge"))
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == (dsh_local.SEARCH_PATH_LEAK if tool == "free__research" else dsh_local.FETCH_PATH_LEAK)
    assert record["fetched_urls"] == [source.replace(spelling, "[redacted]")]
    assert record["tool_calls"] == ({"free__web_search": 1, "free__web_fetch": 1, tool: 1}
                                    if tool == "free__research" else
                                    {"free__web_search": 1, "free__web_fetch": 2})
    assert record["search_completed"] and not record["requeued"]
    assert record["patch"] is None and record["judge"]["exit_code"] is None
    assert spelling not in json.dumps(record) and "[redacted]" in record["raw_output"]
    assert not queue.jobs()


@pytest.mark.parametrize("outcome", ["timeout", "blocked-timeout", "blocked-reply"])
def test_strata_mcp_records_available_metadata_without_a_tool_trace(queue, monkeypatch, worker_model, outcome):
    from scripts import mcp_guard_proxy

    @contextmanager
    def session(job, *, mcp_work):
        def complete(*args, **kwargs):
            if outcome.startswith("blocked"):
                (mcp_work / mcp_guard_proxy.BLOCK_FILE).touch()
            if outcome.endswith("timeout"):
                raise TimeoutError
            message = {"content": "{}"}
            return SimpleNamespace(text="{}", raw={"choices": [{"message": message}]}, usage={})

        yield "strata-mcp@test", job["model"], "unused", complete, {}

    monkeypatch.setattr(subject, "model_session", session)
    monkeypatch.setattr(subject, "latest_version", lambda kind: "b101")
    queue.add(next(item for item in BUNDLED_JOBS if item["id"] == "research-llama-release-mcp"))
    run = runner(queue, events=[], model=worker_model,
                 check=lambda *_: pytest.fail("a timed-out or blocked trial reached its judge"))
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == ("model timeout" if outcome == "timeout" else mcp_guard_proxy.BLOCK_REASON)
    assert record["engine"] == "strata-mcp@test" and record["patch"] is None
    assert record["run_started_at"] and record["latest_at_start"] == "b101"
    assert record["tool_calls"] == {} and record["fetched_urls"] == []
    assert not record["requeued"] and not queue.jobs()


def test_strata_mcp_owner_return_preserves_the_proxy_block(queue):
    from scripts import mcp_guard_proxy

    queue.add(next(item for item in BUNDLED_JOBS if item["id"] == "research-arxiv-roformer-mcp"))
    current = subject.InputReading(1, 305)

    def model(work, checkpoint):
        nonlocal current
        (work / mcp_guard_proxy.BLOCK_FILE).touch()
        current = subject.InputReading(2, 0)
        checkpoint()

    run = runner(queue, events=[], read_input=lambda: current, model=model,
                 check=lambda *_: pytest.fail("an interrupted blocked trial reached its judge"))
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == mcp_guard_proxy.BLOCK_REASON and not record["requeued"]
    assert not queue.jobs() and not list(queue.patches.glob("*.patch"))


@pytest.mark.parametrize("encoding", ["plain", "json", "plus", "slash", "backslash", "double",
                                      "literal-plus", "mixed-plus"])
def test_strata_mcp_redacts_final_answer_before_generating_patch(queue, monkeypatch, worker_model, encoding):
    from scripts import idle_local_ai_checks as judge

    queue_dir = queue.path.parent / "Private+ Workspace+ Archive"
    queue_dir.mkdir()
    queue = subject.Queue(queue_dir)
    username = "Private+ Operator+"
    monkeypatch.setenv("USERNAME", username)
    url = "https://arxiv.org/abs/2309.02612"
    trace = [
        {"event": "call", "id": "1", "name": "free__web_fetch", "arguments": {"url": url}},
        {"event": "result", "id": "1", "ok": True, "text": f"URL: {url}\nStatus: 200\n\npage"},
    ]
    def encode(value):
        if encoding in {"plus", "slash", "backslash"}:
            return quote_plus(value, safe="/\\")
        if encoding == "double":
            return quote_plus(quote_plus(value))
        if encoding in {"literal-plus", "mixed-plus"}:
            encoded = quote(value, safe="+")
            return encoded.replace("+", "%2B", 1) if encoding == "mixed-plus" else encoded
        return value

    spelling = encode(username)
    prefix = "https://example.org/?q="
    suffix = "&topic=C%2B%2B+audio"
    redacted_query = f"{prefix}[redacted]{suffix}"
    expected = {"answer": "2309.02612", "sources": [url], "[redacted]": redacted_query, "operator": redacted_query}
    private_fragments = [username, spelling]

    @contextmanager
    def session(job, *, mcp_work):
        def complete(*args, **kwargs):
            path = {
                "slash": quote(mcp_work.as_posix(), safe=""),
                "backslash": quote(mcp_work.as_posix().replace("/", "\\"), safe=""),
            }.get(encoding, encode(str(mcp_work)))
            private_fragments.extend((path, str(mcp_work)))
            text = json.dumps({"answer": "2309.02612", "sources": [url], spelling: f"{prefix}{path}{suffix}",
                               "operator": f"{prefix}{spelling}{suffix}"})
            if encoding == "json":
                escaped = r"\u0050rivate+ Operator+"
                text = text.replace(username, escaped)
                private_fragments.append(escaped)
            return SimpleNamespace(text=text,
                                   raw={"choices": [{"message": {"strata_mcp": trace}}]}, usage={})

        yield "strata-mcp@test", job["model"], "unused", complete, {}

    def check(work, job, checkpoint, result):
        output, = job["outputs"]
        assert subject.json_read(work / "copy" / output) == expected
        with monkeypatch.context() as inside:
            inside.chdir(work / "copy")
            result.exit_code = judge.research_check("arxiv-roformer", output)
        result.stdout = f"Checked by {username}"

    monkeypatch.setattr(subject, "model_session", session)
    queue.add(next(item for item in BUNDLED_JOBS if item["id"] == "research-arxiv-roformer-mcp"))
    assert runner(queue, events=[], model=worker_model, check=check).run_job(queue.jobs()[0]) == "PASS"
    record, = queue.records()
    saved, = queue.patches.glob("*.patch")
    assert json.loads(record["raw_output"]) == expected
    assert saved.read_bytes() == record["patch"].encode()
    assert expected["[redacted]"] in record["patch"]
    for stored in (record["raw_output"], record["patch"], saved.read_text(encoding="utf-8"),
                   queue.history.read_text(encoding="utf-8")):
        assert all(private not in stored for private in private_fragments)


def test_released_span_evaluation_records_length_stop_before_judging(queue, monkeypatch, worker_model):
    trial = next(job for job in BUNDLED_JOBS if job["id"] == "released-span-evaluation")
    trial = dict(trial, engine="llama.cpp", model="ornith-1.0-9b")

    def complete(*args, **kwargs):
        return SimpleNamespace(text="", raw={"choices": [{"finish_reason": "length"}]}, usage={})

    @contextmanager
    def session(chosen):
        yield chosen["engine"], chosen["model"], "unused", complete, {}

    monkeypatch.setattr(subject, "model_session", session)
    queue.add(trial)
    run = runner(queue, events=[], model=worker_model,
                 check=lambda *_: pytest.fail("a length stop reached the judge"))

    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == "model stopped before completing its output ('length')"
    assert record["raw_output"] == ""
    assert record["judge"]["exit_code"] is None


@pytest.mark.parametrize("engine", ["strata", "llama.cpp"])
@pytest.mark.parametrize("body", [
    b'{"error":"structured_output_failed"}',
    b'{"error":"structured_output_failed",\r\n"detail":"\xff' + "\u3042".encode() * 2050 + b'"}',
    b"",
], ids=["json", "long-multiline-with-invalid-utf8", "empty"])
def test_worker_records_http_error_body(queue, monkeypatch, worker_model, engine, body):
    from scripts import local_llm

    requests = []

    def fail_request(request, **kwargs):
        requests.append(request)
        raise HTTPError("http://127.0.0.1/private", 502, "Bad Gateway", {}, BytesIO(body))

    if engine == "strata":
        monkeypatch.syspath_prepend(str(subject.ROOT / "scripts"))
        import strata_queue

        def request(route, body=None, **kwargs):
            if route == "/v1/models":
                return {"data": [{"id": "fake-model"}]}
            return fail_request(route)

        monkeypatch.setattr(strata_queue.runtime, "request", request)
        monkeypatch.setattr(strata_queue, "verify_owned_listener", lambda port: 1)
        complete = strata_queue.complete
    else:
        monkeypatch.setattr(local_llm, "_local_open", fail_request)
        complete = local_llm.complete

    @contextmanager
    def session(chosen):
        yield engine, "fake-model", "http://127.0.0.1/v1", complete, {}

    monkeypatch.setattr(subject, "model_session", session)
    queue.add(job(engine=engine))
    run = runner(queue, events=[], model=worker_model,
                 check=lambda *_: pytest.fail("an HTTP error reached the judge"))
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    decoded = body.decode("utf-8", errors="replace")
    assert record["error_body"] == decoded[:2000]
    summary = decoded[:160].replace("\r\n", " ")
    assert record["reason"] == (f"model error (HTTP 502): {summary}" if body else "model error (HTTP 502)")
    assert not record["requeued"]
    assert queue.jobs() == []
    assert len(requests) == 1


def test_worker_saves_bounded_raw_output_before_rejecting_it(queue, monkeypatch, worker_model):
    raw_output = "xy" + "あ" * subject.RAW_OUTPUT_LIMIT
    prompt_sizes = []

    def complete(url, messages, schema, *, max_tokens, extra):
        prompt_sizes.append(sum(len(message["content"].encode("utf-8")) for message in messages))
        return SimpleNamespace(text=raw_output, raw={}, usage={"total_tokens": 42})

    @contextmanager
    def session(chosen):
        yield "fake-engine@1", "fake-model@1", "unused", complete, {}

    monkeypatch.setattr(subject, "model_session", session)
    queue.add(job())
    run = runner(queue, events=[], model=worker_model)
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == "invalid model output (JSONDecodeError)"
    assert (record["engine"], record["model"], record["tokens"]) == ("fake-engine@1", "fake-model@1", 42)
    assert record["prompt_bytes"] == prompt_sizes[0]
    assert record["raw_output_truncated"]
    assert record["raw_output"] == "xy" + "あ" * ((subject.RAW_OUTPUT_LIMIT - 2) // 3)
    assert record["patch"] is None


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects required")
def test_owned_judge_process_runs_in_its_temporary_copy(tmp_path):
    code = "from pathlib import Path; Path('judge.txt').write_text('ran in the copy')"
    assert subject.run_owned([sys.executable, "-I", "-B", "-c", code], tmp_path, lambda: None, timeout=10) == 0
    assert (tmp_path / "judge.txt").read_text() == "ran in the copy"


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects required")
@pytest.mark.parametrize("timeout", [False, True])
def test_judge_exit_code_and_both_output_tails_are_saved(queue, timeout):
    trial = job()
    code = (
        "import sys\n"
        "for i in range(240):\n"
        "    print(f'out {i}')\n"
        "    print(f'err {i}', file=sys.stderr)\n"
    )
    code += "import time; time.sleep(30)\n" if timeout else "sys.exit(7)\n"
    trial["check"] = {"argv": ["{python}", "-I", "-B", "-u", "-c", code]}
    if timeout:
        trial["check_seconds"] = 2

    def model(work, checkpoint):
        (work / "copy").mkdir()
        return draft(work, checkpoint)

    queue.add(trial)
    run = runner(queue, events=[], model=model, check=subject.check_command)
    assert run.run_job(queue.jobs()[0]) == "FAIL"
    record, = queue.records()
    assert record["reason"] == ("judge timeout" if timeout else "judge exited with code 7")
    assert record["judge"]["exit_code"] == (1 if timeout else 7)
    assert record["judge"]["stdout"].splitlines() == [f"out {i}" for i in range(40, 240)]
    assert record["judge"]["stderr"].splitlines() == [f"err {i}" for i in range(40, 240)]


def test_patch_applies_to_original_files_and_adds_new_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "draft.txt").write_bytes(b"unchanged line\r\nold text without newline")
    work = tmp_path / "work"
    work.mkdir()
    trial = job()
    trial["outputs"].append("added/new.txt")
    subject.copy_inputs(trial, work, repo)
    answer = {"files": {"draft.txt": "unchanged line\nnew text without newline", "added/new.txt": "new file\n"}}
    subject.write_candidate(work, trial["outputs"], json.dumps(answer))
    patch = work / "candidate.patch"
    assert (repo / "draft.txt").read_bytes() == b"unchanged line\r\nold text without newline"
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is required for patch creation")
    subprocess.run([git, "-c", "core.autocrlf=false", "apply", str(patch)], cwd=repo, check=True,
                   capture_output=True, creationflags=subject.dev_launch.creation_flags())
    for name in trial["outputs"]:
        assert (repo / name).read_bytes() == (work / "copy" / name).read_bytes()


@pytest.mark.parametrize("name", ["../file", "C:/file", ".STATE/file", "a/..", "a/aux.txt", "//server/file"])
def test_rejects_paths_outside_the_temporary_copy(name):
    trial = job()
    trial["outputs"] = [name]
    with pytest.raises(ValueError):
        subject.validate(trial)


@pytest.mark.parametrize("name", ["CON", "PrN", "AUX", "nul"] + [
    f"{prefix}{number}" for prefix in ("cOm", "LpT") for number in range(1, 10)
])
def test_path_list_rejects_windows_devices_in_any_component(name):
    with pytest.raises(ValueError):
        subject.path_list([name])
    with pytest.raises(ValueError):
        subject.path_list([f"scripts/{name}.tar.gz/file.py"])


@pytest.mark.parametrize("name", ["scripts/NUL .txt", "scripts/name ", "scripts/name."])
def test_path_list_rejects_devices_with_padded_stems_and_trailing_spaces_or_dots(name):
    with pytest.raises(ValueError):
        subject.path_list([name])


def test_path_list_accepts_regular_names_similar_to_windows_devices():
    names = ["scripts/console.py", "scripts/AUXiliary.py", "scripts/COM0.txt", "scripts/LPT10.txt", "scripts/.NUL"]
    assert subject.path_list(names) == names



BUNDLED_JOBS = subject.json_read(subject.SEEDS)


def run_bundled_judge(job, tmp_path, files):
    subject.copy_inputs(job, tmp_path, subject.ROOT)
    subject.write_candidate(tmp_path, job["outputs"], json.dumps({"files": files}))
    keys = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC"}
    env = {key: value for key, value in os.environ.items() if key.upper() in keys}
    env.update({key: str(tmp_path) for key in ("TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "USERPROFILE")})
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    argv = [sys.executable if arg == "{python}" else arg for arg in job["check"]["argv"]]
    if argv[1:4] == ["-B", "-m", "pytest"]:
        # The test interpreter can load pytest from a separately supplied site-packages.
        env.update(PYTHONPATH=str(Path(pytest.__file__).resolve().parents[1]), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    return subprocess.run(argv, cwd=tmp_path / "copy", env=env, capture_output=True, text=True, timeout=120,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


@pytest.mark.parametrize("job", [job for job in BUNDLED_JOBS if "argv" in job["check"]], ids=lambda job: job["id"])
def test_bundled_judges_import_inside_the_trial_copy(job, tmp_path):
    # Use the current files (or an empty file) as the candidate without the caller's checkout on sys.path.
    files = {name: (subject.ROOT / name).read_text(encoding="utf-8") if (subject.ROOT / name).exists() else ""
             for name in job["outputs"]}
    result = run_bundled_judge(job, tmp_path, files)
    assert "ModuleNotFoundError" not in result.stderr and "ImportError" not in result.stderr, result.stderr
    assert "FileNotFoundError" not in result.stderr, result.stderr


@pytest.mark.parametrize(("trial_id", "function"), [
    ("native-usage-function", "native_observations"),
    ("ledger-ingest-function", "ingest"),
])
@pytest.mark.parametrize("body", ["original", "stub", "broken"])
def test_function_draft_judge_checks_the_candidate_in_the_trial_copy(trial_id, function, body, tmp_path):
    trial = next(job for job in BUNDLED_JOBS if job["id"] == trial_id)
    output, = trial["outputs"]
    template_path, = trial["input"]["files"]
    original = (subject.ROOT / output).read_text(encoding="utf-8")
    template = (subject.ROOT / template_path).read_text(encoding="utf-8")
    target = next(node for node in ast.parse(original).body
                  if isinstance(node, ast.FunctionDef) and node.name == function)
    lines = original.splitlines(keepends=True)
    start, end = target.body[0].end_lineno, target.end_lineno
    assert ast.get_docstring(target)
    assert template == "".join([*lines[:start], "    raise NotImplementedError\n", *lines[end:]])
    candidate = {"original": original, "stub": template,
                 "broken": "".join([*lines[:start], "    return []\n", *lines[end:]])}[body]

    result = run_bundled_judge(trial, tmp_path, {output: candidate})
    assert result.returncode == (0 if body == "original" else 1), result.stdout + result.stderr
    assert ("passed" if body == "original" else "failed") in result.stdout


@pytest.mark.parametrize(("replacement", "error"), [
    pytest.param({}, None, id="complete"),
    pytest.param({"noninteger": "with self.assertRaises(ValueError):\n    version_tuple('1.x')\n"},
                 None, id="noninteger-at-end"),
    pytest.param({"valid": ""}, "drops trailing components", id="no-valid-case"),
    pytest.param({"valid": "self.assertEqual(len(version_tuple('12.3.4')), 3)\n"},
                 "reorders components", id="length-only"),
    pytest.param({"valid": "self.assertEqual(version_tuple('1.2.3')[-1], 3)\n"},
                 "changes the first component", id="last-component-only"),
    pytest.param({"valid": "version = version_tuple('1.2.3')\nself.assertEqual((version[0], version[-1]), (1, 3))\n"},
                 "changes the middle component", id="first-and-last-only"),
    pytest.param({"valid": "self.assertEqual(version_tuple('1.2.3')[:2], (1, 2))\n"},
                 "changes the last component", id="first-and-middle-only"),
    pytest.param({"valid": "self.assertEqual(version_tuple.__name__, 'version_tuple')\n"},
                 "drops trailing components", id="name-only"),
    pytest.param({"empty": ""}, "ignores empty components", id="no-empty-case"),
    pytest.param({"empty": "with self.assertRaises(ValueError):\n    version_tuple('1.')\n"},
                 "ignores empty components", id="trailing-empty-only"),
    pytest.param({"empty": "with self.assertRaises(ValueError):\n    version_tuple('.1')\n"},
                 "ignores empty components", id="leading-empty-only"),
    pytest.param({"noninteger": ""}, "accepts noninteger components", id="no-noninteger-case"),
    pytest.param({"noninteger": "with self.assertRaises(ValueError):\n    version_tuple('x')\n"},
                 "accepts noninteger components", id="single-noninteger-only"),
    pytest.param({"noninteger": "with self.assertRaises(ValueError):\n    version_tuple('1.2.3.4')\n"},
                 "Draft tests failed against the original version_tuple", id="bad-assertion"),
])
def test_version_tests_judge_checks_behavior(replacement, error, tmp_path):
    result = run_version_tests_judge(tmp_path, replacement)
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1, result.stderr
        assert error in result.stderr, result.stderr


def run_version_tests_judge(tmp_path, replacement, preamble=""):
    job = next(job for job in BUNDLED_JOBS if job["id"] == "version-tests")
    checks = {
        "valid": "self.assertEqual(version_tuple(' +12.3.-4 '), (12, 3, -4))\n",
        "empty": "with self.assertRaises(ValueError):\n    version_tuple('12..4')\n",
        "noninteger": "with self.assertRaises(ValueError):\n    version_tuple('12.x.4')\n",
    }
    checks.update(replacement)
    draft = (
        preamble
        + "import unittest\n"
        "from scripts.strata_pin import version_tuple\n\n"
        "class VersionTests(unittest.TestCase):\n"
        "    def test_versions(self):\n"
        + indent("".join(checks.values()), " " * 8)
    )
    return run_bundled_judge(job, tmp_path, {job["outputs"][0]: draft})


def test_version_tests_judge_loads_dataclass_with_postponed_annotations(tmp_path):
    preamble = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Case:\n"
        "    text: str\n"
        "    expected: tuple[int, ...]\n\n"
    )
    valid = "case = Case('1.2.3', (1, 2, 3))\nself.assertEqual(version_tuple(case.text), case.expected)\n"
    result = run_version_tests_judge(tmp_path, {"valid": valid}, preamble)
    assert result.returncode == 0, result.stderr
