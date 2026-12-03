from contextlib import contextmanager
import json
import os
import shutil
import subprocess
import sys

import pytest

from scripts import idle_local_ai as subject
from scripts import strata_ledger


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


def runner(queue, *, events, idle=300, busy=False, model=None, check=None, read_input=None):
    return subject.Runner(queue, queue.path.parent / "ledger.jsonl",
                          read_input=read_input or (lambda: subject.InputReading(1, idle)),
                          lease=FakeLease(events, busy=busy), model=model, check=check, admit=lambda: None)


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
    assert not run.ledger.exists() and not queue.patches.exists()
    assert not list(queue.path.parent.glob("idle-ai-*"))


def test_input_during_the_check_also_discards_and_requeues(queue):
    queue.add(job())
    trial, = queue.jobs()
    events = []
    initial = subject.InputReading(1, 305)
    current = initial

    def check(work, chosen, checkpoint):
        nonlocal current
        assert events[-1] == "release"
        current = subject.InputReading(2, 0)
        checkpoint()
        pytest.fail("check continued after new input")

    run = runner(queue, events=events, read_input=lambda: current, model=draft, check=check)
    assert run.run_job(trial) == "requeued"
    assert queue.jobs() == [trial] and not run.ledger.exists()
    assert not queue.patches.exists()


def draft(work, checkpoint):
    subject.json_write(work / "receipt.json", {"engine": "strata@1", "model": "fake@1", "tokens": 37})
    (work / "candidate.patch").write_bytes(b"draft that the judge received")
    return 0


def test_keeps_only_passing_patch_and_records_each_kind(queue, capsys):
    queue.add([job(), job("review"), job("test-draft", "llama.cpp")])
    first, second, third = queue.jobs()
    events = []

    def model(work, checkpoint):
        draft(work, checkpoint)
        if subject.json_read(work / "job.json")["engine"] == "llama.cpp":
            subject.json_write(work / "receipt.json", {"engine": "llama.cpp@1", "model": "fake@2", "tokens": 42})
        return 0

    def check(work, chosen, checkpoint):
        assert events[-1] == "release"
        (work / "candidate.patch").write_text("untrusted judge output", encoding="utf-8")
        return chosen["kind"] == "test-draft"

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

    queue.add(job("additional-kind"))
    subject.report(queue, run.ledger)
    output = capsys.readouterr().out
    assert "draft that the judge received" not in output
    assert "untrusted judge output" not in output
    assert "test-draft / llama.cpp@1: 1/1 passed (100.0%)" in output
    assert "review / strata@1: 0/1 passed (0.0%)" in output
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


def test_bundled_trials_seed_once_and_cover_all_kinds(tmp_path):
    queue = subject.Queue(tmp_path)
    jobs = queue.jobs()
    assert {item["kind"] for item in jobs} == set(subject.KINDS)
    for item in jobs:
        assert all((subject.ROOT / name).is_file() for name in item["input"]["files"] + item["copy_files"])
        work = tmp_path / item["trial"]
        work.mkdir()
        subject.copy_inputs(item, work, subject.ROOT)
    queue.finish(jobs[0]["trial"])
    assert queue.jobs() == jobs[1:]
    queue.add(jobs[0])
    assert queue.jobs()[-1]["trial"] != jobs[0]["trial"]


def test_schema_checks_compare_the_actual_trial_output(tmp_path):
    jobs = subject.Queue(tmp_path).jobs()
    for trial in (item for item in jobs if "schema" in item["check"]):
        work = tmp_path / trial["trial"]
        work.mkdir()
        subject.json_write(work / "job.json", trial)
        output = work / "copy" / trial["outputs"][0]
        output.parent.mkdir(parents=True)
        subject.json_write(output, trial["check"]["schema"]["const"])
        assert subject.schema_worker(work) == 0
        subject.json_write(output, {})
        assert subject.schema_worker(work) == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects required")
def test_owned_judge_process_runs_in_its_temporary_copy(tmp_path):
    code = "from pathlib import Path; Path('judge.txt').write_text('ran in the copy')"
    assert subject.run_owned([sys.executable, "-I", "-B", "-c", code], tmp_path, lambda: None, timeout=10) == 0
    assert (tmp_path / "judge.txt").read_text() == "ran in the copy"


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
