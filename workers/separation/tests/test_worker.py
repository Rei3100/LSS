from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Thread

import numpy as np
import pytest
import soundfile as sf

from an_separation.control import Cancelled, JobControl
from an_separation.models import ModelAssetError, ModelRegistry

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def arguments(tmp_path):
    source = tmp_path / "synthetic.wav"
    rate = 8_000
    tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(rate * 5) / rate)
    sf.write(source, np.column_stack((tone, tone * 0.7)), rate, subtype="PCM_24")
    models = tmp_path / "models"
    models.mkdir()
    data = b"synthetic model fixture"
    (models / "tagger.bin").write_bytes(data)
    (models / "fixture.toml").write_text(
        f"""schema = 1
[models.panns_cnn14]
path = "tagger.bin"
source_url = "https://example.invalid/model"
revision = "fixture"
sha256 = "{hashlib.sha256(data).hexdigest()}"
size = {len(data)}
licence = "Test fixture"
config = "Fake"
""", encoding="utf-8")
    return source, tmp_path / "published", models


@contextmanager
def worker(models, *, mode="normal", fake=True):
    target = ["tests/fake_worker.py"] if fake else ["-m", "an_separation"]
    args = [sys.executable, "-B", *target, "--models-dir", str(models)]
    env = {**os.environ, "AN_SEPARATION_TEST_MODE": mode}
    with subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        lines = Queue()

        def collect():
            for line in process.stdout:
                lines.put(line)
            lines.put(b"")

        Thread(target=collect, daemon=True).start()

        def send(op, id_="job", **fields):
            data = json.dumps({"v": 1, "op": op, "id": id_, **fields}, ensure_ascii=False)
            process.stdin.write((data + "\n").encode("utf-8"))
            process.stdin.flush()

        def receive(predicate):
            while True:
                raw = lines.get(timeout=15)
                assert raw, "Worker closed stdout before the expected event"
                event = json.loads(raw)
                assert event["v"] == 1
                if predicate(event):
                    return event

        try:
            yield process, send, receive
        finally:
            if not process.stdin.closed:
                process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def submit(send, args, *sounds):
    source, out, _ = args
    send("extract", input=str(source), output_dir=str(out), sounds=list(sounds))


def terminal(event):
    return event["type"] == "result" and event["id"] == "job"


def test_protocol_round_trip_publishes_both_files_and_preserves_input(arguments):
    source, output, models = arguments
    original = source.read_bytes()
    with worker(models) as (process, send, receive):
        send("ping", "probe")
        assert receive(lambda event: event["id"] == "probe")["protocol_version"] == 1
        send("version", "version")
        assert receive(lambda event: event["id"] == "version")["version"]
        submit(send, arguments, "雨の音", "without rain")
        result = receive(terminal)
        assert result["status"] == "ok", result
        assert result["input_sha256"] == hashlib.sha256(original).hexdigest()
        items = result["items"]
        assert [item["status"] for item in items] == ["done", "done"]
        assert items[1]["removal_status"] == "removed"
        names = [item["files"][0] for item in items]
        assert set(names) == {file.name for file in output.iterdir()}
        source_data, rate = sf.read(source, always_2d=True)
        extracts, remainder = [sf.read(output / name, always_2d=True) for name in names]
        assert extracts[1] == remainder[1] == rate
        np.testing.assert_allclose(extracts[0] + remainder[0], source_data, atol=3e-7)
        assert result["provenance"]["engines_used"]["models"]["panns_cnn14"]["model"]["revision"] == "fixture"
        process.stdin.close()
        assert process.wait(timeout=5) == 0
        diagnostics = process.stderr.read()
        assert b"Fake separator diagnostic" in diagnostics
        assert b"Fake native diagnostic" in diagnostics
    assert source.read_bytes() == original


def test_cancel_during_long_job_discards_an_already_staged_file(arguments):
    source, output, models = arguments
    original = source.read_bytes()
    with worker(models, mode="cancel") as (_, send, receive):
        submit(send, arguments, "rain", "piano")
        receive(lambda event: event.get("provider") == "fake-piano")
        assert not output.exists()
        assert len(list(output.parent.glob(".an-separation-*/publish/*.flac"))) == 1
        send("extract", "concurrent", input=str(source), output_dir=str(output), sounds=["rain"])
        assert receive(lambda event: event["id"] == "concurrent")["code"] == "busy"
        send("cancel", "other")
        send("ping", "still-running")
        assert receive(lambda event: event["id"] == "still-running")["status"] == "ok"
        send("cancel")
        result = receive(terminal)
        assert result["status"] == "cancelled" and result["items"] == []
        assert not output.exists()
        assert not list(output.parent.glob(".an-separation-*"))
        submit(send, arguments, "rain")
        assert receive(terminal)["status"] == "ok"
    assert len(list(output.glob("*.flac"))) == 1
    assert not list(output.parent.glob(".an-separation-*"))
    assert source.read_bytes() == original


def test_error_discards_all_staged_results(arguments):
    source, output, models = arguments
    original = source.read_bytes()
    with worker(models, mode="error") as (_, send, receive):
        submit(send, arguments, "rain", "piano")
        result = receive(terminal)
        assert result["status"] == "error"
        assert result["code"] == "sound_extraction_failed"
    assert not output.exists()
    assert not list(output.parent.glob(".an-separation-*"))
    assert source.read_bytes() == original


def test_held_distinguishes_parent_evidence_from_verified_absence(arguments):
    _, output, models = arguments
    with worker(models, mode="held") as (_, send, receive):
        submit(send, arguments, "rain", "piano", "without rain")
        result = receive(terminal)
    assert result["status"] == "ok", result
    assert [item["status"] for item in result["items"]] == ["held", "none", "held"]
    assert result["items"][0]["decision"]["outcome"] == "not_extracted"
    assert result["items"][1]["decision"]["outcome"] == "absent"
    assert result["items"][2]["decision"]["outcome"] == "held"
    assert list(output.iterdir()) == []


def test_absent_removal_leaves_the_source_audio_unchanged(arguments):
    source, output, models = arguments
    with worker(models) as (_, send, receive):
        submit(send, arguments, "without piano")
        result = receive(terminal)
    assert result["status"] == "ok", result
    item = result["items"][0]
    assert item["removal_status"] == "unchanged"
    audio, rate = sf.read(output / item["files"][0], always_2d=True)
    expected, expected_rate = sf.read(source, always_2d=True)
    assert rate == expected_rate
    np.testing.assert_array_equal(audio, expected)


def test_real_entrypoint_runs_silence_without_models_or_torch(arguments):
    source, output, models = arguments
    sf.write(source, np.zeros((200, 1)), 8_000)
    with worker(models, fake=False) as (_, send, receive):
        submit(send, arguments, "vocals")
        result = receive(terminal)
    assert result["status"] == "ok", result
    assert result["items"][0]["status"] == "none"
    assert result["items"][0]["reason"] == "exact_digital_silence"
    assert list(output.iterdir()) == []


def test_existing_output_is_preserved(arguments):
    _, output, models = arguments
    output.mkdir()
    marker = output / "prior.txt"
    marker.write_text("existing result", encoding="utf-8")
    with worker(models) as (_, send, receive):
        submit(send, arguments, "rain")
        assert receive(terminal)["code"] == "invalid_job"
    assert {p.name for p in output.iterdir()} == {"prior.txt"}
    assert marker.read_text(encoding="utf-8") == "existing result"


def test_local_model_hash_is_checked(arguments):
    _, _, models = arguments
    assets = ModelRegistry(models, models / "fixture.toml").for_job(lambda: None)
    path = assets.resolve("panns_cnn14")
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ModelAssetError, match="SHA-256"):
        assets.resolve("panns_cnn14")


def test_cancel_commit_boundary():
    control = JobControl()
    control.cancel()
    with pytest.raises(Cancelled):
        control.commit(lambda: pytest.fail("Published after cancellation"))
    control = JobControl()
    committed = []
    control.commit(lambda: committed.append(True))
    control.cancel()
    control.checkpoint()
    assert committed == [True]
