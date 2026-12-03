from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import subprocess
import sys
from threading import Thread

import numpy as np
import pytest
import soundfile as sf

from an_separation.control import Cancelled, JobControl
from an_separation import audio_input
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
    startup = ["--probe-only"] if models is None else ["--models-dir", str(models)]
    args = [sys.executable, "-B", *target, *startup]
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


@pytest.mark.parametrize(("audio", "expected"), [
    ([(2, "", {})], 0),
    ([(6, "", {"default": 1}), (2, "", {})], 1),
    ([(2, "M&E", {"default": 1}), (2, "Final Mix", {})], 1),
    ([(2, "Ｍ＆Ｅ音声", {}), (2, "M and E Mix", {"default": 1}), (2, "Final Mix", {})], 2),
    ([(2, "", {}), (2, "", {"default": 1})], "ambiguous_stereo_mix"),
    ([(2, "Stereo", {"default": 1}), (2, "Final Mix Minus Dialogue", {})], 0),
    ([(2, "Final Mix (Stereo)", {}), (2, "", {"default": 1})], 0),
    ([(2, "", {}), (2, "Final Mix SFX", {})], "ambiguous_stereo_mix"),
    ([(2, "Final Mix (English)", {}), (2, "", {})], 0),
    ([(2, "Final Mix No-Dialogue", {})], "no_eligible_stereo_mix"),
    ([(2, "Music-only", {})], "no_eligible_stereo_mix"),
    ([(2, "", {"default": 1}), (2, "Final Mix", {})], 1),
    ([(2, "主音声", {}), (2, "", {"default": 1})], 0),
    ([(2, "Final Mix", {}), (2, "Main Mix", {"default": 1})], "ambiguous_stereo_mix"),
    ([(2, "", {}), (2, "", {})], "ambiguous_stereo_mix"),
    ([(2, "", {"default": 1}), (2, "", {"default": 1})], "ambiguous_stereo_mix"),
    ([(2, "Director Commentary", {}), (2, "", {"visual_impaired": 1}),
      (2, "Karaoke", {}), (2, "", {"comment": 1}), (2, "音声解説", {}),
      (6, "", {}), (1, "", {})], "no_eligible_stereo_mix"),
])
def test_select_finished_stereo_mix(monkeypatch, tmp_path, audio, expected):
    streams = [{"index": 0, "codec_type": "video"}]
    streams.extend({"index": index, "codec_type": "audio", "channels": channels,
                    "tags": {"TITLE": title}, "disposition": disposition}
                   for index, (channels, title, disposition) in enumerate(audio, 1))
    monkeypatch.setattr(audio_input, "_ffmpeg_binary", lambda name: name)
    monkeypatch.setattr(audio_input.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args, 0, json.dumps({"streams": streams}).encode()))
    probed = audio_input._probe_streams(tmp_path / "input.mkv", lambda: None)
    if isinstance(expected, int):
        assert audio_input._select_audio_stream(probed) == expected
    else:
        with pytest.raises(audio_input.InputHeld, match=expected):
            audio_input._select_audio_stream(probed)


def make_video_fixture(video, ambiguous):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=size=16x16:rate=10:duration=0.2",
        "-f", "lavfi", "-i", "anullsrc=cl=stereo:r=8000:d=0.1",
        "-f", "lavfi", "-i", "anullsrc=cl=stereo:r=16000:d=0.2",
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "ffv1", "-c:a", "pcm_s16le",
        "-disposition:a:0", "0", "-disposition:a:1", "0",
    ]
    if not ambiguous:
        command.extend(["-metadata:s:a:0", "title=M&E"])
    subprocess.run([*command, str(video)], check=True, timeout=15,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


@pytest.fixture
def ffmpeg_from_path(monkeypatch):
    monkeypatch.setenv("AN_WORKER_FFMPEG_FROM_PATH", "1")


@pytest.mark.parametrize("name", ["ffmpeg", "ffprobe"])
def test_worker_refuses_unpinned_media_binary(tmp_path, monkeypatch, name):
    monkeypatch.delenv("AN_WORKER_FFMPEG_FROM_PATH", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / f"{name}.exe").write_bytes(b"unexpected executable")

    with pytest.raises(audio_input.InvalidInput, match=rf"Refusing {name}: SHA-256 mismatch"):
        if name == "ffprobe":
            audio_input._probe_streams(tmp_path / "video.mkv", lambda: None)
        else:
            audio_input._ffmpeg_binary(name)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Needs FFmpeg and FFprobe")
@pytest.mark.parametrize("ambiguous", [False, True])
def test_video_probe_without_models(tmp_path, ambiguous, ffmpeg_from_path):
    video = tmp_path / "finished.mkv"
    make_video_fixture(video, ambiguous)
    original = video.read_bytes()
    invalid = tmp_path / "broken.mkv"
    invalid.write_bytes(b"not a video")
    with worker(None, fake=False) as (_, send, receive):
        send("probe", input=str(video))
        result = receive(terminal)
        assert result["status"] == "ok", result
        if ambiguous:
            assert result["audio"] is None
            assert result["reason"] == "ambiguous_stereo_mix"
        else:
            assert result["audio"] == {
                "codec": "pcm_s16le", "sample_rate": 16000, "channels": 2,
                "bit_depth": 16, "duration_samples": None,
            }
        send("probe", input=str(invalid))
        failure = receive(terminal)
        assert failure["status"] == "error"
        assert failure["code"] == "invalid_input"
        assert failure["message"]
    assert set(tmp_path.iterdir()) == {video, invalid}
    assert video.read_bytes() == original


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Needs FFmpeg and FFprobe")
@pytest.mark.parametrize("ambiguous", [False, True])
def test_video_mix_through_worker(arguments, ambiguous, ffmpeg_from_path):
    source, output, models = arguments
    video = source.with_suffix(".mkv")
    make_video_fixture(video, ambiguous)
    if not ambiguous:
        decoded, _, stream = audio_input.prepare_input(video, source.parent, lambda: None)
        assert stream == 1
        assert (sf.info(decoded).channels, sf.info(decoded).samplerate) == (2, 16000)
    with worker(models, fake=False) as (_, send, receive):
        submit(send, (video, output, models), "rain")
        result = receive(terminal)
    assert result["status"] == "ok", result
    item, = result["items"]
    assert item["files"] == []
    assert list(output.iterdir()) == []
    if ambiguous:
        assert (item["status"], item["reason"]) == ("held", "ambiguous_stereo_mix")
    else:
        assert item["status"] == "none"
        assert result["provenance"]["input_audio_stream"] == 1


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
