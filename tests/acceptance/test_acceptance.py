import json
import shutil
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZIP_STORED, ZipFile

import pytest

from fixtures import ALBUM, ALBUM_POSITIONS, ARTIST, CHANNELS, SECONDS, TRACKS, build_fixtures, run_ffmpeg, sample_command
import run_acceptance as acceptance
from run_acceptance import ROOT, Report, Unverified, evidence_directory, parse_args, run, worker_environment


def test_fixtures_are_tagged_silent_flac_and_zip_is_byte_identical(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    assert ffmpeg and ffprobe, "The fixture test requires ffmpeg and ffprobe on PATH"
    music, archive = build_fixtures(tmp_path, ffmpeg)
    assert {path.name for path in music.iterdir()} == {name for name, _, _ in TRACKS}
    for index, (name, title, rate) in enumerate(TRACKS):
        path = music / name
        probe = json.loads(run_ffmpeg([
            ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
        ]))
        stream, = probe["streams"]
        assert stream["codec_name"] == "flac"
        assert int(stream["sample_rate"]) == rate
        assert stream["channels"] == CHANNELS
        tags = {key.lower(): value for key, value in probe["format"]["tags"].items()}
        assert tags["title"] == title
        assert tags["artist"] == ARTIST
        if index < len(ALBUM_POSITIONS):
            assert tags["album"] == ALBUM
            assert (int(tags["disc"]), int(tags["track"])) == ALBUM_POSITIONS[index]
        else:
            assert tags["album"] != ALBUM
        pcm = run_ffmpeg(sample_command(ffmpeg) + ["-i", str(path), "-f", "s16le", "-"])
        assert pcm == bytes(rate * SECONDS * CHANNELS * 2)
    with ZipFile(archive) as zip_file:
        entry, = zip_file.infolist()
        assert entry.filename == TRACKS[-1][0]
        assert entry.compress_type == ZIP_STORED
        assert zip_file.read(entry) == (music / entry.filename).read_bytes()


def test_report_retains_partial_details_and_continues_after_failure(tmp_path):
    report = Report()
    with report.stage("import", "Imported"):
        raise Unverified("起動待ち")
    assert report.exit_code() == 0
    with report.stage("playback", "Played") as details:
        details["elapsedMs"] = 100
        raise AssertionError("stalled")
    with report.stage("cleanup", "Removed"):
        pass
    path = tmp_path / "result.json"
    report.write(path)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["exitCode"] == report.exit_code() == 1
    stages = result["stages"]
    assert [entry["status"] for entry in stages.values()] == ["UNVERIFIED", "FAIL", "PASS"]
    assert [entry["reason"] for entry in stages.values()] == ["起動待ち", "AssertionError: stalled", "Removed"]
    assert stages["playback"]["details"] == {"elapsedMs": 100}


@pytest.mark.parametrize(("worker", "models", "deployed", "reason"), [
    (None, None, False, "Extraction requires both"),
    ("worker.exe", None, False, "Extraction requires both"),
    (None, "models", False, "Extraction requires both"),
    ("worker.exe", "models", False, "No connection"),
    (None, None, True, "Deployed worker requires --exe inside releases/<version>"),
])
def test_missing_release_executable_still_emits_all_stage_results_and_cleans_up(
    tmp_path, monkeypatch, worker, models, deployed, reason,
):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr("run_acceptance.build_fixtures", fake_fixtures)
    monkeypatch.setattr("run_acceptance.shutil.which", lambda name: name)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    assert run(tmp_path / "missing.exe", evidence, worker, models, deployed_worker=deployed) == 1
    stages = json.loads((evidence / "result.json").read_text(encoding="utf-8"))["stages"]
    assert {name: entry["status"] for name, entry in stages.items()} == {
        "fixtures": "PASS", "startup": "FAIL", "build_version": "UNVERIFIED",
        "app_logs": "UNVERIFIED", "tester_report": "UNVERIFIED", "volume": "UNVERIFIED", "import": "UNVERIFIED",
        "drop": "UNVERIFIED", "ime": "UNVERIFIED", "playback": "UNVERIFIED",
        "zip_playback": "UNVERIFIED", "dpi_1.0": "UNVERIFIED", "dpi_1.5": "UNVERIFIED",
        "views": "UNVERIFIED", "listening": "UNVERIFIED", "now_playing": "UNVERIFIED",
        "tags": "UNVERIFIED", "extraction": "UNVERIFIED", "real_extraction": "UNVERIFIED",
        "originals": "PASS", "cleanup": "PASS",
    }
    assert stages["extraction"]["reason"].startswith(reason)
    for name in ("extraction", "real_extraction"):
        assert stages[name]["details"]["workerMode"] == ("deployed" if deployed else "explicit")
        if deployed:
            assert stages[name]["reason"] == reason
    assert list(stages)[-5:] == ["tags", "extraction", "real_extraction", "originals", "cleanup"]
    assert list(tmp_path.iterdir()) == [evidence]


def fake_fixtures(root, ffmpeg):
    music, archive = root / "music", root / "fixtures.zip"
    music.mkdir()
    (music / "track.flac").write_bytes(b"track")
    archive.write_bytes(b"archive")
    return music, archive


@pytest.mark.parametrize("deployed", [False, True])
def test_restart_reuses_worker_mode_and_state_until_final_cleanup(tmp_path, monkeypatch, deployed):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr(acceptance, "build_fixtures", fake_fixtures)
    monkeypatch.setattr(acceptance.shutil, "which", lambda name: name)
    monkeypatch.setenv("AN_WORKER_PYTHON", "inherited-python.exe")
    monkeypatch.setenv("AN_MODELS_DIR", "inherited-models")
    monkeypatch.setenv("AN_DIAGNOSTIC", "1")
    for check in ("check_ime", "check_playback", "check_zip", "check_dpi", "check_tags",
                  "check_views", "check_listening", "check_now_playing"):
        monkeypatch.setattr(acceptance, check, Mock())
    exe = tmp_path / "releases" / "abcd123" / "audio-next.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    rows = [{"id": index, "title": title} for index, (_, title, _) in enumerate(TRACKS, 1)]
    normal, first, restarted = Mock(), Mock(), Mock()
    normal.invoke.side_effect = lambda command, **kwargs: {
        "build_info": {"displayName": "audio-next", "revision": "abcd123", "diagnostic": False},
    }[command]
    normal.eval.side_effect = lambda expression: (
        "Start the app in diagnostic mode" if "open_devtools" in expression else "audio-next abcd123"
    )
    first.invoke.side_effect = lambda command, **kwargs: {
        "list_tracks": {"rows": rows}, "set_volume": None, "playback_state": {"volume": 0},
        "build_info": {"diagnostic": True},
    }[command]
    restarted.invoke.side_effect = lambda command, **kwargs: {
        "set_volume": None, "playback_state": {"volume": 0},
    }[command]
    restarted.eval.side_effect = lambda expression: (
        acceptance.EXTRACTION_REQUEST if "strong" in expression else
        "completed" if "job-row-7" in expression else "nav-jobs"
    )
    monkeypatch.setattr("cdp.connect", Mock(side_effect=[normal, first, restarted]))
    monkeypatch.setattr("cdp.free_port", Mock(side_effect=[1234, 3456, 5678]))
    desktop, diagnostic_desktop, second_desktop = Mock(), Mock(), Mock()
    monkeypatch.setattr("hidden_desktop.HiddenDesktop", Mock(side_effect=[desktop, diagnostic_desktop, second_desktop]))
    count = Mock(side_effect=[0, *([len(TRACKS)] * 10)])
    monkeypatch.setattr(acceptance, "library_count", count)

    def finish_extraction(page, track, details):
        assert page is first
        assert track == rows[0]
        details["jobState"] = "completed"
        return 7

    def launch_again(executable, environment, *, arguments):
        first.close.assert_called_once()
        diagnostic_desktop.close.assert_called_once()
        assert arguments == ()
        assert Path(environment["AN_STATE_DIR"]).is_dir()
        assert (Path(environment["AN_STATE_DIR"]).parent / "fixtures.zip").is_file()

    monkeypatch.setattr(acceptance, "check_extraction", finish_extraction)
    monkeypatch.setattr(acceptance, "import_library", Mock())
    def launch_first(executable, environment, *, arguments):
        assert arguments == ()
        assert environment["AN_DIAGNOSTIC"] == "1"
        logs = Path(environment["AN_STATE_DIR"]) / "logs"
        logs.mkdir()
        (logs / "app-0.jsonl").write_text(json.dumps({"event": "startup"}) + chr(10), encoding="utf-8")
        assert Path(environment["AN_REPORTS_DIR"]).parent == logs.parent.parent

    monkeypatch.setattr(acceptance, "check_tester_report", Mock(return_value="20261201-100000"))
    desktop.launch.side_effect = launch_first
    second_desktop.launch.side_effect = launch_again
    worker, models = tmp_path / "python.exe", tmp_path / "models"
    assert run(exe, evidence, worker, models, deployed_worker=deployed) == 0
    normal.close.assert_called_once()
    desktop.close.assert_called_once()
    assert diagnostic_desktop.launch.call_args.kwargs["arguments"] == ("--diagnostic",)
    initial = desktop.launch.call_args.args[1]
    after = second_desktop.launch.call_args.args[1]
    for name, value in worker_environment(worker, models).items():
        if deployed:
            assert name not in initial and name not in after
        else:
            assert initial[name] == after[name] == value
    assert initial["AN_STATE_DIR"] == after["AN_STATE_DIR"]
    assert initial["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] != after["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"]
    restarted.click.assert_called_once_with(acceptance.testid("nav-jobs"))
    second_desktop.close.assert_called_once()
    assert not Path(after["AN_STATE_DIR"]).exists()
    stages = json.loads((evidence / "result.json").read_text(encoding="utf-8"))["stages"]
    assert stages["extraction"]["details"]["persistedAfterRestart"] is True
    assert stages["extraction"]["details"]["workerMode"] == ("deployed" if deployed else "explicit")
    assert stages["originals"]["status"] == "PASS"


@pytest.mark.parametrize(("arguments", "expected"), [
    ([], ("worker from env.exe", "models from env")),
    (["--worker-python", "worker from cli.exe"], ("worker from cli.exe", "models from env")),
    (["--models-dir", "models from cli"], ("worker from env.exe", "models from cli")),
    (["--worker-python", "worker.exe", "--models-dir", "models"], ("worker.exe", "models")),
])
def test_extraction_arguments_override_environment_independently(monkeypatch, arguments, expected):
    monkeypatch.setenv("AN_WORKER_PYTHON", "worker from env.exe")
    monkeypatch.setenv("AN_MODELS_DIR", "models from env")
    _, args = parse_args(["--evidence-dir", "evidence", *arguments])
    assert (args.worker_python, args.models_dir) == tuple(map(Path, expected))
    assert worker_environment(args.worker_python, args.models_dir) == {
        "AN_WORKER_PYTHON": str(Path(expected[0]).resolve()),
        "AN_MODELS_DIR": str(Path(expected[1]).resolve()),
    }


def test_extraction_arguments_are_optional(monkeypatch):
    monkeypatch.delenv("AN_WORKER_PYTHON", raising=False)
    monkeypatch.delenv("AN_MODELS_DIR", raising=False)
    _, args = parse_args(["--evidence-dir", "evidence"])
    assert args.worker_python is args.models_dir is None


@pytest.mark.parametrize(("flag", "environment", "expected"), [
    (False, None, False),
    (False, "0", False),
    (False, "1", True),
    (True, None, True),
    (True, "0", True),
])
def test_deployed_worker_argument_and_environment(monkeypatch, flag, environment, expected):
    monkeypatch.delenv("AN_WORKER_PYTHON", raising=False)
    monkeypatch.delenv("AN_MODELS_DIR", raising=False)
    if environment is None:
        monkeypatch.delenv("AN_ACCEPT_DEPLOYED_WORKER", raising=False)
    else:
        monkeypatch.setenv("AN_ACCEPT_DEPLOYED_WORKER", environment)
    argv = ["--evidence-dir", "evidence"]
    if flag:
        argv.append("--deployed-worker")
    _, args = parse_args(argv)
    assert args.deployed_worker is expected
    assert args.worker_python is args.models_dir is None


def test_evidence_is_rejected_inside_the_worktree():
    with pytest.raises(ValueError, match="outside"):
        evidence_directory(ROOT / "target" / "evidence")


def test_each_failed_fixture_run_gets_a_new_temporary_directory(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr(acceptance.shutil, "which", lambda name: name)
    roots = []

    def fail(root, ffmpeg):
        roots.append(root)
        (root / "partial").touch()
        raise OSError("Fixture generation interrupted")

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    monkeypatch.setattr(acceptance, "build_fixtures", fail)
    for _ in range(2):
        assert run(tmp_path / "missing.exe", evidence) == 1
        assert not roots[-1].exists()
    assert roots[0] != roots[1]


def test_hidden_desktop_refuses_an_elevated_session_before_creating_anything(monkeypatch):
    import hidden_desktop
    monkeypatch.setattr(hidden_desktop, "elevated", lambda: True)
    desktop = hidden_desktop.HiddenDesktop()
    desktop.create_desktop = Mock(side_effect=AssertionError("no desktop may be created"))
    with pytest.raises(RuntimeError, match="elevated"):
        desktop.launch(Path("audio-next.exe"), {})


def test_elevation_is_read_from_the_process_token():
    import hidden_desktop
    assert hidden_desktop.elevated() in (True, False)
