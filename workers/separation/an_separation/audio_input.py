"""Read an input in place or decode the selected mix in job scratch."""
import hashlib
import json
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unicodedata

class InvalidInput(ValueError):
    pass


class ProbeUnavailable(InvalidInput):
    pass


class InputHeld(Exception):
    pass


ALTERNATE_DISPOSITIONS = ("comment", "descriptions", "visual_impaired", "hearing_impaired", "karaoke", "clean_effects")
ALTERNATE_TITLE = re.compile(
    r"(?<![a-z0-9])(?:m\s*(?:[&+/]|and)\s*e|(?:music|m)\s*(?:and|&|\+)\s*(?:sound\s+)?(?:effects|s?fx)|"
    r"commentary|(?:audio|video|descriptive)\s+descriptions?|descriptive audio|karaoke|"
    r"clean effects|isolated (?:score|music)|(?:minus|no|without)\s+(?:dialog(?:ue)?|vocals?|voices?)|"
    r"dialog(?:ue)?[\s-]*free|(?:music|effects|score|dialog(?:ue)?)\s+only|instrumental|stems?)(?![a-z0-9])|"
    r"解説|副音声|コメンタリー|カラオケ|台詞なし|セリフなし|音楽のみ|効果音のみ",
    re.IGNORECASE,
)


def _ffmpeg_binary(name: str) -> str:
    if os.environ.get("AN_WORKER_FFMPEG_FROM_PATH") == "1":
        executable = shutil.which(name)
        if executable is None:
            raise InvalidInput(f"Development override could not find {name} on PATH")
        return executable

    relative = f"bin/{name}.exe"
    path = Path(sys.executable).parent / relative
    try:
        pins = json.loads(Path(__file__).with_name("runtime_pins.json").read_text(encoding="utf-8"))
        pin = pins["ffmpeg"]
        with path.open("rb") as executable:
            actual = hashlib.file_digest(executable, "sha256").hexdigest()
    except OSError as exc:
        raise InvalidInput(f"Cannot read pinned {name} at {path}; use the packaged worker runtime") from exc
    expected = pin["executables"][relative]
    if actual != expected:
        raise InvalidInput(
            f"Refusing {name}: SHA-256 mismatch at {path}; expected {pin['version']} ({expected}), got {actual}"
        )
    return str(path)


def _probe_streams(source: Path, checkpoint) -> list[dict]:
    checkpoint()
    try:
        ffprobe = _ffmpeg_binary("ffprobe")
    except InvalidInput as exc:
        raise ProbeUnavailable(str(exc)) from exc
    try:
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-of", "json",
             "-protocol_whitelist", "file", "-i", str(source)],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        streams = json.loads(probe.stdout)["streams"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise InvalidInput("FFprobe could not inspect the input streams") from exc
    checkpoint()
    return streams


def _title_text(value: str) -> str:
    """Normalize width and treat hyphens and underscores between words as spaces."""
    return re.sub(r"[-_‐-―]+", " ", unicodedata.normalize("NFKC", value))


# The whole title must name the finished mix; only a channel or language note may follow.
FINISHED_MIX_TITLE = re.compile(
    r"\s*(?:(?:final|main|full|complete|original|broadcast)\s+(?:stereo\s+)?mix|主音声|本編|完成版)"
    r"(?:\s*[(\[]?\s*(?:stereo|2\.0|2ch|en|eng|english|ja|jp|jpn|japanese|日本語|英語)\s*[)\]]?)?\s*",
    re.IGNORECASE,
)


def _names_finished_mix(stream: dict) -> bool:
    return any(FINISHED_MIX_TITLE.fullmatch(_title_text(value))
               for key, value in stream.get("tags", {}).items() if key.casefold() in ("title", "handler_name"))


def _has_video(streams: list[dict]) -> bool:
    return any(stream.get("codec_type") == "video" and not stream.get("disposition", {}).get("attached_pic")
               for stream in streams)


def _select_audio_stream(streams: list[dict]) -> int:
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    video = _has_video(streams)
    channels = (1, 2) if not video and len(audio) == 1 else (2,)
    candidates = []
    for index, stream in enumerate(audio):
        disposition = stream.get("disposition", {})
        titles = (value for key, value in stream.get("tags", {}).items() if key.casefold() in ("title", "handler_name"))
        if (stream.get("channels") not in channels
                or any(disposition.get(flag) for flag in ALTERNATE_DISPOSITIONS)
                or any(ALTERNATE_TITLE.search(_title_text(title)) for title in titles)):
            continue
        candidates.append(index)
    if len(candidates) == 1:
        return candidates[0]
    # A title naming the finished mix outranks the player's default flag.
    named = [index for index in candidates if _names_finished_mix(audio[index])]
    if len(named) == 1:
        return named[0]
    # The default flag is a playback preference, not evidence of the finished mix.
    raise InputHeld("ambiguous_stereo_mix" if candidates else "no_eligible_stereo_mix")


def probe_video(path: str) -> dict:
    if not isinstance(path, str) or not path:
        raise InvalidInput("Expected a local video path")
    source = Path(path)
    if not source.is_absolute() or not source.is_file():
        raise InvalidInput("Expected a local video file")
    streams = _probe_streams(source, lambda: None)
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if not _has_video(streams) or not audio:
        raise InvalidInput("The file needs both video and audio streams")
    try:
        stream = audio[_select_audio_stream(streams)]
    except InputHeld as exc:
        return {"audio": None, "reason": str(exc)}

    def positive_integer(field):
        value = stream.get(field)
        return int(value) if str(value).isdigit() and int(value) > 0 else None

    rate = positive_integer("sample_rate")
    frames = None
    if rate is not None and (duration := stream.get("duration")) is not None:
        try:
            seconds = Decimal(duration)
            if seconds.is_finite() and seconds >= 0:
                count = round(seconds * rate)
                if count <= 2**63 - 1:
                    frames = count
        except InvalidOperation:
            pass
    return {"audio": {
        "codec": stream.get("codec_name"),
        "sample_rate": rate,
        "channels": stream["channels"],
        "bit_depth": positive_integer("bits_per_raw_sample") or positive_integer("bits_per_sample"),
        "duration_samples": frames,
    }}


def prepare_input(source: Path, scratch: Path, checkpoint) -> tuple[Path, str, int | None]:
    import soundfile as sf

    try:
        info = sf.info(source)
    except sf.LibsndfileError:
        info = None
    else:
        if info.format != "OGG":
            return source, "libsndfile", None

    # Ogg can contain video or alternate mixes even when libsndfile opens it.
    streams = _probe_streams(source, checkpoint)
    stream = _select_audio_stream(streams)
    if info is not None and len(streams) == 1:
        return source, "libsndfile", stream
    ffmpeg = _ffmpeg_binary("ffmpeg")
    decoded = scratch / "decoded.wav"
    with (scratch / "ffmpeg.log").open("w+b") as log:
        command = [ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-map", f"0:a:{stream}",
                   "-c:a", "pcm_f32le", "-f", "wav", "-n", str(decoded)]
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            try:
                deadline = time.monotonic() + 600
                while process.poll() is None:
                    checkpoint()
                    if time.monotonic() >= deadline:
                        raise InvalidInput("FFmpeg input decoding timed out")
                    time.sleep(0.1)
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode != 0:
                log.seek(0)
                detail = log.read(4096).decode("utf-8", errors="replace").strip()
                raise InvalidInput(f"FFmpeg could not decode audio stream {stream}: {detail}")
    return decoded, "ffmpeg_selected_audio_stream", stream
