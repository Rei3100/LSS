"""Read an input in place or decode its first audio stream in job scratch."""
from pathlib import Path
import shutil
import subprocess
import time

import soundfile as sf


class InvalidInput(ValueError):
    pass


def prepare_input(source: Path, scratch: Path, checkpoint) -> tuple[Path, str]:
    try:
        sf.info(source)
    except sf.LibsndfileError:
        pass
    else:
        return source, "libsndfile"

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise InvalidInput("Input requires FFmpeg on PATH")
    decoded = scratch / "decoded.wav"
    with (scratch / "ffmpeg.log").open("w+b") as log:
        command = [ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-map", "0:a:0",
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
                raise InvalidInput(f"FFmpeg could not decode the first audio stream: {detail}")
    return decoded, "ffmpeg_first_audio_stream"
