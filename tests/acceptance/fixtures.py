"""Build the entire playback library from digital silence."""

import subprocess
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


TRACKS = (
    ("01 東京 の夜.flac", "東京の夜", 44100),
    ("02 夜行 列車.flac", "夜行列車", 44100),
    ("03 海辺 の朝.flac", "海辺の朝", 44100),
    ("04 冬 の空.flac", "冬の空", 48000),
)
SECONDS = 20
CHANNELS = 2
# The tags stage searches for "試験の"; no fixture tag may contain it.
ARTIST = "テスト用の演奏者"
ALBUM = "テスト用アルバム"
# The first three tracks share an album. Their album order differs from
# filename order and sorting only by track number.
ALBUM_POSITIONS = ((1, 2), (1, 1), (2, 1))


def sample_command(ffmpeg: str) -> list[str]:
    return [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]


def run_ffmpeg(command: list[str]) -> bytes:
    return subprocess.run(
        command, check=True, capture_output=True, timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout


def build_fixtures(root: Path, ffmpeg: str) -> tuple[Path, Path]:
    music = root / "音楽 フォルダ"
    music.mkdir()
    for index, (name, title, rate) in enumerate(TRACKS):
        album = ALBUM if index < len(ALBUM_POSITIONS) else "テスト用の別アルバム"
        disc, track = (*ALBUM_POSITIONS, (1, 1))[index]
        run_ffmpeg(sample_command(ffmpeg) + [
            "-f", "lavfi", "-i", f"anullsrc=r={rate}:cl=stereo",
            "-t", str(SECONDS), "-c:a", "flac", "-sample_fmt", "s16",
            "-metadata", f"title={title}", "-metadata", f"artist={ARTIST}",
            "-metadata", f"album={album}", "-metadata", f"disc={disc}",
            "-metadata", f"track={track}", str(music / name),
        ])
    archive = root / "試験 用.zip"
    # Keep the 48 kHz version as the archive-backed track.
    name = TRACKS[-1][0]
    with ZipFile(archive, "x", compression=ZIP_STORED) as zip_file:
        zip_file.write(music / name, arcname=name)
    return music, archive
