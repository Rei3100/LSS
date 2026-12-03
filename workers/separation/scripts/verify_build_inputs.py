"""Stage the pinned media tools and MSST sources and describe the build inputs."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

if __package__:
    from . import fetch_vendor
else:
    import fetch_vendor


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_build_inputs(project, runtime, ffmpeg_directory, candidate_sha, msst_archive=None, existing_msst=None):
    pins = json.loads((project / "an_separation/runtime_pins.json").read_text(encoding="utf-8"))
    ffmpeg = pins["ffmpeg"]
    (runtime / "bin").mkdir(exist_ok=True)
    for relative, expected in ffmpeg["executables"].items():
        destination = runtime / relative
        shutil.copyfile(ffmpeg_directory / destination.name, destination)
        actual = sha256(destination)
        if actual != expected:
            raise ValueError(
                f"Refusing {destination.name}: SHA-256 mismatch; expected {ffmpeg['version']} ({expected}), got {actual}"
            )

    msst = project / "vendor/msst/models"
    blobs = fetch_vendor.MANIFEST
    if msst_archive is None and existing_msst is not None and fetch_vendor.complete(existing_msst, blobs):
        for name in blobs:
            target = msst / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(existing_msst / name, target)
        if not fetch_vendor.complete(msst, blobs):
            raise fetch_vendor.FetchError("MSST sources changed while being copied")
    else:
        fetch_vendor.ensure(msst, msst_archive, manifest=blobs, prefix=fetch_vendor.PREFIX)

    lock = runtime / "requirements-win-x64.lock"
    return {
        "candidate_sha": candidate_sha,
        "python": pins["python"],
        "dependency_lock": {"path": lock.name, "sha256": sha256(lock)},
        "ffmpeg": ffmpeg,
        "msst": {"commit": fetch_vendor.COMMIT, "source": fetch_vendor.ARCHIVE_URL, "blob_oids": blobs},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--ffmpeg-directory", type=Path, required=True)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--msst-archive", type=Path)
    parser.add_argument("--existing-msst", type=Path)
    args = parser.parse_args()
    try:
        record = verify_build_inputs(**vars(args))
    except (ValueError, OSError, zipfile.BadZipFile, fetch_vendor.FetchError) as exc:
        parser.exit(1, f"Worker build inputs: {exc}\n")
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
