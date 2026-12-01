"""Install the six blob-pinned MSST model definitions from the upstream source archive."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "2ba884c2083070c4061fb2d5e3afc41e32420b8a"
ARCHIVE_URL = f"https://github.com/ZFTurbo/Music-Source-Separation-Training/archive/{COMMIT}.zip"
PREFIX = f"Music-Source-Separation-Training-{COMMIT}/models/"
ROOT = Path(__file__).resolve().parents[1]
# path under models/ -> Git blob id at COMMIT
MANIFEST = {
    "bs_roformer/attend.py": "d6dc4b3079cff5b3c8c90cea8df2301afd18918b",
    "bs_roformer/bs_roformer.py": "60fa27942e09fbdf4f9463259fd0b80582d9e39c",
    "bs_roformer/mel_band_roformer.py": "b49235bbdd99c2fcabc5fefe747322f37ef84454",
    "scnet/scnet.py": "b27704dc922eb593dc76f3b9905aa8c0ea02507f",
    "scnet/separation.py": "d902dac4d947123d3ba1270dd065be0d8b4c5ed9",
    "mdx23c_tfc_tdf_v3.py": "95a555b27c03e0e919ad2015d350c84b9db2f7e6",
}


def tls_context():
    """System trust plus certifi's roots when available (a venv's OpenSSL may lack the issuer)."""
    import ssl

    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


class FetchError(RuntimeError):
    pass


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def install(archive: Path, target: Path, manifest: dict[str, str] = MANIFEST, prefix: str = PREFIX) -> dict:
    """Verify every manifest member of `archive` before writing any of them; return counts."""
    with zipfile.ZipFile(archive) as bundle:
        members = {}
        for name, oid in manifest.items():
            try:
                data = bundle.read(prefix + name)
            except KeyError as error:
                raise FetchError(f"archive lacks {name}") from error
            if blob_id(data) != oid:
                raise FetchError(f"{name} does not match the pinned blob")
            members[name] = data
    counts = {"installed": 0, "present": 0}
    for name, data in members.items():
        path = target / name
        if path.exists():
            if blob_id(path.read_bytes()) != manifest[name]:
                raise FetchError(f"{name} exists with other content; move it away to install the pinned files")
            counts["present"] += 1
    for name, data in members.items():
        path = target / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        partial.write_bytes(data)
        os.replace(partial, path)
        counts["installed"] += 1
    return counts


def complete(target: Path, manifest: dict[str, str] = MANIFEST) -> bool:
    return all((target / name).is_file() and blob_id((target / name).read_bytes()) == oid
               for name, oid in manifest.items())


def ensure(target: Path, archive: Path | None = None, url: str = ARCHIVE_URL, **pins) -> dict:
    if complete(target, pins.get("manifest", MANIFEST)):
        return {"installed": 0, "present": len(pins.get("manifest", MANIFEST))}
    if archive is not None:
        return install(archive, target, **pins)
    with tempfile.TemporaryDirectory(prefix="lss-msst-") as scratch:
        downloaded = Path(scratch) / "msst.zip"
        with urllib.request.urlopen(url, timeout=60, context=tls_context()) as response, downloaded.open("wb") as sink:
            for block in iter(lambda: response.read(1 << 20), b""):
                sink.write(block)
        return install(downloaded, target, **pins)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, help="commit archive already downloaded")
    parser.add_argument("--target", type=Path, default=ROOT / "vendor" / "msst" / "models")
    args = parser.parse_args(argv)
    try:
        counts = ensure(args.target, args.archive)
    except (FetchError, OSError, zipfile.BadZipFile) as error:
        print(f"fetch_vendor: FAILED: {error}", file=sys.stderr)
        return 1
    print(f"fetch_vendor: {counts['installed']} installed, {counts['present']} present at {COMMIT[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
