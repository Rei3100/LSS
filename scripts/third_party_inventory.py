"""Inventory third-party dependencies from local files, using Python 3.11+.

Pass --worker-runtime and --rust-exe for a deployed release, and use a matching
frontend checkout's node_modules with --node-modules. JSON goes to stdout.
Exit status is 1 for missing notices and 2 for unchecked coverage alone.
"""
from __future__ import annotations

import argparse
import csv
from email.parser import Parser
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import unquote, urlsplit


SECTIONS = {
    "rust": "Rust crates",
    "npm": "npm production packages",
    "python": "Python runtime packages",
    "vendor": "Vendored worker code",
}
DESKTOP_MANIFEST = Path("apps/desktop/src-tauri/Cargo.toml")
TEXT_NAME = re.compile(
    r"(?i)(?:licen[cs]es?|unlicen[cs]e|notices?|copying|copyright|authors|third[-_ ]?party)"
    r"(?:$|[._ -])|(?i:.*[_-]licen[cs]e(?:$|[._ -]))"
)
LICENCE_CLASSIFIERS = {
    "ISC License (ISCL)": "ISC",
    "MIT License": "MIT",
    "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
}
VENDOR = {
    "msst": (
        ("Music-Source-Separation-Training", "2ba884c2083070c4061fb2d5e3afc41e32420b8a",
         "https://github.com/ZFTurbo/Music-Source-Separation-Training", "MIT", "LICENSE"),
    ),
    "sam_audio": (
        ("sam-audio", "bb4c6999d2677c7402360e426afc01ddfad6dce0",
         "https://github.com/facebookresearch/sam-audio", "LicenseRef-SAM", "LICENSE-SAM"),
        ("dacvae", "414c20785fc3a28373073ea8ef7a1316eeeaca6e",
         "https://github.com/facebookresearch/dacvae", "Apache-2.0", "LICENSE-DACVAE"),
    ),
    "sfc_locoformer": (
        ("spectral_feature_compression", "bf61e1e",
         "https://github.com/kohei0209/spectral_feature_compression", "MIT", "LICENSE"),
    ),
}


def is_notice(path: Path) -> bool:
    return TEXT_NAME.match(path.name) is not None and path.suffix not in {".py", ".pyc"}


def notice_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.is_file() and is_notice(path))


def toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8-sig"))


def entry(ecosystem, name, version, source, licence, texts, scope):
    # Keep a three-valued answer where the licence is unknown. An OR expression
    # is retained so the inventory does not silently choose a licence.
    exemptions = {"0BSD", "CC0-1.0", "MIT-0", "Unlicense", "LicenseRef-Public-Domain"}
    obligation = None
    if licence:
        if licence in exemptions:
            obligation = False
        elif re.search(r"\bOR\b", licence) and exemptions.intersection(licence.split()):
            obligation = None
        else:
            obligation = True
    return {
        "ecosystem": ecosystem,
        "name": name,
        "version": version,
        "source": source,
        "licence_expression": licence,
        "notice_required": obligation,
        "notice_files": sorted({path.as_posix() for path in texts}),
        "scope": scope,
    }


def cargo_package_key(package):
    return package["name"], package["version"], package.get("source")


def rust_production_packages(root):
    manifest = root / DESKTOP_MANIFEST
    command = ["cargo", "metadata", "--offline", "--locked", "--format-version", "1",
               "--filter-platform", "x86_64-pc-windows-msvc", "--manifest-path", str(manifest)]
    result = subprocess.run(
        command, cwd=root, capture_output=True, check=True, encoding="utf-8", timeout=60,
        env={**os.environ, "RUSTUP_AUTO_INSTALL": "0"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    metadata = json.loads(result.stdout)
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    desktop, = (package_id for package_id, package in packages.items()
                if Path(package["manifest_path"]) == manifest)
    pending = [desktop]
    visited = set()
    shipped = set()
    while pending:
        package_id = pending.pop()
        if package_id in visited:
            continue
        visited.add(package_id)
        package = packages[package_id]
        if package["source"] is not None:
            shipped.add(cargo_package_key(package))
        pending.extend(dep["pkg"] for dep in nodes[package_id]["deps"]
                       if any(kind["kind"] is None for kind in dep["dep_kinds"]))
    return shipped


def rust_inventory(root, registry, executable, unchecked):
    lock = root / "Cargo.lock"
    if not lock.exists() and not (root / DESKTOP_MANIFEST).exists() and executable is None:
        return
    try:
        packages = [cargo_package_key(item) for item in toml(lock)["package"]]
        if not packages:
            raise ValueError("Cargo.lock contains no packages")
    except (OSError, KeyError, TypeError, ValueError):
        unchecked.append({"ecosystem": "rust", "reason": "Cannot read packages from Cargo.lock"})
        return

    production = None
    try:
        resolved = rust_production_packages(root)
        if not resolved.issubset(packages):
            raise ValueError("Resolved packages are missing from Cargo.lock")
        production = resolved
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
        unchecked.append({"ecosystem": "rust", "reason":
                          "Cannot resolve desktop dependencies with offline Windows cargo metadata"})

    indexes = sorted(registry.glob("index.crates.io-*"))
    # A source path in the executable is positive evidence only. Crates can
    # contribute linked code without leaving their paths in a release build.
    embedded = set()
    if executable is not None:
        try:
            embedded = {match.decode() for match in re.findall(
                rb"registry[/\\]src[/\\][\w.-]+[/\\]([\w.+-]+)[/\\]",
                executable.read_bytes(),
            )}
        except OSError:
            unchecked.append({"ecosystem": "rust", "reason": "Cannot read the supplied Rust executable"})
    unmatched_embedded = embedded.copy()
    for name, version, source in packages:
        if not source:
            continue
        stem = f"{name}-{version}"
        metadata, texts = {}, []
        if source.startswith("registry+") and "crates.io" in source:
            for index in indexes:
                directory = index / stem
                manifest = directory / "Cargo.toml"
                if not manifest.is_file():
                    continue
                metadata = toml(manifest)["package"]
                if (metadata["name"], metadata["version"]) != (name, version):
                    metadata = {}
                    continue
                texts = notice_files(directory)
                if custom := metadata.get("license-file"):
                    path = directory / custom
                    if path.is_file():
                        texts.append(path)
                break
        if stem in embedded:
            unmatched_embedded.discard(stem)
            scope = "desktop-executable"
        elif production is None:
            scope = "unchecked"
        elif (name, version, source) in production:
            scope = "desktop-production"
        else:
            scope = "cargo-lock"
        yield entry("rust", name, version, source, metadata.get("license"), texts, scope)
    if unmatched_embedded:
        unchecked.append({"ecosystem": "rust", "reason": "Executable crate paths missing from Cargo.lock",
                          "crates": sorted(unmatched_embedded)})


def npm_inventory(root, modules):
    lock = root / "apps/desktop/package-lock.json"
    if not lock.is_file():
        return
    for location, item in json.loads(lock.read_text(encoding="utf-8-sig"))["packages"].items():
        if not location.startswith("node_modules/") or item.get("dev"):
            continue
        package_path = location.removeprefix("node_modules/")
        name = item.get("name") or package_path.rsplit("/node_modules/", 1)[-1]
        directory = modules / package_path
        manifest = directory / "package.json"
        metadata, texts = {}, []
        if manifest.is_file():
            installed = json.loads(manifest.read_text(encoding="utf-8-sig"))
            if (installed.get("name"), installed.get("version")) == (name, item["version"]):
                metadata, texts = installed, notice_files(directory)
        licence = metadata.get("license") or item.get("license")
        if not isinstance(licence, str) or licence.startswith("SEE LICENSE IN "):
            licence = None
        yield entry("npm", name, item["version"], item.get("resolved"), licence,
                    texts, "desktop-production")


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pinned_requirements(lines):
    for line in lines:
        line = line.partition(" #")[0].split(";", 1)[0].strip()
        if match := re.fullmatch(r"([\w.-]+)(?:\[[^\]]+\])?\s*==\s*([\w.!+-]+)", line):
            name, version = match.groups()
            yield name, version, None
        elif match := re.fullmatch(r"([\w.-]+)\s*@\s*(\S+)", line):
            name, url = match.groups()
            wheel = unquote(Path(urlsplit(url).path).name)
            if wheel.endswith(".whl") and normalize(wheel.split("-")[0]) == normalize(name):
                yield name, wheel.split("-")[1], url


def installed_packages(site):
    if site is None:
        return
    for path in sorted(site.glob("*.dist-info/METADATA")):
        metadata = Parser().parsestr(path.read_text(encoding="utf-8"), headersonly=True)
        texts = notice_files(path.parent)
        texts.extend(file for file in path.parent.joinpath("licenses").rglob("*") if file.is_file())
        records = path.parent / "RECORD"
        if records.is_file():
            with records.open(encoding="utf-8", newline="") as stream:
                for record in csv.reader(stream):
                    file = site / record[0]
                    if is_notice(file) and file.resolve().is_relative_to(site.resolve()) and file.is_file():
                        texts.append(file)
        yield metadata, texts


def python_licence(metadata):
    if licence := metadata.get("License-Expression"):
        return licence
    licence = (metadata.get("License") or "").strip()
    if re.match(r"BSD 3-Clause License(?:\s|$)", licence):
        return "BSD-3-Clause"
    if re.fullmatch(r"(?:MIT|ISC|Zlib|Apache-2\.0|BSD-[23]-Clause|MPL-2\.0|PSF-2\.0)", licence):
        return licence
    classifiers = {c.removeprefix("License :: OSI Approved :: ")
                   for c in metadata.get_all("Classifier", ()) if c.startswith("License ::")}
    if len(classifiers) == 1:
        return LICENCE_CLASSIFIERS.get(classifiers.pop())
    return None


def python_inventory(root, runtime):
    worker = root / "workers/separation"
    project = worker / "pyproject.toml"
    requirements = runtime / "requirements.txt" if runtime else worker / "requirements.txt"
    lines = []
    if requirements.is_file():
        lines.extend(requirements.read_text(encoding="utf-8-sig").splitlines())
    elif project.is_file():
        settings = toml(project)["project"]
        lines.extend(settings.get("dependencies", ()))
        lines.extend(settings.get("optional-dependencies", {}).get("inference", ()))
        build = root / "scripts/build_worker_runtime.ps1"
        if build.is_file():
            lines.extend(re.findall(r"'([^'\n]+ @ https://[^'\n]+\.whl)'",
                                    build.read_text(encoding="utf-8-sig")))
    pins = {(normalize(name), version): (name, source)
            for name, version, source in pinned_requirements(lines)}
    own = normalize(toml(project)["project"]["name"]) if project.is_file() else "an-separation"
    site = (runtime or worker / ".venv") / "Lib/site-packages"
    installed = {(normalize(m["Name"]), m["Version"]): (m, texts)
                 for m, texts in installed_packages(site) if normalize(m["Name"]) != own}
    for key in sorted(pins.keys() | installed.keys()):
        name, source = pins.get(key, (key[0], None))
        metadata, texts = installed.get(key, (None, []))
        if metadata is not None:
            name = metadata["Name"]
        scope = "worker-runtime" if runtime and key in installed else "worker-requirement"
        yield entry("python", name, key[1], source or f"https://pypi.org/project/{key[0]}/{key[1]}/",
                    python_licence(metadata) if metadata is not None else None, texts, scope)


def vendor_inventory(root, runtime):
    vendor = root / "workers/separation/vendor"
    if not vendor.is_dir():
        return
    for directory in sorted(path for path in vendor.iterdir()
                            if path.is_dir() and path.name != "__pycache__"):
        local = [directory]
        if runtime:
            deployed = runtime / "Lib/site-packages/vendor" / directory.name
            if deployed.is_dir():
                local.append(deployed)
        scope = "public-source-and-worker" if len(local) > 1 else "public-source"
        if directory.name not in VENDOR:
            yield entry("vendor", directory.name, None, directory.relative_to(root).as_posix(),
                        None, notice_files(directory), scope)
        for name, version, source, licence, filename in VENDOR.get(directory.name, ()):
            texts = [base / filename for base in local if (base / filename).is_file()]
            yield entry("vendor", name, version, source, licence, texts, scope)


def missing_notices(items, notices):
    documented = set()
    section = None
    ecosystems = {title: key for key, title in SECTIONS.items()}
    for line in notices.splitlines():
        if line.startswith("## "):
            section = ecosystems.get(line[3:])
        elif section and (match := re.match(r"\| `([^`]+)` \| `([^`]+)` \|", line)):
            name, version = match.groups()
            documented.add((section, name.casefold(), version))
    return [item for item in items
            if item["scope"] not in {"cargo-lock", "unchecked"} and item["notice_required"] is not False
            and (item["ecosystem"], item["name"].casefold(), item["version"]) not in documented]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cargo-registry", type=Path,
                        default=Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry/src")
    parser.add_argument("--node-modules", type=Path)
    parser.add_argument("--worker-runtime", type=Path)
    parser.add_argument("--rust-exe", type=Path)
    args = parser.parse_args()
    for path in (args.node_modules, args.worker_runtime):
        if path is not None and not path.is_dir():
            parser.error(f"not a directory: {path}")
    root = args.root.resolve()
    modules = args.node_modules or root / "apps/desktop/node_modules"
    unchecked = []
    items = [
        *rust_inventory(root, args.cargo_registry, args.rust_exe, unchecked),
        *npm_inventory(root, modules),
        *python_inventory(root, args.worker_runtime),
        *vendor_inventory(root, args.worker_runtime),
    ]
    notices = root / "THIRD_PARTY_NOTICES.md"
    missing = missing_notices(items, notices.read_text(encoding="utf-8") if notices.is_file() else "")
    print(json.dumps({"inventory": items, "missing_notices": missing, "unchecked": unchecked}, indent=2))
    if missing:
        return 1
    return 2 if unchecked else 0


if __name__ == "__main__":
    raise SystemExit(main())
