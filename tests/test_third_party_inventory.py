import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import third_party_inventory as inventory


def test_reports_missing_shipped_npm_dependency(tmp_path):
    root = tmp_path
    frontend = root / "apps/desktop"
    installed = frontend / "node_modules/example-react"
    installed.mkdir(parents=True)
    (installed / "package.json").write_text(
        json.dumps({"name": "example-react", "version": "1.2.3", "license": "MIT"}),
        encoding="utf-8",
    )
    (installed / "LICENSE").write_text("fixture licence", encoding="utf-8")
    (frontend / "package-lock.json").write_text(json.dumps({"packages": {
        "": {"name": "frontend"},
        "node_modules/example-react": {"version": "1.2.3", "resolved": "https://example.invalid/react"},
        "node_modules/dev-tool": {"version": "4.5.6", "dev": True},
    }}), encoding="utf-8")
    notices = root / "THIRD_PARTY_NOTICES.md"
    notices.write_text(
        "## npm production packages\n| `example-react` | `1.2.2` | MIT |\n", encoding="utf-8"
    )
    script = Path(__file__).resolve().parents[1] / "scripts/third_party_inventory.py"
    command = [sys.executable, "-B", str(script), "--root", str(root),
               "--cargo-registry", str(root / "unused-registry")]
    run = subprocess.run(command, capture_output=True)
    assert run.returncode == 1
    result = json.loads(run.stdout)
    assert result["inventory"] == result["missing_notices"] == [{
        "ecosystem": "npm", "name": "example-react", "version": "1.2.3",
        "source": "https://example.invalid/react", "licence_expression": "MIT",
        "notice_required": True, "notice_files": [(installed / "LICENSE").as_posix()],
        "scope": "desktop-production",
    }]
    with notices.open("a", encoding="utf-8") as stream:
        stream.write("| `example-react` | `1.2.3` | MIT |\n")
    assert json.loads(subprocess.check_output(command))["missing_notices"] == []


@pytest.fixture
def rust_project(tmp_path, monkeypatch):
    source = "registry+https://github.com/rust-lang/crates.io-index"
    manifest = tmp_path / "apps/desktop/src-tauri/Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('[package]\nname = "desktop"\nversion = "1.0.0"\n', encoding="utf-8")
    package_specs = [
        ("desktop", None, manifest, [("workspace-crate", None), ("dev-only", "dev"),
                                     ("build-only", "build")]),
        ("workspace-crate", None, tmp_path / "crates/workspace-crate/Cargo.toml", [("shipped", None)]),
        ("shipped", source, tmp_path / "registry/shipped/Cargo.toml", []),
        ("dev-only", source, tmp_path / "registry/dev-only/Cargo.toml", []),
        ("build-only", source, tmp_path / "registry/build-only/Cargo.toml", []),
    ]
    packages, nodes, lock = [], [], []
    for name, package_source, path, deps in package_specs:
        packages.append({"id": name, "name": name, "version": "1.0.0", "source": package_source,
                         "manifest_path": path.as_posix()})
        nodes.append({"id": name, "deps": [
            {"pkg": dependency, "dep_kinds": [{"kind": kind, "target": None}]}
            for dependency, kind in deps
        ]})
        lock.append(f'[[package]]\nname = "{name}"\nversion = "1.0.0"\n')
        if package_source:
            lock.append(f'source = "{package_source}"\n')
    (tmp_path / "Cargo.lock").write_text("\n".join(lock), encoding="utf-8")
    metadata = {"packages": packages, "resolve": {"nodes": nodes, "root": None}}

    def cargo(command, **kwargs):
        assert command[:2] == ["cargo", "metadata"]
        assert "--offline" in command and "--locked" in command
        assert command[command.index("--filter-platform") + 1] == "x86_64-pc-windows-msvc"
        assert Path(command[command.index("--manifest-path") + 1]) == manifest
        assert kwargs["cwd"] == tmp_path
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(metadata))

    monkeypatch.setattr(inventory.subprocess, "run", cargo)
    monkeypatch.setattr(sys, "argv", ["third_party_inventory.py", "--root", str(tmp_path),
                                      "--cargo-registry", str(tmp_path / "unused-registry")])
    return metadata


def test_rust_checks_transitive_normal_dependencies_without_exe(rust_project, tmp_path, capsys):
    notices = tmp_path / "THIRD_PARTY_NOTICES.md"
    notices.write_text("## Rust crates\n", encoding="utf-8")

    assert inventory.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert [(item["name"], item["scope"]) for item in result["missing_notices"]] == [
        ("shipped", "desktop-production"),
    ]
    assert result["unchecked"] == []

    notices.write_text("## Rust crates\n| `shipped` | `1.0.0` | MIT |\n", encoding="utf-8")
    assert inventory.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["missing_notices"] == result["unchecked"] == []


def test_rust_embedded_paths_add_to_resolved_dependencies(rust_project, tmp_path, monkeypatch, capsys):
    executable = tmp_path / "desktop.exe"
    executable.write_bytes(rb".cargo\registry\src\index.crates.io-example\build-only-1.0.0\src\lib.rs")
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--rust-exe", str(executable)])

    assert inventory.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert {item["name"]: item["scope"] for item in result["missing_notices"]} == {
        "shipped": "desktop-production", "build-only": "desktop-executable",
    }
    assert result["unchecked"] == []


def test_rust_unknown_crate_path_is_unchecked(rust_project, tmp_path, monkeypatch, capsys):
    (tmp_path / "THIRD_PARTY_NOTICES.md").write_text(
        "## Rust crates\n| `shipped` | `1.0.0` | MIT |\n", encoding="utf-8",
    )
    executable = tmp_path / "desktop.exe"
    executable.write_bytes(rb".cargo\registry\src\index.crates.io-example\unknown-1.0.0\src\lib.rs")
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--rust-exe", str(executable)])

    assert inventory.main() == 2
    result = json.loads(capsys.readouterr().out)
    assert result["missing_notices"] == []
    assert result["unchecked"][0]["crates"] == ["unknown-1.0.0"]


@pytest.mark.parametrize("failure", ["cargo failed", "incomplete graph", "missing lock"])
def test_rust_unresolved_input_is_unchecked(rust_project, failure, tmp_path, monkeypatch, capsys):
    if failure == "cargo failed":
        def cargo(command, **kwargs):
            raise subprocess.CalledProcessError(101, command)

        monkeypatch.setattr(inventory.subprocess, "run", cargo)
    elif failure == "incomplete graph":
        rust_project["resolve"]["nodes"] = rust_project["resolve"]["nodes"][:2]
    else:
        (tmp_path / "Cargo.lock").unlink()

    assert inventory.main() == 2
    result = json.loads(capsys.readouterr().out)
    assert result["missing_notices"] == []
    assert result["unchecked"][0]["ecosystem"] == "rust"
    assert all(item["scope"] == "unchecked" for item in result["inventory"])
