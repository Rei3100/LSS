import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import product_checks

ROOT = Path(__file__).resolve().parents[1]


def write(root, jobs):
    (root / ".github").mkdir(parents=True, exist_ok=True)
    (root / ".github" / "product-checks.json").write_text(json.dumps({"schema_version": 1, "jobs": jobs}),
                                                          encoding="utf-8")


def test_repository_configuration_lists_the_jobs_the_workflow_runs():
    jobs = product_checks.load(ROOT)
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for name in jobs:
        assert f"python scripts/product_checks.py run --job {name}" in workflow
    assert {"worker", "windows"} <= set(jobs)
    # Product commands live in the configuration, not in the common workflow.
    for command in ("cargo test", "npm ci", 'pip install ".[test]"'):
        assert command not in workflow


def test_steps_run_in_order_and_the_first_failure_stops_the_job(tmp_path):
    (tmp_path / "app").mkdir()
    write(tmp_path, {"build": [{"argv": ["first"]}, {"argv": ["second"], "cwd": "app"}, {"argv": ["third"]}]})
    calls = []

    def runner(argv, cwd):
        calls.append((Path(argv[0]).stem, Path(cwd)))
        return SimpleNamespace(returncode=5 if argv[0].endswith("second") else 0)

    assert product_checks.run("build", tmp_path, runner, which=lambda name: name) == 5
    assert calls == [("first", tmp_path / "."), ("second", tmp_path / "app")]


def test_a_passing_job_returns_zero(tmp_path):
    write(tmp_path, {"docs": [{"argv": ["check"]}]})
    assert product_checks.run("docs", tmp_path, lambda argv, cwd: SimpleNamespace(returncode=0), which=lambda name: name) == 0


@pytest.mark.parametrize("cwd", ["../outside", "/abs", "C:/abs", "a\\b", "app/../../x"])
def test_working_directories_stay_inside_the_repository(tmp_path, cwd):
    write(tmp_path, {"build": [{"argv": ["x"], "cwd": cwd}]})
    with pytest.raises(product_checks.ConfigError, match="inside the repository"):
        product_checks.load(tmp_path)


@pytest.mark.parametrize("step", [{"argv": []}, {"argv": "cargo test"}, {"argv": ["x"], "shell": True}, "cargo"])
def test_malformed_steps_are_refused(tmp_path, step):
    write(tmp_path, {"build": [step]})
    with pytest.raises(product_checks.ConfigError):
        product_checks.load(tmp_path)


def test_unknown_job_is_refused(tmp_path):
    write(tmp_path, {"build": [{"argv": ["x"]}]})
    with pytest.raises(product_checks.ConfigError, match="unknown job"):
        product_checks.run("other", tmp_path, lambda argv, cwd: SimpleNamespace(returncode=0))


def test_npm_runs_through_node_instead_of_its_batch_wrapper(tmp_path):
    (tmp_path / "node_modules" / "npm" / "bin").mkdir(parents=True)
    for name in ("npm.cmd", "node.exe", "node_modules/npm/bin/npm-cli.js"):
        (tmp_path / name).write_text("")
    argv = product_checks.resolve(["npm", "run", "build&calc"], lambda name: str(tmp_path / "npm.cmd"))
    assert argv == [str(tmp_path / "node.exe"), str(tmp_path / "node_modules/npm/bin/npm-cli.js"), "run", "build&calc"]


def test_other_batch_files_are_refused(tmp_path):
    with pytest.raises(product_checks.ConfigError, match="batch file"):
        product_checks.resolve(["tool", "x"], lambda name: str(tmp_path / "tool.bat"))


def test_a_program_is_run_from_its_resolved_path(tmp_path):
    assert product_checks.resolve(["cargo", "test"], lambda name: str(tmp_path / "cargo.exe")) == [
        str(tmp_path / "cargo.exe"), "test"]
    with pytest.raises(product_checks.ConfigError, match="not found"):
        product_checks.resolve(["missing"], lambda name: None)
