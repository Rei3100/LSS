"""Boundary and live state checks in whatsnext."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event

import pytest

from scripts import storage_sweep, whatsnext


@pytest.fixture
def live_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(whatsnext, "command", lambda *_: None)
    monkeypatch.setattr(whatsnext, "check", lambda *_: {})
    return lambda env: whatsnext.snapshot(tmp_path, env)


@pytest.fixture
def deployment(tmp_path):
    home = tmp_path / "gate"
    root = tmp_path / "deployment"
    identity = "a" * 64
    release = root / "releases" / identity
    home.mkdir()
    release.mkdir(parents=True)
    (home / "gates-manifest.json").write_text(json.dumps({"schema_version": 2, "deploy_root": str(root)}),
                                              encoding="utf-8-sig")
    gate = whatsnext.deploy_gated
    layout = gate.load_layout()
    (home / "deploy-layout.json").write_bytes((whatsnext.ROOT / gate.LAYOUT_PATH).read_bytes())
    executable = release / layout["executable"]
    executable.touch()
    return {"LSS_DEPLOY_GATE_HOME": str(home)}, root, identity, executable


def test_deployment_uses_installed_manifest_and_gate_selection(live_snapshot, deployment, monkeypatch):
    env, root, identity, executable = deployment
    whatsnext.deploy_gated.switch(root, identity)
    env["AN_DEPLOY_ROOT"] = str(root / "installer-override")
    monkeypatch.setattr(whatsnext.deploy_gated, "running_executables", lambda: [executable])
    result = live_snapshot(env)
    assert result["deployed_version"]["status"] == "PRESENT"
    assert result["deployed_version"]["bundle_id"] == identity
    assert result["product_usage"]["status"] == "PRESENT"
    assert str(root) not in str(result["deployed_version"])
    assert str(executable) not in str(result["product_usage"])


@pytest.mark.parametrize("record, status", [(None, "UNKNOWN"), (b" \n", "ABSENT"),
                                             (b"wrong-id", "INVALID"), (b"\xff", "INVALID")])
def test_deployment_pointer_distinguishes_missing_empty_and_invalid(live_snapshot, deployment, record, status):
    env, root, _, _ = deployment
    if record is not None:
        (root / "current.txt").write_bytes(record)
    result = live_snapshot(env)
    assert result["deployed_version"]["status"] == status
    assert result["deployed_version"]["reason"]
    assert result["product_usage"]["status"] == ("INVALID" if status == "INVALID" else "UNKNOWN")


def test_missing_and_invalid_installed_manifest(live_snapshot, tmp_path):
    env = {"LSS_DEPLOY_GATE_HOME": str(tmp_path)}
    assert live_snapshot(env)["deployed_version"]["status"] == "UNKNOWN"
    manifest = tmp_path / "gates-manifest.json"
    manifest.write_text("{", encoding="utf-8")
    result = live_snapshot(env)["deployed_version"]
    assert result["status"] == "INVALID"
    assert result["reason"] and str(tmp_path) not in result["reason"]


def test_denied_gate_manifest_does_not_abort_snapshot(tmp_path, monkeypatch):
    manifest = tmp_path / "gates-manifest.json"
    stat = Path.stat

    def denied(path, *args, **kwargs):
        if path == manifest:
            raise PermissionError(str(path))
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    monkeypatch.setattr(whatsnext, "command", lambda *_: None)
    monkeypatch.setattr(whatsnext.shutil, "which", lambda _: None)
    result = whatsnext.snapshot(tmp_path, {"LSS_DEPLOY_GATE_HOME": str(tmp_path)})
    assert result["deployed_version"]["status"] == "INVALID"
    assert result["environment"]["checks"]["gate_manifest"] == "FAIL"
    assert result["evidence_resolution"]["status"] == "UNKNOWN"


def test_product_usage_checks_full_executable_path(live_snapshot, deployment, monkeypatch):
    env, root, identity, executable = deployment
    whatsnext.deploy_gated.switch(root, identity)
    other = executable.parent.with_name("b" * 64) / executable.name
    monkeypatch.setattr(whatsnext.deploy_gated, "running_executables", lambda: [other])
    assert live_snapshot(env)["product_usage"]["status"] == "ABSENT"
    executable.unlink()
    assert live_snapshot(env)["product_usage"]["status"] == "UNKNOWN"


def test_process_listing_failure_does_not_hide_selection(live_snapshot, deployment, monkeypatch):
    env, root, identity, _ = deployment
    whatsnext.deploy_gated.switch(root, identity)

    def denied():
        raise PermissionError(str(root))

    monkeypatch.setattr(whatsnext.deploy_gated, "running_executables", denied)
    result = live_snapshot(env)
    assert result["deployed_version"]["bundle_id"] == identity
    assert result["product_usage"]["status"] == "INVALID"
    assert str(root) not in result["product_usage"]["reason"]


def test_evidence_directory_states(live_snapshot, tmp_path):
    evidence = tmp_path / "evidence"
    env = {"AN_EVIDENCE_DIR": str(evidence)}
    assert live_snapshot({})["evidence_resolution"]["status"] == "UNKNOWN"
    assert live_snapshot(env)["evidence_resolution"]["status"] == "UNKNOWN"
    evidence.mkdir()
    assert live_snapshot(env)["evidence_resolution"]["status"] == "ABSENT"
    receipt = evidence / "receipt.json"
    receipt.touch()
    assert live_snapshot(env)["evidence_resolution"]["status"] == "PRESENT"
    result = live_snapshot({"AN_EVIDENCE_DIR": str(receipt)})["evidence_resolution"]
    assert result["status"] == "INVALID"
    assert result["reason"] and str(receipt) not in result["reason"]


def test_evidence_directory_read_failure(live_snapshot, tmp_path, monkeypatch):
    def denied(path):
        raise PermissionError(path)

    monkeypatch.setattr(whatsnext.os, "scandir", denied)
    result = live_snapshot({"AN_EVIDENCE_DIR": str(tmp_path)})["evidence_resolution"]
    assert result["status"] == "INVALID"
    assert result["reason"] and str(tmp_path) not in result["reason"]


def test_slow_process_listing_times_out(live_snapshot, deployment, monkeypatch):
    env, root, identity, _ = deployment
    whatsnext.deploy_gated.switch(root, identity)
    release_listing = Event()

    def delayed():
        release_listing.wait(2)
        return []

    monkeypatch.setattr(whatsnext.deploy_gated, "running_executables", delayed)
    try:
        result = live_snapshot(env)
        assert result["deployed_version"]["status"] == "PRESENT"
        assert result["product_usage"] == {"status": "INVALID", "reason": "Lookup timed out"}
    finally:
        release_listing.set()


NOW = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
def OPEN(kind):
    return {"state": "open"}


def test_delegation_check_lists_open_kind_without_local_reason():
    delegations = [
        {"at": "2026-12-02T01:00:00Z", "job": "draft-a", "kind": "code", "local": ""},
        {"at": "2026-12-02T02:00:00Z", "job": "draft-b", "kind": "test"},
        {"at": "2026-12-02T03:00:00Z", "job": "draft-c", "kind": "code", "local": "strata blocked: memory"},
        {"at": "2026-12-02T04:00:00Z", "job": "audit", "kind": "review", "local": ""},
    ]
    ledger = [{"at": "2026-11-16T00:00:36Z", "kind": "code"},
              {"at": "2026-11-20T00:00:00Z", "kind": "code", "reopen": "new model"}]
    result = whatsnext.delegation_check(delegations, ledger, {"test", "code"})
    assert result["unexplained_cloud_drafts"] == ["draft-a", "draft-b"]
    assert result["last_local_draft"] == "2026-11-16T00:00:36Z"
    assert result["open_kinds"] == ["code", "test"]


def test_delegation_check_closed_kind_and_empty_ledger():
    result = whatsnext.delegation_check([{"job": "x", "kind": "harness", "local": None}], [], {"code"})
    assert result == {"last_local_draft": None, "open_kinds": ["code"], "unexplained_cloud_drafts": []}


@pytest.mark.parametrize("row", [{"job": "a", "kind": []}, {"kind": "code", "local": ""}, {"job": "a"}])
def test_delegation_check_rejects_rows_without_job_or_kind(row):
    with pytest.raises(ValueError):
        whatsnext.delegation_check([row], [], {"code"})


def _record(tmp_path, text):
    (tmp_path / "run").mkdir(exist_ok=True)
    (tmp_path / "run" / "delegations.jsonl").write_bytes(text)


def test_local_drafting_reads_record_and_ledger(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"at": "2026-11-16T00:00:36Z", "kind": "test"}\n', encoding="utf-8")
    assert whatsnext.local_drafting(tmp_path, ledger, OPEN)["status"] == "UNKNOWN"
    _record(tmp_path, b'\xef\xbb\xbf{"job": "d", "kind": "test", "local": ""}\n\n')
    result = whatsnext.local_drafting(tmp_path, ledger, OPEN)
    assert result["status"] == "PASS" and result["unexplained_cloud_drafts"] == ["d"]
    assert result["last_local_draft"] == "2026-11-16T00:00:36Z"
    assert whatsnext.local_drafting(tmp_path, tmp_path / "absent.jsonl", OPEN)["status"] == "UNKNOWN"


@pytest.mark.parametrize("text", [b"not-json\n", b'{"job": "d", "kind": "test"}\n\xff\n', b"[1]\n"])
def test_unreadable_record_is_unknown_not_empty(tmp_path, text):
    _record(tmp_path, text)
    result = whatsnext.guarded(lambda: whatsnext.local_drafting(tmp_path, tmp_path / "ledger.jsonl", OPEN))
    assert result["status"] == "UNKNOWN"


def test_broken_ledger_row_is_unknown(tmp_path):
    _record(tmp_path, b'{"job": "d", "kind": "code", "local": ""}\n')
    (tmp_path / "ledger.jsonl").write_text('{"kind": "code"}\n', encoding="utf-8")
    def verdict(kind):
        raise KeyError("paying")
    result = whatsnext.guarded(lambda: whatsnext.local_drafting(tmp_path, tmp_path / "ledger.jsonl", verdict))
    assert result["status"] == "UNKNOWN" and "paying" in result["reason"]


def test_task_health_marks_stale_failed_missing_and_never_run():
    rows = [
        {"name": "fresh", "state": "Ready", "last_result": 0, "last_run": NOW - timedelta(hours=2)},
        {"name": "old", "state": "Ready", "last_result": 0, "last_run": NOW - timedelta(hours=30)},
        {"name": "old-weekly", "state": "Ready", "last_result": 0, "last_run": NOW - timedelta(hours=30)},
        {"name": "failed", "state": "Ready", "last_result": 1, "last_run": NOW - timedelta(hours=1)},
        {"name": "never", "state": "Ready", "last_result": 267011, "last_run": None},
        {"name": "gone", "state": "missing"},
    ]
    health = {row["name"]: row for row in whatsnext.task_health(rows, NOW, {"old-weekly": 200})}
    assert health["fresh"]["warning"] is False and health["fresh"]["age_hours"] == 2.0
    assert health["old"]["warning"] is True
    assert health["old-weekly"]["warning"] is False
    assert health["failed"]["warning"] is True
    assert health["never"]["warning"] is True and health["never"]["age_hours"] is None
    assert health["gone"]["warning"] is True


def _config(tmp_path, value):
    (tmp_path / "watched-tasks.json").write_text(json.dumps(value), encoding="utf-8")


def test_watched_tasks_passes_names_by_environment_and_parses_answer(tmp_path):
    _config(tmp_path, {"tasks": [{"name": "\\Maintenance\\Clean'up", "max_age_hours": 48}]})
    seen = {}
    def runner(script, env):
        seen["names"] = json.loads(env["WHATSNEXT_TASKS"])
        seen["script"] = script
        last = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
        return json.dumps([{"name": "\\Maintenance\\Clean'up", "state": "Ready", "last_result": 0, "last_run": last}])
    result = whatsnext.watched_tasks(tmp_path, runner)
    assert seen["names"] == ["\\Maintenance\\Clean'up"] and "Clean'up" not in seen["script"]
    assert result["status"] == "PASS" and result["tasks"][0]["warning"] is False


@pytest.mark.parametrize("exit_code", [0, 1])
def test_watched_sweep_links_latest_apply_record_on_failure(tmp_path, exit_code):
    sweep = r"\DevEnv Storage Sweep"
    _config(tmp_path, {"tasks": [{"name": sweep}, {"name": r"\Other Task"}]})
    directory = tmp_path / storage_sweep.RUN_RECORD_DIR
    directory.mkdir()
    for day, mode in [(1, "apply"), (2, "apply"), (3, "check")]:
        (directory / f"2026120{day}T010000.000000Z-{mode}-{'a' * 32}.jsonl").touch()

    def runner(script, env):
        return json.dumps([
            {"name": sweep, "state": "Ready", "last_result": exit_code, "last_run": NOW.isoformat()},
            {"name": r"\Other Task", "state": "Ready", "last_result": 1, "last_run": NOW.isoformat()},
        ])

    sweep_task, other_task = whatsnext.watched_tasks(tmp_path, runner)["tasks"]
    if exit_code:
        assert sweep_task["latest_apply_record"] == str(directory / f"20261202T010000.000000Z-apply-{'a' * 32}.jsonl")
    else:
        assert "latest_apply_record" not in sweep_task
    assert "latest_apply_record" not in other_task


@pytest.mark.parametrize("answer", ["", '{"name": "\\\\A", "state": "Ready"}', "[null]", "[]",
                                    '[{"name": "\\\\Other\\\\A", "state": "Ready"}]'])
def test_watched_tasks_unexpected_answer_is_unknown(tmp_path, answer):
    _config(tmp_path, {"tasks": [{"name": "\\A"}]})
    result = whatsnext.guarded(lambda: whatsnext.watched_tasks(tmp_path, lambda script, env: answer))
    assert result["status"] == "UNKNOWN"


def test_watched_tasks_query_failure_is_unknown(tmp_path):
    _config(tmp_path, {"tasks": [{"name": "\\A"}]})
    def runner(script, env):
        raise ValueError("Task Scheduler query failed")
    assert whatsnext.guarded(lambda: whatsnext.watched_tasks(tmp_path, runner))["status"] == "UNKNOWN"


@pytest.mark.parametrize("config", [[], {"tasks": [None]}, {"tasks": [{}]}, {"tasks": []},
                                    {"tasks": [{"name": "Cleanup"}]},
                                    {"tasks": [{"name": "\\Cleanup", "max_age_hours": None}]},
                                    {"tasks": [{"name": "\\Cleanup", "max_age_hours": True}]}])
def test_watched_tasks_invalid_config_is_unknown(tmp_path, config):
    _config(tmp_path, config)
    result = whatsnext.guarded(lambda: whatsnext.watched_tasks(tmp_path, lambda script, env: "[]"))
    assert result["status"] == "UNKNOWN"


def test_watched_tasks_unknown_without_config(tmp_path):
    assert whatsnext.watched_tasks(tmp_path)["status"] == "UNKNOWN"


def test_claude_usage_reports_pace_and_unknown(tmp_path):
    now = datetime(2026, 12, 2, 3, 30, tzinfo=timezone.utc)
    assert whatsnext.claude_usage(tmp_path, now)["status"] == "UNKNOWN"
    (tmp_path / "long-run.json").write_text(json.dumps({"until": (now + timedelta(hours=9)).isoformat()}), encoding="utf-8")
    doc = {"recorded_at": now.isoformat(), "rate_limits": {
        "five_hour": {"used_percentage": 75, "resets_at": (now + timedelta(hours=1)).timestamp()}}}
    usage_file = tmp_path / "claude-usage.json"
    usage_file.write_text(json.dumps(doc), encoding="utf-8")
    found = whatsnext.claude_usage(tmp_path, now)
    assert found["status"] == "ON_PACE" and found["windows"]["seven_day"]["status"] == "UNKNOWN"
    doc["rate_limits"]["seven_day"] = {"used_percentage": 56, "resets_at": (now + timedelta(hours=5)).timestamp()}
    usage_file.write_text(json.dumps(doc), encoding="utf-8")
    found = whatsnext.claude_usage(tmp_path, now)
    assert found["status"] == "MORE_WANTED" and found["long_run"] is True
    assert found["windows"]["five_hour"]["expected"] == 79.2
