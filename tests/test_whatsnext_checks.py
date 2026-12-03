"""Boundary checks in whatsnext: unexplained cloud drafts and stale scheduled tasks."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from scripts import storage_sweep, whatsnext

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
