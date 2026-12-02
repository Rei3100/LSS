"""Boundary checks in whatsnext: unexplained cloud drafts and stale scheduled tasks."""
from datetime import datetime, timedelta, timezone

from scripts import whatsnext

NOW = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)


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


def test_local_drafting_unknown_without_record(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"at": "2026-11-16T00:00:36Z", "kind": "test"}\n', encoding="utf-8")
    verdict = lambda kind: {"state": "open"}
    assert whatsnext.local_drafting(tmp_path, ledger, verdict) == {"status": "UNKNOWN"}
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "delegations.jsonl").write_text(
        '{"job": "d", "kind": "test", "local": ""}\nnot json\n', encoding="utf-8")
    result = whatsnext.local_drafting(tmp_path, ledger, verdict)
    assert result["status"] == "PASS" and result["unexplained_cloud_drafts"] == ["d"]
    assert result["last_local_draft"] == "2026-11-16T00:00:36Z"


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


def test_watched_tasks_unknown_without_config(tmp_path):
    assert whatsnext.watched_tasks(tmp_path) == {"status": "UNKNOWN"}
