"""Explicit temporary machine scope for tests that exercise storage mutation."""

import pytest


def machine_policy(tmp_path):
    """Declare synthetic provenance and protections, never load private config."""
    protected = tmp_path / "protected"
    return {
        "_machine_overlay": str(tmp_path / "storage_policy.local.json"),
        "never": [str(protected)],
        "protected_packages": [str(protected / "package")],
        "model_stores": [str(protected / "models")],
        "frozen_roots": [str(protected / "frozen")],
    }


@pytest.fixture
def queue_storage_policy(tmp_path):
    return {**machine_policy(tmp_path), "schema_version": 1, "hot_volume": tmp_path.anchor,
            "local_state_root": str(tmp_path / "state"), "archive_root": str(tmp_path / "archive"),
            "receipts_root": str(tmp_path / "receipts"), "start_free_gb": 0, "target_free_gb": 0,
            "min_idle_hours": 48, "min_candidate_gb": 0, "candidates": [],
            "storage_budget": {"floor_gb": 0, "default_job_gb": 0}}
