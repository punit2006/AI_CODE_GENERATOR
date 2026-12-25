"""Tests for in-session version history, unified diffs, and rollback."""

from __future__ import annotations

import pytest

from agent.history import (
    compute_unified_diff,
    record_version,
    rollback_to_version,
)


def test_record_and_diff_versions():
    versions = []
    versions = record_version(
        versions,
        source="agent",
        task="Add numbers",
        language="Python",
        code="def add(a, b):\n    return a + b\n",
        status="passed",
    )
    versions = record_version(
        versions,
        source="manual_edit",
        task="Add numbers",
        language="Python",
        code="def add(a: int, b: int) -> int:\n    return a + b\n",
        status="not_verified",
    )

    assert len(versions) == 2
    assert versions[0].version_id == 1
    assert versions[1].version_id == 2

    diff = compute_unified_diff(versions[0].code, versions[1].code, "v1", "v2")
    assert "-def add(a, b):" in diff
    assert "+def add(a: int, b: int) -> int:" in diff
    assert compute_unified_diff(versions[0].code, versions[0].code) == "(no changes)"


def test_rollback_is_non_destructive():
    versions = []
    versions = record_version(versions, "agent", "Task", "Python", "v1_code", "passed")
    versions = record_version(versions, "manual_edit", "Task", "Python", "v2_code", "not_verified")

    restored, updated = rollback_to_version(versions, target_version_id=1)
    assert len(updated) == 3
    assert restored.version_id == 3
    assert restored.code == "v1_code"
    assert restored.source == "rollback_to_v1"
    assert restored.status == "passed"


def test_rollback_invalid_id_raises():
    versions = record_version([], "agent", "Task", "Python", "v1_code", "passed")
    with pytest.raises(ValueError, match="not found"):
        rollback_to_version(versions, target_version_id=99)
