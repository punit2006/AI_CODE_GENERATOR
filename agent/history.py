"""In-session version history, unified diffs, and non-destructive rollback."""

from __future__ import annotations

import difflib
from datetime import datetime, timezone

from pydantic import BaseModel

from agent.schemas import VerificationStatus


class CodeVersion(BaseModel):
    """Snapshot of a code revision in the current session."""

    version_id: int
    timestamp_utc: str
    source: str  # "agent" | "suggestions" | "custom_change" | "manual_edit" | "rollback"
    task: str
    language: str
    code: str
    status: VerificationStatus = "not_verified"


def record_version(
    versions: list[CodeVersion],
    source: str,
    task: str,
    language: str,
    code: str,
    status: VerificationStatus = "not_verified",
) -> list[CodeVersion]:
    """Append a new CodeVersion snapshot and return the updated list."""
    next_id = (versions[-1].version_id + 1) if versions else 1
    entry = CodeVersion(
        version_id=next_id,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        source=source,
        task=task,
        language=language,
        code=code,
        status=status,
    )
    return [*versions, entry]


def compute_unified_diff(
    old_code: str,
    new_code: str,
    from_label: str = "previous",
    to_label: str = "current",
) -> str:
    """Return a unified diff string between two code snapshots."""
    diff_lines = list(
        difflib.unified_diff(
            old_code.splitlines(),
            new_code.splitlines(),
            fromfile=from_label,
            tofile=to_label,
            lineterm="",
        )
    )
    if not diff_lines:
        return "(no changes)"
    return "\n".join(diff_lines)


def rollback_to_version(
    versions: list[CodeVersion],
    target_version_id: int,
) -> tuple[CodeVersion, list[CodeVersion]]:
    """Restore a prior version non-destructively by appending a rollback entry."""
    target = next((v for v in versions if v.version_id == target_version_id), None)
    if target is None:
        raise ValueError(f"Version {target_version_id} not found.")

    updated = record_version(
        versions=versions,
        source=f"rollback_to_v{target_version_id}",
        task=target.task,
        language=target.language,
        code=target.code,
        status=target.status,
    )
    return updated[-1], updated
