"""Self-correcting LangGraph coding agent package."""

from agent.graph import build_coding_graph, generate_suggestions, run_coding_agent
from agent.history import (
    CodeVersion,
    compute_unified_diff,
    record_version,
    rollback_to_version,
)
from agent.sandbox import run_in_e2b_sandbox
from agent.schemas import (
    AgentResult,
    AttemptRecord,
    ExecutionResult,
    StructuredCodeOutput,
)

__all__ = [
    "AgentResult",
    "AttemptRecord",
    "CodeVersion",
    "ExecutionResult",
    "StructuredCodeOutput",
    "build_coding_graph",
    "compute_unified_diff",
    "generate_suggestions",
    "record_version",
    "rollback_to_version",
    "run_coding_agent",
    "run_in_e2b_sandbox",
]
