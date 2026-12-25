"""Pydantic data models for agent execution, attempts, and results."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

VerificationStatus = Literal["passed", "failed", "not_verified"]


class StructuredCodeOutput(BaseModel):
    """Pydantic-validated structured output from the code generation LLM."""

    code: str = Field(min_length=1, description="Clean, executable implementation code.")
    tests: str = Field(default="", description="Self-contained unit tests for the code.")
    explanation: str = Field(
        default="", description="Brief explanation of the solution and language choice."
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Explicit assumptions made."
    )

    def assumptions_text(self) -> str:
        """Return assumptions formatted as a single string."""
        if not self.assumptions:
            return "None"
        return "; ".join(self.assumptions)


class ExecutionResult(BaseModel):
    """Result of running generated code and tests in an isolated verifier."""

    status: VerificationStatus = "not_verified"
    stdout: str = ""
    stderr: str = ""
    error_summary: str = ""


class AttemptRecord(BaseModel):
    """Single generation or repair attempt recorded by the LangGraph loop."""

    attempt_number: int = Field(ge=1)
    model_used: str
    code: str
    tests: str = ""
    explanation: str = ""
    assumptions: str = ""
    verification: ExecutionResult
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class AgentResult(BaseModel):
    """Final output returned by the self-correcting coding agent."""

    task: str
    language: str
    final_code: str
    final_tests: str = ""
    explanation: str = ""
    assumptions: str = ""
    status: VerificationStatus = "not_verified"
    attempts: list[AttemptRecord] = Field(default_factory=list)
    total_retries: int = 0
