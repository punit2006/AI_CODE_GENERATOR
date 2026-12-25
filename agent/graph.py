"""LangGraph self-correcting coding agent with bounded retries."""

from __future__ import annotations

import re
from typing import Any, Callable, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

import config
from agent.prompts import CODE_GEN_PROMPT, REPAIR_PROMPT, SUGGESTION_PROMPT
from agent.sandbox import run_in_e2b_sandbox
from agent.schemas import AgentResult, AttemptRecord, ExecutionResult

VerifierFn = Callable[[str, str], ExecutionResult]
LLMFactory = Callable[[str], Any]


class AgentState(TypedDict, total=False):
    """State passed between LangGraph nodes."""

    task: str
    language: str
    code: str
    tests: str
    explanation: str
    assumptions: str
    error_feedback: str
    retry_count: int
    max_retries: int
    model_used: str
    status: str
    attempts: list[AttemptRecord]


def _strip_code_fence(block: str) -> str:
    """Remove surrounding markdown triple-backtick fences if present."""
    cleaned = block.strip()
    match = re.match(r"^```[^\n]*\n(.*?)\n```$", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned


def parse_sections(raw_text: str) -> dict[str, str]:
    """Extract CODE, TESTS, EXPLANATION, and ASSUMPTIONS sections from LLM output."""
    headers = ["CODE", "TESTS", "EXPLANATION", "ASSUMPTIONS"]
    pattern = re.compile(
        r"^###\s+(CODE|TESTS|EXPLANATION|ASSUMPTIONS)\s*$",
        flags=re.MULTILINE | re.IGNORECASE,
    )
    matches = list(pattern.finditer(raw_text))
    if not matches:
        return {
            "code": _strip_code_fence(raw_text),
            "tests": "",
            "explanation": "",
            "assumptions": "",
        }

    sections: dict[str, str] = {h.lower(): "" for h in headers}
    for idx, match in enumerate(matches):
        key = match.group(1).lower()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        content = raw_text[start:end].strip()
        if key in ("code", "tests"):
            content = _strip_code_fence(content)
        sections[key] = content
    return sections


def default_unverified_verifier(code: str, tests: str) -> ExecutionResult:
    """Safe default verifier when no sandbox is configured (never runs locally)."""
    return ExecutionResult(
        status="not_verified",
        error_summary="Sandbox not configured; code was not executed locally.",
    )


def _default_llm_factory(api_key: str) -> LLMFactory:
    def _create(model_name: str) -> ChatGroq:
        return ChatGroq(
            temperature=config.DEFAULT_TEMPERATURE,
            model=model_name,
            api_key=api_key,
        )

    return _create


def build_coding_graph(
    llm_factory: LLMFactory,
    verifier_fn: VerifierFn | None = None,
):
    """Build and compile the LangGraph self-correcting generate->verify->repair graph."""
    verifier = verifier_fn or default_unverified_verifier
    parser = StrOutputParser()

    def generate_node(state: AgentState) -> dict[str, Any]:
        model_name = config.SMALL_MODEL
        llm = llm_factory(model_name)
        is_repair = bool(state.get("error_feedback"))

        if is_repair:
            chain = REPAIR_PROMPT | llm | parser
            raw = chain.invoke(
                {
                    "task": state["task"],
                    "language": state["language"],
                    "code": state.get("code", ""),
                    "tests": state.get("tests", ""),
                    "error_feedback": state.get("error_feedback", ""),
                }
            )
        else:
            chain = CODE_GEN_PROMPT | llm | parser
            raw = chain.invoke(
                {
                    "task": state["task"],
                    "language": state["language"],
                }
            )

        parsed = parse_sections(raw)
        return {
            "code": parsed["code"],
            "tests": parsed["tests"],
            "explanation": parsed["explanation"],
            "assumptions": parsed["assumptions"],
            "model_used": model_name,
        }

    def verify_node(state: AgentState) -> dict[str, Any]:
        language = state["language"].strip().lower()
        if language != "python":
            verification = ExecutionResult(
                status="not_verified",
                error_summary=f"Execution only supported for Python (got '{state['language']}').",
            )
        else:
            verification = verifier(state.get("code", ""), state.get("tests", ""))

        attempts = list(state.get("attempts", []))
        attempt_num = len(attempts) + 1
        attempts.append(
            AttemptRecord(
                attempt_number=attempt_num,
                model_used=state.get("model_used", config.SMALL_MODEL),
                code=state.get("code", ""),
                tests=state.get("tests", ""),
                explanation=state.get("explanation", ""),
                assumptions=state.get("assumptions", ""),
                verification=verification,
            )
        )

        feedback = verification.stderr or verification.error_summary
        return {
            "status": verification.status,
            "error_feedback": feedback if verification.status == "failed" else "",
            "attempts": attempts,
        }

    def prepare_repair_node(state: AgentState) -> dict[str, Any]:
        return {"retry_count": state.get("retry_count", 0) + 1}

    def route_after_verify(state: AgentState) -> str:
        status = state.get("status", "not_verified")
        if status in ("passed", "not_verified"):
            return "end"
        if state.get("retry_count", 0) >= state.get("max_retries", config.MAX_RETRIES):
            return "end"
        return "repair"

    graph = StateGraph(AgentState)
    graph.add_node("generate", generate_node)
    graph.add_node("verify", verify_node)
    graph.add_node("prepare_repair", prepare_repair_node)

    graph.add_edge(START, "generate")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {"repair": "prepare_repair", "end": END},
    )
    graph.add_edge("prepare_repair", "generate")

    return graph.compile()


def run_coding_agent(
    task: str,
    language: str,
    api_key: str,
    max_retries: int = config.MAX_RETRIES,
    llm_factory: LLMFactory | None = None,
    verifier_fn: VerifierFn | None = None,
    e2b_api_key: str | None = None,
) -> AgentResult:
    """Run the self-correcting coding agent and return structured attempt history."""
    factory = llm_factory or _default_llm_factory(api_key)
    resolved_verifier = verifier_fn or (
        lambda code, tests: run_in_e2b_sandbox(code, tests, e2b_api_key=e2b_api_key)
    )
    app = build_coding_graph(llm_factory=factory, verifier_fn=resolved_verifier)

    final_state = app.invoke(
        {
            "task": task,
            "language": language,
            "retry_count": 0,
            "max_retries": max_retries,
            "attempts": [],
        }
    )

    return AgentResult(
        task=task,
        language=language,
        final_code=final_state.get("code", ""),
        final_tests=final_state.get("tests", ""),
        explanation=final_state.get("explanation", ""),
        assumptions=final_state.get("assumptions", ""),
        status=final_state.get("status", "not_verified"),
        attempts=final_state.get("attempts", []),
        total_retries=final_state.get("retry_count", 0),
    )


def generate_suggestions(
    task: str,
    language: str,
    code: str,
    api_key: str,
    llm_factory: LLMFactory | None = None,
) -> str:
    """Generate code review improvement suggestions for the current code."""
    factory = llm_factory or _default_llm_factory(api_key)
    llm = factory(config.SMALL_MODEL)
    chain = SUGGESTION_PROMPT | llm | StrOutputParser()
    return chain.invoke({"task": task, "language": language, "code": code})
