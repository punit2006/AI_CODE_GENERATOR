"""LangGraph self-correcting coding agent with bounded retries."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

import config
from agent.prompts import CODE_GEN_PROMPT, REPAIR_PROMPT, SUGGESTION_PROMPT
from agent.sandbox import run_in_e2b_sandbox
from agent.schemas import (
    AgentResult,
    AttemptRecord,
    ExecutionResult,
    StructuredCodeOutput,
)

VerifierFn = Callable[[str, str], ExecutionResult]
LLMFactory = Callable[[str], Any]
ProgressCallback = Callable[[str, dict[str, Any]], None]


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
    initial_model: str
    escalation_model: str
    enable_routing: bool
    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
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


def _extract_token_usage(ai_msg: Any) -> tuple[int, int, int]:
    """Extract (input_tokens, output_tokens, total_tokens) from a LangChain AIMessage."""
    usage = getattr(ai_msg, "usage_metadata", None) or {}
    if isinstance(usage, dict) and usage:
        inp = int(usage.get("input_tokens", 0) or 0)
        out = int(usage.get("output_tokens", 0) or 0)
        tot = int(usage.get("total_tokens", inp + out) or (inp + out))
        return inp, out, tot
    resp_meta = getattr(ai_msg, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage") or {}
    if isinstance(token_usage, dict) and token_usage:
        inp = int(token_usage.get("prompt_tokens", 0) or 0)
        out = int(token_usage.get("completion_tokens", 0) or 0)
        tot = int(token_usage.get("total_tokens", inp + out) or (inp + out))
        return inp, out, tot
    return 0, 0, 0


def _invoke_structured(
    llm: Any,
    prompt_template: Any,
    variables: dict[str, Any],
) -> tuple[StructuredCodeOutput, int, int, int]:
    """Invoke LLM with Pydantic StructuredCodeOutput, falling back to section parsing."""
    if hasattr(llm, "with_structured_output"):
        try:
            structured_llm = llm.with_structured_output(
                StructuredCodeOutput, include_raw=True
            )
            res = (prompt_template | structured_llm).invoke(variables)
            if isinstance(res, dict) and res.get("parsed") is not None:
                parsed_obj = res["parsed"]
                if not isinstance(parsed_obj, StructuredCodeOutput):
                    parsed_obj = StructuredCodeOutput.model_validate(parsed_obj)
                inp, out, tot = _extract_token_usage(res.get("raw"))
                return parsed_obj, inp, out, tot
        except (NotImplementedError, ValueError, TypeError):
            pass
        except Exception as exc:
            # Fall back to raw text + Pydantic validation on Groq tool/schema errors
            if "tool_use_failed" not in str(exc) and "400" not in str(exc):
                raise

    ai_msg = (prompt_template | llm).invoke(variables)
    inp, out, tot = _extract_token_usage(ai_msg)
    raw = getattr(ai_msg, "content", str(ai_msg))
    sections = parse_sections(raw)
    assumptions_raw = sections.get("assumptions", "").strip()
    assumptions_list = (
        [
            line.lstrip("-*• ").strip()
            for line in assumptions_raw.splitlines()
            if line.strip() and line.strip().lower() != "none"
        ]
        if assumptions_raw
        else []
    )
    validated = StructuredCodeOutput(
        code=sections["code"] or raw.strip() or "# empty",
        tests=sections["tests"],
        explanation=sections["explanation"],
        assumptions=assumptions_list,
    )
    return validated, inp, out, tot


def select_model_for_attempt(
    retry_count: int,
    initial_model: str = config.SMALL_MODEL,
    escalation_model: str = config.LARGE_MODEL,
    enable_routing: bool = True,
) -> str:
    """Route attempt 0 to the small/fast model and retries to the large model."""
    if enable_routing and retry_count >= 1:
        return escalation_model
    return initial_model


def build_coding_graph(
    llm_factory: LLMFactory,
    verifier_fn: VerifierFn | None = None,
    model_name: str = config.SMALL_MODEL,
    escalation_model: str = config.LARGE_MODEL,
    enable_routing: bool = True,
):
    """Build and compile the LangGraph self-correcting generate->verify->repair graph."""
    verifier = verifier_fn or default_unverified_verifier

    def generate_node(state: AgentState) -> dict[str, Any]:
        active_model = select_model_for_attempt(
            retry_count=state.get("retry_count", 0),
            initial_model=state.get("initial_model") or model_name,
            escalation_model=state.get("escalation_model") or escalation_model,
            enable_routing=state.get("enable_routing", enable_routing),
        )
        llm = llm_factory(active_model)
        is_repair = bool(state.get("error_feedback"))

        t0 = time.perf_counter()
        if is_repair:
            structured, inp_tok, out_tok, tot_tok = _invoke_structured(
                llm,
                REPAIR_PROMPT,
                {
                    "task": state["task"],
                    "language": state["language"],
                    "code": state.get("code", ""),
                    "tests": state.get("tests", ""),
                    "error_feedback": state.get("error_feedback", ""),
                },
            )
        else:
            structured, inp_tok, out_tok, tot_tok = _invoke_structured(
                llm,
                CODE_GEN_PROMPT,
                {
                    "task": state["task"],
                    "language": state["language"],
                },
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "code": structured.code,
            "tests": structured.tests,
            "explanation": structured.explanation,
            "assumptions": structured.assumptions_text(),
            "model_used": active_model,
            "latency_ms": elapsed_ms,
            "input_tokens": inp_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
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
                latency_ms=float(state.get("latency_ms", 0.0)),
                input_tokens=int(state.get("input_tokens", 0)),
                output_tokens=int(state.get("output_tokens", 0)),
                total_tokens=int(state.get("total_tokens", 0)),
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
    model_name: str = config.SMALL_MODEL,
    escalation_model: str = config.LARGE_MODEL,
    enable_routing: bool = True,
    on_event: ProgressCallback | None = None,
) -> AgentResult:
    """Run the self-correcting coding agent, streaming node updates if on_event is given."""
    factory = llm_factory or _default_llm_factory(api_key)
    resolved_verifier = verifier_fn or (
        lambda code, tests: run_in_e2b_sandbox(code, tests, e2b_api_key=e2b_api_key)
    )
    app = build_coding_graph(
        llm_factory=factory,
        verifier_fn=resolved_verifier,
        model_name=model_name,
        escalation_model=escalation_model,
        enable_routing=enable_routing,
    )

    initial_state: AgentState = {
        "task": task,
        "language": language,
        "retry_count": 0,
        "max_retries": max_retries,
        "model_used": model_name,
        "initial_model": model_name,
        "escalation_model": escalation_model,
        "enable_routing": enable_routing,
        "attempts": [],
    }

    final_state: dict[str, Any] = dict(initial_state)
    for event in app.stream(initial_state, stream_mode="updates"):
        for node_name, update in event.items():
            if isinstance(update, dict):
                final_state.update(update)
                if on_event is not None:
                    on_event(node_name, update)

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
