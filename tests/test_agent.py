"""Unit tests for the LangGraph self-correcting agent with mocked LLM and verifier."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agent.graph import generate_suggestions, parse_sections, run_coding_agent
from agent.schemas import ExecutionResult


def _make_response(code: str, tests: str, explanation: str = "Clean.", assumptions: str = "None") -> str:
    return (
        f"### CODE\n```python\n{code}\n```\n\n"
        f"### TESTS\n```python\n{tests}\n```\n\n"
        f"### EXPLANATION\n{explanation}\n\n"
        f"### ASSUMPTIONS\n{assumptions}\n"
    )


def test_parse_sections_extracts_all_blocks():
    raw = _make_response("def add(a, b): return a + b", "assert add(1, 2) == 3", "Adds two ints", "Ints only")
    parsed = parse_sections(raw)
    assert parsed["code"] == "def add(a, b): return a + b"
    assert parsed["tests"] == "assert add(1, 2) == 3"
    assert parsed["explanation"] == "Adds two ints"
    assert parsed["assumptions"] == "Ints only"


def test_agent_passes_on_first_try():
    fake_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content=_make_response("def f(): return 1", "assert f() == 1"))])
    )
    calls = []

    def passing_verifier(code: str, tests: str) -> ExecutionResult:
        calls.append((code, tests))
        return ExecutionResult(status="passed", stdout="1 passed")

    result = run_coding_agent(
        task="Return 1",
        language="Python",
        api_key="dummy",
        llm_factory=lambda _model: fake_llm,
        verifier_fn=passing_verifier,
    )

    assert result.status == "passed"
    assert result.total_retries == 0
    assert len(result.attempts) == 1
    assert len(calls) == 1


def test_agent_repairs_after_failure_and_passes():
    responses = [
        AIMessage(content=_make_response("def add(a, b): return a - b", "assert add(2, 3) == 5")),
        AIMessage(content=_make_response("def add(a, b): return a + b", "assert add(2, 3) == 5")),
    ]
    fake_llm = GenericFakeChatModel(messages=iter(responses))
    outcomes = iter(
        [
            ExecutionResult(status="failed", stderr="AssertionError: -1 != 5"),
            ExecutionResult(status="passed", stdout="OK"),
        ]
    )

    result = run_coding_agent(
        task="Add two numbers",
        language="Python",
        api_key="dummy",
        max_retries=3,
        llm_factory=lambda _model: fake_llm,
        verifier_fn=lambda _c, _t: next(outcomes),
    )

    assert result.status == "passed"
    assert result.total_retries == 1
    assert len(result.attempts) == 2
    assert result.attempts[0].verification.status == "failed"
    assert result.attempts[1].verification.status == "passed"
    assert "a + b" in result.final_code


def test_agent_stops_after_max_retries():
    responses = [
        AIMessage(content=_make_response(f"def bad_{i}(): pass", "assert False"))
        for i in range(4)
    ]
    fake_llm = GenericFakeChatModel(messages=iter(responses))

    result = run_coding_agent(
        task="Always fail",
        language="Python",
        api_key="dummy",
        max_retries=3,
        llm_factory=lambda _model: fake_llm,
        verifier_fn=lambda _c, _t: ExecutionResult(status="failed", stderr="AssertionError"),
    )

    # 1 initial attempt + 3 retries = 4 attempts total
    assert result.status == "failed"
    assert result.total_retries == 3
    assert len(result.attempts) == 4


def test_non_python_language_is_not_verified():
    fake_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content=_make_response("console.log(1);", "// test"))])
    )
    called = False

    def should_not_run(_c: str, _t: str) -> ExecutionResult:
        nonlocal called
        called = True
        return ExecutionResult(status="passed")

    result = run_coding_agent(
        task="Print 1",
        language="JavaScript",
        api_key="dummy",
        llm_factory=lambda _model: fake_llm,
        verifier_fn=should_not_run,
    )

    assert not called
    assert result.status == "not_verified"
    assert len(result.attempts) == 1


def test_default_verifier_never_executes_locally():
    fake_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content=_make_response("raise RuntimeError('boom')", "assert True"))])
    )

    result = run_coding_agent(
        task="Raise error",
        language="Python",
        api_key="dummy",
        llm_factory=lambda _model: fake_llm,
    )

    assert result.status == "not_verified"
    assert len(result.attempts) == 1


def test_generate_suggestions_with_mock_llm():
    fake_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content="- Add type hints\n- Handle empty input")])
    )
    out = generate_suggestions(
        task="Sort list",
        language="Python",
        code="def s(x): return sorted(x)",
        api_key="dummy",
        llm_factory=lambda _model: fake_llm,
    )
    assert "type hints" in out
