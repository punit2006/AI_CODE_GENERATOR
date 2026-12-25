"""Unit tests for the LangGraph self-correcting agent with mocked LLM and verifier."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent.graph import generate_suggestions, parse_sections, run_coding_agent
from agent.schemas import ExecutionResult, StructuredCodeOutput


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


def test_structured_output_and_streaming_events():
    class _StructuredFakeLLM:
        def with_structured_output(self, schema, include_raw=False):
            def _call(_prompt_value):
                parsed = schema(
                    code="def sq(x): return x * x",
                    tests="assert sq(3) == 9",
                    explanation="Squares x",
                    assumptions=["Numeric input"],
                )
                raw = AIMessage(
                    content="{}",
                    usage_metadata={"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
                )
                return {"raw": raw, "parsed": parsed} if include_raw else parsed

            return RunnableLambda(_call)

    events: list[str] = []
    result = run_coding_agent(
        task="Square a number",
        language="Python",
        api_key="dummy",
        llm_factory=lambda _m: _StructuredFakeLLM(),
        verifier_fn=lambda _c, _t: ExecutionResult(status="passed", stdout="ok"),
        on_event=lambda node, _upd: events.append(node),
    )

    assert result.status == "passed"
    assert result.assumptions == "Numeric input"
    assert result.attempts[0].total_tokens == 30
    assert events == ["generate", "verify"]


def test_structured_code_output_validation():
    obj = StructuredCodeOutput(
        code="print(1)",
        tests="assert True",
        explanation="Prints 1",
        assumptions=["Python 3"],
    )
    assert obj.assumptions_text() == "Python 3"


def test_model_routing_escalates_on_retries():
    import config

    models_called: list[str] = []
    responses = [
        AIMessage(content=_make_response("def f(): return 0", "assert f() == 1")),
        AIMessage(content=_make_response("def f(): return 1", "assert f() == 1")),
    ]
    fake_llm = GenericFakeChatModel(messages=iter(responses))
    outcomes = iter(
        [
            ExecutionResult(status="failed", stderr="AssertionError"),
            ExecutionResult(status="passed", stdout="ok"),
        ]
    )

    def spy_factory(model_name: str):
        models_called.append(model_name)
        return fake_llm

    result = run_coding_agent(
        task="Return 1",
        language="Python",
        api_key="dummy",
        llm_factory=spy_factory,
        verifier_fn=lambda _c, _t: next(outcomes),
        enable_routing=True,
    )

    assert result.status == "passed"
    assert models_called == [config.SMALL_MODEL, config.LARGE_MODEL]
    assert result.attempts[0].model_used == config.SMALL_MODEL
    assert result.attempts[1].model_used == config.LARGE_MODEL
