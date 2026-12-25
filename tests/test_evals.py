"""Tests for the hidden-test evaluation suite and CLI runner."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent.schemas import ExecutionResult
from evals.problems import EVAL_PROBLEMS, EvalProblem
from evals.runner import run_evals


def test_at_least_20_valid_eval_problems():
    assert len(EVAL_PROBLEMS) >= 20
    ids = [p.id for p in EVAL_PROBLEMS]
    assert len(ids) == len(set(ids))
    for prob in EVAL_PROBLEMS:
        assert prob.prompt.strip()
        assert prob.hidden_tests.strip()
        ast.parse(prob.hidden_tests)


def test_eval_runner_never_leaks_hidden_tests_and_computes_metrics(tmp_path: Path):
    problems = [
        EvalProblem(
            id="p1",
            title="P1",
            prompt="Write add(a, b)",
            hidden_tests="assert add(10, 20) == 30",
        ),
        EvalProblem(
            id="p2",
            title="P2",
            prompt="Write mul(a, b)",
            hidden_tests="assert mul(7, 8) == 56",
        ),
    ]

    seen_prompts: list[str] = []

    class _SpyFakeLLM(GenericFakeChatModel):
        def invoke(self, input, config=None, **kwargs):
            seen_prompts.append(str(input))
            return super().invoke(input, config=config, **kwargs)

    messages = [
        # Problem 1: passes on first try
        AIMessage(
            content="### CODE\n```python\ndef add(a, b): return a + b\n```\n### TESTS\n```python\nassert add(1, 1) == 2\n```\n### EXPLANATION\nAdd\n### ASSUMPTIONS\nNone",
            usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        ),
        # Problem 2 attempt 1: fails
        AIMessage(
            content="### CODE\n```python\ndef mul(a, b): return a + b\n```\n### TESTS\n```python\nassert mul(2, 3) == 6\n```\n### EXPLANATION\nBug\n### ASSUMPTIONS\nNone",
            usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        ),
        # Problem 2 attempt 2: repaired and passes
        AIMessage(
            content="### CODE\n```python\ndef mul(a, b): return a * b\n```\n### TESTS\n```python\nassert mul(2, 3) == 6\n```\n### EXPLANATION\nFixed\n### ASSUMPTIONS\nNone",
            usage_metadata={"input_tokens": 120, "output_tokens": 60, "total_tokens": 180},
        ),
    ]
    fake_llm = _SpyFakeLLM(messages=iter(messages))

    def fake_verifier(code: str, tests: str) -> ExecutionResult:
        if "a * b" in code or "a + b" in code and "add" in code:
            return ExecutionResult(status="passed", stdout="ok")
        return ExecutionResult(status="failed", stderr="AssertionError")

    out_file = tmp_path / "results.json"
    report = run_evals(
        models=["openai/gpt-oss-20b"],
        problems=problems,
        api_key="dummy",
        e2b_api_key="dummy",
        llm_factory=lambda _m: fake_llm,
        verifier_fn=fake_verifier,
        output_path=out_file,
    )

    # Hidden tests must never appear in prompts sent to the LLM
    for prompt_text in seen_prompts:
        assert "assert add(10, 20) == 30" not in prompt_text
        assert "assert mul(7, 8) == 56" not in prompt_text

    assert len(report.summaries) == 1
    s = report.summaries[0]
    assert s.total_problems == 2
    assert s.first_try_pass_rate == 0.5
    assert s.pass_rate_after_repair == 1.0
    assert s.total_input_tokens == 320
    assert s.total_output_tokens == 160
    assert s.total_tokens == 480
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["summaries"][0]["model"] == "openai/gpt-oss-20b"


def test_all_eval_problems_have_valid_reference_and_wrong_solutions():
    for prob in EVAL_PROBLEMS:
        assert prob.reference_solution.strip(), f"{prob.id} missing reference_solution"
        assert prob.wrong_solution.strip(), f"{prob.id} missing wrong_solution"
        ast.parse(prob.reference_solution)
        ast.parse(prob.wrong_solution)


def test_eval_excludes_sandbox_and_api_errors_from_pass_rate():
    problems = [
        EvalProblem(id="p1", title="P1", prompt="p1", hidden_tests="assert True"),
        EvalProblem(id="p2", title="P2", prompt="p2", hidden_tests="assert True"),
        EvalProblem(id="p3", title="P3", prompt="p3", hidden_tests="assert True"),
    ]

    call_idx = 0

    def _flaky_factory(_model):
        def _call(_inp):
            nonlocal call_idx
            call_idx += 1
            if call_idx == 2:
                raise RuntimeError("Groq 503")
            return AIMessage(
                content="### CODE\n```python\nx=1\n```\n### TESTS\n```python\nassert True\n```\n### EXPLANATION\nOK\n### ASSUMPTIONS\nNone"
            )

        return RunnableLambda(_call)

    ver_outcomes = iter(
        [
            ExecutionResult(status="passed", stdout="ok"),  # p1 agent
            ExecutionResult(status="passed", stdout="ok"),  # p1 hidden
            ExecutionResult(status="not_verified", error_summary="E2B down"),  # p3 agent
            ExecutionResult(status="not_verified", error_summary="E2B down"),  # p3 hidden
        ]
    )

    report = run_evals(
        models=["routed"],
        problems=problems,
        api_key="dummy",
        e2b_api_key="dummy",
        llm_factory=_flaky_factory,
        verifier_fn=lambda _c, _t: next(ver_outcomes),
    )

    s = report.summaries[0]
    assert s.total_problems == 3
    assert s.verified_problems == 1
    assert s.api_error_problems == 1
    assert s.not_verified_problems == 1
    # Only p1 was verified and passed -> 100% of verified, NOT 33%!
    assert s.first_try_pass_rate == 1.0
    assert s.pass_rate_after_repair == 1.0
