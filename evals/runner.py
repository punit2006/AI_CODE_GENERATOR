"""CLI benchmark runner over hidden Python evaluation problems."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

import config
from agent.graph import LLMFactory, VerifierFn, run_coding_agent
from agent.sandbox import run_in_e2b_sandbox
from evals.problems import EVAL_PROBLEMS, EvalProblem


class ProblemEvalResult(BaseModel):
    """Per-problem evaluation outcome against hidden tests."""

    problem_id: str
    title: str
    model: str
    first_try_passed: bool
    after_repair_passed: bool
    verified: bool
    api_error: bool = False
    attempts_used: int
    total_latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    error_summary: str = ""


class ModelEvalSummary(BaseModel):
    """Aggregated evaluation metrics for a single model or routed mode."""

    model: str
    total_problems: int
    verified_problems: int
    not_verified_problems: int
    api_error_problems: int = 0
    first_try_pass_rate: float
    pass_rate_after_repair: float
    avg_latency_ms: float
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int


class EvalReport(BaseModel):
    """Full evaluation report saved to JSON and rendered in the dashboard."""

    generated_at_utc: str
    summaries: list[ModelEvalSummary] = Field(default_factory=list)
    results: list[ProblemEvalResult] = Field(default_factory=list)


def run_evals(
    models: list[str],
    problems: list[EvalProblem] | None = None,
    api_key: str | None = None,
    e2b_api_key: str | None = None,
    max_retries: int = config.MAX_RETRIES,
    llm_factory: LLMFactory | None = None,
    verifier_fn: VerifierFn | None = None,
    output_path: Path | None = None,
) -> EvalReport:
    """Run the coding agent over benchmark problems and score against hidden tests.

    - Supports `"routed"` (`SMALL_MODEL` first, `LARGE_MODEL` on retries) as well as single model IDs.
    - Sandbox (`not_verified`) and API errors are excluded from pass-rate denominators and reported separately.
    - The model never sees `problem.hidden_tests`.
    """
    selected_problems = problems if problems is not None else EVAL_PROBLEMS
    resolved_groq = api_key if api_key is not None else (config.get_groq_api_key() or "")
    resolved_e2b = e2b_api_key if e2b_api_key is not None else config.get_e2b_api_key()
    hidden_verifier = verifier_fn or (
        lambda code, tests: run_in_e2b_sandbox(code, tests, e2b_api_key=resolved_e2b)
    )

    all_results: list[ProblemEvalResult] = []
    summaries: list[ModelEvalSummary] = []

    for model_spec in models:
        is_routed = model_spec.strip().lower() == "routed"
        initial_model = config.SMALL_MODEL if is_routed else model_spec
        enable_routing = is_routed

        model_results: list[ProblemEvalResult] = []
        for problem in selected_problems:
            try:
                agent_res = run_coding_agent(
                    task=problem.prompt,
                    language="Python",
                    api_key=resolved_groq,
                    max_retries=max_retries,
                    llm_factory=llm_factory,
                    verifier_fn=hidden_verifier,
                    e2b_api_key=resolved_e2b,
                    model_name=initial_model,
                    escalation_model=config.LARGE_MODEL,
                    enable_routing=enable_routing,
                )
            except Exception as exc:
                rec = ProblemEvalResult(
                    problem_id=problem.id,
                    title=problem.title,
                    model=model_spec,
                    first_try_passed=False,
                    after_repair_passed=False,
                    verified=False,
                    api_error=True,
                    attempts_used=0,
                    total_latency_ms=0.0,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    error_summary=f"API error ({type(exc).__name__}): {exc}",
                )
                model_results.append(rec)
                all_results.append(rec)
                continue

            first_code = (
                agent_res.attempts[0].code if agent_res.attempts else agent_res.final_code
            )
            first_hidden = hidden_verifier(first_code, problem.hidden_tests)
            first_passed = first_hidden.status == "passed"

            if first_passed:
                final_hidden = first_hidden
            elif len(agent_res.attempts) > 1:
                final_hidden = hidden_verifier(
                    agent_res.final_code, problem.hidden_tests
                )
            else:
                final_hidden = first_hidden

            after_repair_passed = final_hidden.status == "passed"
            verified = final_hidden.status != "not_verified"

            total_latency = sum(a.latency_ms for a in agent_res.attempts)
            inp_tok = sum(a.input_tokens for a in agent_res.attempts)
            out_tok = sum(a.output_tokens for a in agent_res.attempts)
            tot_tok = sum(a.total_tokens for a in agent_res.attempts)

            rec = ProblemEvalResult(
                problem_id=problem.id,
                title=problem.title,
                model=model_spec,
                first_try_passed=first_passed,
                after_repair_passed=after_repair_passed,
                verified=verified,
                api_error=False,
                attempts_used=len(agent_res.attempts),
                total_latency_ms=round(total_latency, 2),
                input_tokens=inp_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                error_summary=final_hidden.error_summary,
            )
            model_results.append(rec)
            all_results.append(rec)

        total = len(model_results)
        verified_results = [r for r in model_results if r.verified and not r.api_error]
        verified_count = len(verified_results)
        api_error_count = sum(1 for r in model_results if r.api_error)
        not_verified_count = sum(
            1 for r in model_results if not r.verified and not r.api_error
        )

        # Exclude sandbox/API errors from pass-rate denominators
        first_rate = (
            sum(1 for r in verified_results if r.first_try_passed) / verified_count
            if verified_count
            else 0.0
        )
        repair_rate = (
            sum(1 for r in verified_results if r.after_repair_passed) / verified_count
            if verified_count
            else 0.0
        )

        non_error = [r for r in model_results if not r.api_error]
        tot_lat = sum(r.total_latency_ms for r in non_error)
        avg_lat = tot_lat / len(non_error) if non_error else 0.0

        summaries.append(
            ModelEvalSummary(
                model=model_spec,
                total_problems=total,
                verified_problems=verified_count,
                not_verified_problems=not_verified_count,
                api_error_problems=api_error_count,
                first_try_pass_rate=round(first_rate, 4),
                pass_rate_after_repair=round(repair_rate, 4),
                avg_latency_ms=round(avg_lat, 2),
                total_latency_ms=round(tot_lat, 2),
                total_input_tokens=sum(r.input_tokens for r in non_error),
                total_output_tokens=sum(r.output_tokens for r in non_error),
                total_tokens=sum(r.total_tokens for r in non_error),
            )
        )

    report = EvalReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        summaries=summaries,
        results=all_results,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.model_dump(), indent=2),
            encoding="utf-8",
        )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run coding agent evals over hidden Python test suites."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[config.SMALL_MODEL, config.LARGE_MODEL, "routed"],
        help="Model IDs or 'routed' to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=len(EVAL_PROBLEMS),
        help="Maximum number of problems to run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/results.json"),
        help="Path to write JSON eval report.",
    )
    args = parser.parse_args(argv)

    groq_key = config.get_groq_api_key()
    e2b_key = config.get_e2b_api_key()
    if not groq_key:
        print("Error: GROQ_API_KEY is required to run live evals.", file=sys.stderr)
        return 1
    if not e2b_key:
        print(
            "Error: E2B_API_KEY is required to verify hidden tests in sandbox.",
            file=sys.stderr,
        )
        return 1

    problems = EVAL_PROBLEMS[: max(1, args.limit)]
    report = run_evals(
        models=args.models,
        problems=problems,
        api_key=groq_key,
        e2b_api_key=e2b_key,
        output_path=args.output,
    )
    for s in report.summaries:
        print(
            f"[{s.model}] total={s.total_problems} verified={s.verified_problems} "
            f"not_verified={s.not_verified_problems} api_errors={s.api_error_problems} "
            f"first_try={s.first_try_pass_rate:.1%} "
            f"after_repair={s.pass_rate_after_repair:.1%} "
            f"avg_latency_ms={s.avg_latency_ms:.1f} "
            f"total_tokens={s.total_tokens}"
        )
    print(f"Saved report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
