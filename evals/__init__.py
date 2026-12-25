"""Evaluation suite and CLI runner for the coding agent."""

from evals.problems import EVAL_PROBLEMS, EvalProblem
from evals.runner import ModelEvalSummary, ProblemEvalResult, run_evals

__all__ = [
    "EVAL_PROBLEMS",
    "EvalProblem",
    "ModelEvalSummary",
    "ProblemEvalResult",
    "run_evals",
]
