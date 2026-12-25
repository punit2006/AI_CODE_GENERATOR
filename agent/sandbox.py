"""Isolated E2B sandbox runner for Python code and tests.

Never executes untrusted model code locally. If E2B is unconfigured or
unavailable, returns status='not_verified'.
"""

from __future__ import annotations

from typing import Any

import config
from agent.schemas import ExecutionResult

_TEST_RUNNER_EPILOGUE = """

if __name__ == "__main__":
    import inspect as _inspect
    import unittest as _unittest

    _test_funcs = [
        _obj
        for _name, _obj in list(globals().items())
        if _name.startswith("test_") and callable(_obj)
    ]
    for _fn in _test_funcs:
        _fn()

    _suite = _unittest.defaultTestLoader.loadTestsFromModule(
        __import__("__main__")
    )
    if _suite.countTestCases() > 0:
        _res = _unittest.TextTestRunner(verbosity=2).run(_suite)
        if not _res.wasSuccessful():
            raise AssertionError(
                f"unittest failed: {len(_res.failures)} failures, {len(_res.errors)} errors"
            )
"""


def build_python_test_script(code: str, tests: str = "") -> str:
    """Combine generated Python code and tests into a self-contained script."""
    parts = [code.strip()]
    if tests and tests.strip():
        parts.append(tests.strip())
        parts.append(_TEST_RUNNER_EPILOGUE.strip())
    return "\n\n".join(p for p in parts if p) + "\n"


def _format_logs(logs: Any) -> tuple[str, str]:
    if logs is None:
        return "", ""
    stdout_list = getattr(logs, "stdout", None) or []
    stderr_list = getattr(logs, "stderr", None) or []
    return "\n".join(str(x) for x in stdout_list).strip(), "\n".join(
        str(x) for x in stderr_list
    ).strip()


def run_in_e2b_sandbox(
    code: str,
    tests: str = "",
    e2b_api_key: str | None = None,
    timeout_seconds: int = config.SANDBOX_TIMEOUT_SECONDS,
    sandbox_cls: Any = None,
) -> ExecutionResult:
    """Execute Python code and tests inside an isolated E2B sandbox.

    - Internet access is disabled (`allow_internet_access=False`).
    - App environment secrets are NOT passed (`envs={}`).
    - Execution is bounded by `timeout_seconds`.
    - Returns `not_verified` if `E2B_API_KEY` is missing or the sandbox fails to start.
    """
    api_key = e2b_api_key if e2b_api_key is not None else config.get_e2b_api_key()
    if not api_key:
        return ExecutionResult(
            status="not_verified",
            error_summary="E2B_API_KEY not configured; code was not executed locally.",
        )

    if sandbox_cls is None:
        try:
            from e2b_code_interpreter import Sandbox as _Sandbox

            sandbox_cls = _Sandbox
        except Exception as exc:
            return ExecutionResult(
                status="not_verified",
                error_summary=f"E2B SDK unavailable: {type(exc).__name__}",
            )

    script = build_python_test_script(code, tests)

    try:
        sandbox_cm = sandbox_cls.create(
            timeout=timeout_seconds,
            envs={},
            allow_internet_access=False,
            api_key=api_key,
        )
    except Exception as exc:
        return ExecutionResult(
            status="not_verified",
            error_summary=f"E2B sandbox unavailable ({type(exc).__name__}).",
        )

    try:
        with sandbox_cm as sandbox:
            execution = sandbox.run_code(
                script,
                language="python",
                envs={},
                timeout=float(timeout_seconds),
                request_timeout=float(timeout_seconds + 5),
            )
    except Exception as exc:
        if "timeout" in type(exc).__name__.lower():
            return ExecutionResult(
                status="failed",
                stderr=f"Execution timed out after {timeout_seconds}s ({type(exc).__name__}).",
                error_summary=f"TimeoutError: exceeded {timeout_seconds}s limit",
            )
        return ExecutionResult(
            status="not_verified",
            error_summary=f"E2B sandbox unavailable ({type(exc).__name__}).",
        )

    stdout, stderr = _format_logs(getattr(execution, "logs", None))
    error = getattr(execution, "error", None)
    if error is not None:
        err_name = getattr(error, "name", "ExecutionError")
        err_val = getattr(error, "value", "")
        err_tb = getattr(error, "traceback", "")
        summary = f"{err_name}: {err_val}".strip(": ")
        full_err = f"{summary}\n{err_tb}".strip() if err_tb else summary
        return ExecutionResult(
            status="failed",
            stdout=stdout,
            stderr=stderr or full_err,
            error_summary=summary,
        )

    return ExecutionResult(
        status="passed",
        stdout=stdout,
        stderr=stderr,
    )
