"""Unit tests for the isolated E2B sandbox runner."""

from __future__ import annotations

from types import SimpleNamespace

import config
from agent.sandbox import build_python_test_script, run_in_e2b_sandbox


class _FakeSandboxInstance:
    def __init__(self, execution_result):
        self._execution_result = execution_result
        self.run_calls = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run_code(self, code, **kwargs):
        self.run_calls.append((code, kwargs))
        return self._execution_result


class _FakeSandboxCls:
    def __init__(self, execution_result=None, raise_on_create: Exception | None = None):
        self.execution_result = execution_result
        self.raise_on_create = raise_on_create
        self.create_kwargs = None
        self.instance = None

    def create(self, **kwargs):
        self.create_kwargs = kwargs
        if self.raise_on_create is not None:
            raise self.raise_on_create
        self.instance = _FakeSandboxInstance(self.execution_result)
        return self.instance


def test_missing_e2b_key_returns_not_verified(monkeypatch):
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    fake_cls = _FakeSandboxCls()
    res = run_in_e2b_sandbox("print(1)", "assert True", e2b_api_key="", sandbox_cls=fake_cls)
    assert res.status == "not_verified"
    assert fake_cls.create_kwargs is None


def test_sandbox_enforces_no_internet_no_secrets_and_timeout():
    exec_ok = SimpleNamespace(
        logs=SimpleNamespace(stdout=["all tests ok"], stderr=[]),
        error=None,
    )
    fake_cls = _FakeSandboxCls(execution_result=exec_ok)

    res = run_in_e2b_sandbox(
        "def add(a, b): return a + b",
        "def test_add():\n    assert add(1, 2) == 3",
        e2b_api_key="e2b_dummy",
        timeout_seconds=12,
        sandbox_cls=fake_cls,
    )

    assert res.status == "passed"
    assert res.stdout == "all tests ok"
    assert fake_cls.create_kwargs["allow_internet_access"] is False
    assert fake_cls.create_kwargs["envs"] == {}
    assert fake_cls.create_kwargs["timeout"] == 12
    _, run_kwargs = fake_cls.instance.run_calls[0]
    assert run_kwargs["envs"] == {}
    assert run_kwargs["timeout"] == 12.0


def test_sandbox_failure_returns_failed_with_error():
    exec_err = SimpleNamespace(
        logs=SimpleNamespace(stdout=[], stderr=[]),
        error=SimpleNamespace(
            name="AssertionError",
            value="2 != 3",
            traceback="Traceback...",
        ),
    )
    fake_cls = _FakeSandboxCls(execution_result=exec_err)

    res = run_in_e2b_sandbox(
        "def add(a, b): return a",
        "assert add(1, 2) == 3",
        e2b_api_key="e2b_dummy",
        sandbox_cls=fake_cls,
    )

    assert res.status == "failed"
    assert "AssertionError" in res.error_summary
    assert "Traceback" in res.stderr


def test_sandbox_unavailable_returns_not_verified():
    fake_cls = _FakeSandboxCls(raise_on_create=RuntimeError("service down"))
    res = run_in_e2b_sandbox(
        "print(1)",
        "",
        e2b_api_key="e2b_dummy",
        sandbox_cls=fake_cls,
    )
    assert res.status == "not_verified"
    assert "RuntimeError" in res.error_summary


def test_build_python_test_script_includes_test_runner():
    script = build_python_test_script("x = 1", "def test_x():\n    assert x == 1")
    assert "x = 1" in script
    assert "def test_x():" in script
    assert "test_" in script


def test_build_python_test_script_unittest_raises_assertion_error():
    script = build_python_test_script(
        "import unittest\ndef add(a, b): return a - b",
        "class T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(1, 2), 3)",
    )
    assert "AssertionError" in script
    assert "SystemExit" not in script


def test_sandbox_execution_timeout_returns_failed():
    class _TimeoutSandboxInstance:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def run_code(self, code, **kwargs):
            class TimeoutException(Exception):
                pass

            raise TimeoutException("timed out")

    class _TimeoutSandboxCls:
        def create(self, **kwargs):
            return _TimeoutSandboxInstance()

    res = run_in_e2b_sandbox(
        "while True: pass",
        "",
        e2b_api_key="e2b_dummy",
        timeout_seconds=5,
        sandbox_cls=_TimeoutSandboxCls(),
    )
    assert res.status == "failed"
    assert "TimeoutError" in res.error_summary
