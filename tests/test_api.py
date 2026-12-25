"""Tests for the Vercel FastAPI endpoints with mocked LLM and sandbox."""

from __future__ import annotations

import io
import zipfile

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agent.schemas import ExecutionResult
from api.index import app

client = TestClient(app)


def _reset_overrides():
    app.state.llm_factory = None
    app.state.verifier_fn = None


def test_health_endpoint():
    _reset_overrides()
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["models"]["small"] == "openai/gpt-oss-20b"


def test_generate_endpoint_with_mocked_agent():
    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="### CODE\n```python\ndef add(a, b): return a + b\n```\n"
                    "### TESTS\n```python\nassert add(1, 2) == 3\n```\n"
                    "### EXPLANATION\nAdds\n### ASSUMPTIONS\nNone"
                )
            ]
        )
    )
    app.state.llm_factory = lambda _m: fake_llm
    app.state.verifier_fn = lambda _c, _t: ExecutionResult(status="passed", stdout="ok")
    try:
        res = client.post("/api/generate", json={"task": "Add two ints", "language": "Python"})
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "passed"
        assert len(data["attempts"]) == 1
    finally:
        _reset_overrides()


def test_codebase_chat_endpoint_skips_secrets():
    fake_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content="hello() is defined in app.py.")])
    )
    app.state.llm_factory = lambda _m: fake_llm
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("app.py", "def hello():\n    return 'world'\n")
        zf.writestr(".env", "GROQ_API_KEY=secret")
    buf.seek(0)

    try:
        res = client.post(
            "/api/codebase/chat",
            data={"question": "Where is hello?"},
            files={"file": ("repo.zip", buf.getvalue(), "application/zip")},
        )
        assert res.status_code == 200
        data = res.json()
        assert "hello()" in data["answer"]
        assert ".env" in data["skipped_files"]
        assert data["files_used"][0]["file_path"] == "app.py"
    finally:
        _reset_overrides()


def test_diff_and_evals_endpoints():
    diff_res = client.post(
        "/api/diff",
        json={"old_code": "x = 1\n", "new_code": "x = 2\n", "from_label": "v1", "to_label": "v2"},
    )
    assert diff_res.status_code == 200
    assert "-x = 1" in diff_res.json()["diff"]
    assert "+x = 2" in diff_res.json()["diff"]

    eval_res = client.get("/api/evals")
    assert eval_res.status_code == 200
    assert "available" in eval_res.json()
