"""Tests for zip validation, secret filtering, AST chunking, and retrieval."""

from __future__ import annotations

import io
import zipfile

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from codebase_chat.chunker import (
    chunk_python_source,
    is_secret_or_ignored_path,
    load_chunks_from_zip,
)
from codebase_chat.retriever import answer_codebase_question, retrieve_chunks


def _make_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_secret_and_unsafe_paths_filtered():
    assert is_secret_or_ignored_path(".env")
    assert is_secret_or_ignored_path("proj/.env.production")
    assert not is_secret_or_ignored_path(".env.example")
    assert is_secret_or_ignored_path("Secrets.toml")
    assert is_secret_or_ignored_path("keys/private.pem")
    assert is_secret_or_ignored_path("../escape.py")
    assert is_secret_or_ignored_path(".git/config")
    assert not is_secret_or_ignored_path("src/app.py")


def test_chunk_python_source_splits_by_function_and_class():
    src = (
        "import os\n\n"
        "def helper(x):\n"
        "    return x + 1\n\n"
        "class Calculator:\n"
        "    def mul(self, a, b):\n"
        "        return a * b\n"
    )
    chunks = chunk_python_source("calc.py", src)
    names = {c.symbol_name: c.chunk_type for c in chunks}
    assert names["helper"] == "function"
    assert names["Calculator"] == "class"
    assert names["<module>"] == "module"


def test_load_chunks_from_zip_skips_secrets_and_binary_files():
    zbytes = _make_zip(
        {
            "app/main.py": b"def greet():\n    return 'hi'\n",
            ".env": b"GROQ_API_KEY=secret",
            "Secrets.toml": b"MYNAME='secret'",
            "bin/tool.exe": b"\x00\x01\x02",
            "README.md": b"# Demo",
        }
    )
    res = load_chunks_from_zip(zbytes)
    assert "app/main.py" in res.indexed_files
    assert "README.md" in res.indexed_files
    assert ".env" in res.skipped_files
    assert "Secrets.toml" in res.skipped_files
    assert "bin/tool.exe" in res.skipped_files
    for chunk in res.chunks:
        assert "GROQ_API_KEY=secret" not in chunk.content


def test_load_chunks_enforces_size_limit():
    zbytes = _make_zip({"a.py": b"x = 1\n"})
    with pytest.raises(ValueError, match="exceeds"):
        load_chunks_from_zip(zbytes, max_zip_bytes=5)


def test_retrieve_and_answer_treats_files_as_data():
    zbytes = _make_zip(
        {
            "auth/login.py": b"def verify_token(token):\n    return token == 'ok'\n",
            "math_utils.py": b"def add_numbers(a, b):\n    return a + b\n",
        }
    )
    res = load_chunks_from_zip(zbytes)
    top = retrieve_chunks("How does verify_token work?", res.chunks, top_k=1)
    assert len(top) == 1
    assert top[0].file_path == "auth/login.py"

    seen_prompts: list[str] = []

    class _SpyLLM(GenericFakeChatModel):
        def invoke(self, input, config=None, **kwargs):
            seen_prompts.append(str(input))
            return super().invoke(input, config=config, **kwargs)

    fake_llm = _SpyLLM(
        messages=iter([AIMessage(content="verify_token checks token == 'ok' in auth/login.py.")])
    )
    answer, used = answer_codebase_question(
        question="How does verify_token work?",
        chunks=res.chunks,
        api_key="dummy",
        llm_factory=lambda _m: fake_llm,
        top_k=1,
    )
    assert "verify_token" in answer
    assert used[0].file_path == "auth/login.py"
    assert "UNTRUSTED DATA ONLY" in seen_prompts[0]
    assert "<file_data" in seen_prompts[0]
