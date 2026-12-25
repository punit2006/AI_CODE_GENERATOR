"""FastAPI serverless entrypoint for Vercel deployment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

import config
from agent.graph import LLMFactory, VerifierFn, generate_suggestions, run_coding_agent
from agent.history import compute_unified_diff
from codebase_chat.chunker import load_chunks_from_zip
from codebase_chat.retriever import answer_codebase_question

app = FastAPI(title="AI Code Generator API", version="1.0.0")


class GenerateRequest(BaseModel):
    task: str = Field(min_length=1)
    language: str = Field(min_length=1)


class SuggestionsRequest(BaseModel):
    task: str = Field(min_length=1)
    language: str = Field(min_length=1)
    code: str = Field(min_length=1)


class DiffRequest(BaseModel):
    old_code: str
    new_code: str
    from_label: str = "previous"
    to_label: str = "current"


def _get_overrides() -> tuple[LLMFactory | None, VerifierFn | None]:
    llm_factory = getattr(app.state, "llm_factory", None)
    verifier_fn = getattr(app.state, "verifier_fn", None)
    return llm_factory, verifier_fn


@app.get("/api/health")
def health() -> dict[str, Any]:
    tracing_enabled = config.configure_langsmith_tracing()
    return {
        "status": "ok",
        "models": {"small": config.SMALL_MODEL, "large": config.LARGE_MODEL},
        "groq_configured": bool(config.get_groq_api_key()),
        "e2b_configured": bool(config.get_e2b_api_key()),
        "langsmith_enabled": tracing_enabled,
    }


@app.post("/api/generate")
def generate_code(req: GenerateRequest) -> dict[str, Any]:
    ok_t, err_t = config.validate_input_length(req.task, config.MAX_TASK_CHARS, "Task")
    if not ok_t:
        raise HTTPException(status_code=400, detail=err_t)
    ok_l, err_l = config.validate_input_length(
        req.language, config.MAX_LANGUAGE_CHARS, "Language"
    )
    if not ok_l:
        raise HTTPException(status_code=400, detail=err_l)

    llm_factory, verifier_fn = _get_overrides()
    api_key = config.get_groq_api_key() or ""
    if not api_key and llm_factory is None:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured.")

    config.configure_langsmith_tracing()
    result = run_coding_agent(
        task=req.task,
        language=req.language,
        api_key=api_key,
        max_retries=config.MAX_RETRIES,
        llm_factory=llm_factory,
        verifier_fn=verifier_fn,
        e2b_api_key=config.get_e2b_api_key(),
    )
    return result.model_dump()


@app.post("/api/suggestions")
def get_suggestions(req: SuggestionsRequest) -> dict[str, str]:
    ok_t, err_t = config.validate_input_length(req.task, config.MAX_TASK_CHARS, "Task")
    if not ok_t:
        raise HTTPException(status_code=400, detail=err_t)

    llm_factory, _ = _get_overrides()
    api_key = config.get_groq_api_key() or ""
    if not api_key and llm_factory is None:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured.")

    suggestions = generate_suggestions(
        task=req.task,
        language=req.language,
        code=req.code,
        api_key=api_key,
        llm_factory=llm_factory,
    )
    return {"suggestions": suggestions}


@app.post("/api/codebase/chat")
async def codebase_chat(
    question: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    ok_q, err_q = config.validate_input_length(
        question, config.MAX_CHAT_QUESTION_CHARS, "Question"
    )
    if not ok_q:
        raise HTTPException(status_code=400, detail=err_q)

    raw_bytes = await file.read()
    try:
        load_res = load_chunks_from_zip(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid zip file: {exc}") from exc

    llm_factory, _ = _get_overrides()
    api_key = config.get_groq_api_key() or ""
    if not api_key and llm_factory is None:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured.")

    answer, used = answer_codebase_question(
        question=question,
        chunks=load_res.chunks,
        api_key=api_key,
        llm_factory=llm_factory,
    )
    return {
        "answer": answer,
        "indexed_files": load_res.indexed_files,
        "skipped_files": load_res.skipped_files,
        "files_used": [c.model_dump() for c in used],
    }


@app.get("/api/evals")
def get_evals() -> dict[str, Any]:
    results_path = Path("evals/results.json")
    if not results_path.exists():
        return {
            "available": False,
            "message": "No recorded eval run found. Run `python -m evals.runner` with GROQ_API_KEY and E2B_API_KEY.",
        }
    data = json.loads(results_path.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.post("/api/diff")
def diff_code(req: DiffRequest) -> dict[str, str]:
    return {
        "diff": compute_unified_diff(
            req.old_code,
            req.new_code,
            from_label=req.from_label,
            to_label=req.to_label,
        )
    }
