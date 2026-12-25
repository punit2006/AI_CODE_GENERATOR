"""Application configuration, model constants, and secret resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Groq production models (llama3-8b-8192 is decommissioned)
SMALL_MODEL: str = "openai/gpt-oss-20b"
LARGE_MODEL: str = "openai/gpt-oss-120b"
DEFAULT_TEMPERATURE: float = 0.0

# Quota, input, and execution limits
MAX_TASK_CHARS: int = 4000
MAX_CUSTOM_CHANGE_CHARS: int = 2000
MAX_LANGUAGE_CHARS: int = 40
MAX_RETRIES: int = 3
MAX_RUNS_PER_SESSION: int = 20
SANDBOX_TIMEOUT_SECONDS: int = 15

# Codebase chat limits
MAX_ZIP_BYTES: int = 5 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES: int = 10 * 1024 * 1024
MAX_ZIP_FILES: int = 200
MAX_CHAT_QUESTION_CHARS: int = 1500
ALLOWED_CODE_EXTENSIONS: tuple[str, ...] = (
    ".py",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for model selection and inference parameters."""

    small_model: str = SMALL_MODEL
    large_model: str = LARGE_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    max_retries: int = MAX_RETRIES


def get_secret(name: str, default: str | None = None) -> str | None:
    """Resolve a secret from environment variables or Streamlit secrets."""
    env_val = os.getenv(name)
    if env_val:
        return env_val

    try:
        import streamlit as st

        if name in st.secrets:
            val = st.secrets[name]
            return str(val) if val else default
    except Exception:
        # Streamlit secrets file may not exist in CLI, CI, or test runs
        pass

    return default


def get_groq_api_key() -> str | None:
    """Return the configured GROQ_API_KEY, or None if unset."""
    return get_secret("GROQ_API_KEY")


def get_e2b_api_key() -> str | None:
    """Return the configured E2B_API_KEY, or None if unset."""
    return get_secret("E2B_API_KEY")


def configure_langsmith_tracing() -> bool:
    """Enable LangSmith tracing only if explicitly requested and API key is set.

    Returns True if tracing is active, False otherwise. Never raises if unset.
    """
    flag = (get_secret("LANGSMITH_TRACING", "false") or "false").strip().lower()
    api_key = get_secret("LANGSMITH_API_KEY")
    if flag in ("true", "1", "yes") and api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        project = get_secret("LANGSMITH_PROJECT", "ai-code-generator") or "ai-code-generator"
        os.environ["LANGSMITH_PROJECT"] = project
        return True

    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return False


def validate_input_length(
    text: str,
    max_chars: int,
    label: str,
) -> tuple[bool, str | None]:
    """Validate that a user text input is non-empty and within character limits."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False, f"{label} cannot be empty."
    if len(cleaned) > max_chars:
        return (
            False,
            f"{label} exceeds the {max_chars}-character limit ({len(cleaned)} chars).",
        )
    return True, None
