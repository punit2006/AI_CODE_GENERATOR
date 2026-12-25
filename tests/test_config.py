"""Tests for configuration, secret resolution, and input validation."""

from pathlib import Path

import config


ROOT = Path(__file__).resolve().parent.parent


def test_model_names_configured():
    assert config.SMALL_MODEL == "openai/gpt-oss-20b"
    assert config.LARGE_MODEL == "openai/gpt-oss-120b"
    assert config.MAX_RETRIES == 3
    assert config.MAX_RUNS_PER_SESSION > 0


def test_get_groq_api_key_from_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_key")
    assert config.get_groq_api_key() == "gsk_test_dummy_key"


def test_get_groq_api_key_missing(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert config.get_groq_api_key() is None


def test_validate_input_length():
    ok, err = config.validate_input_length("", 100, "Task")
    assert not ok
    assert "empty" in err.lower()

    ok, err = config.validate_input_length("x" * 101, 100, "Task")
    assert not ok
    assert "100" in err

    ok, err = config.validate_input_length("Write quicksort", 100, "Task")
    assert ok
    assert err is None


def test_no_legacy_secret_file_or_myname_reference():
    assert not (ROOT / "Secrets.toml").exists()
    assert not (ROOT / "secrets.toml").exists()
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    cfg_src = (ROOT / "config.py").read_text(encoding="utf-8")
    assert "MYNAME" not in app_src
    assert "MYNAME" not in cfg_src
    assert "llama3-8b-8192" not in app_src


def test_langsmith_tracing_off_by_default(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert config.configure_langsmith_tracing() is False


def test_langsmith_tracing_enabled_when_configured(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls_dummy_key")
    assert config.configure_langsmith_tracing() is True
    # Reset after test
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    config.configure_langsmith_tracing()
