# Self-Correcting AI Coding Agent (Streamlit + LangGraph + Groq + E2B)

A portfolio-grade coding agent that generates code and unit tests with **Groq**, verifies Python execution inside an isolated **E2B sandbox**, self-corrects failures up to 3 retries via **LangGraph**, supports **Codebase Chat** over uploaded `.zip` repositories, tracks **version history with diffs & rollback**, and includes a **22-problem hidden-test eval runner**.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (app.py)<br/>Code Agent | Codebase Chat | Version History | Eval Dashboard"]
    UI -->|"Task + Language"| Graph["LangGraph Agent (agent/graph.py)"]
    Graph -->|"Attempt 0: openai/gpt-oss-20b<br/>Retries 1..3: openai/gpt-oss-120b"| LLM["Groq ChatGroq<br/>Pydantic StructuredCodeOutput"]
    LLM -->|"code, tests, explanation, assumptions"| Verify{"Language == Python?"}
    Verify -->|"No"| NV["Status: not verified"]
    Verify -->|"Yes"| E2B["E2B Sandbox (agent/sandbox.py)<br/>internet=off, envs={}, timeout=15s"]
    E2B -->|"passed / not_verified"| Out["Return AgentResult + Stream UI"]
    E2B -->|"failed (stderr/traceback) & retries < 3"| Graph
    UI -->|"Upload .zip"| Chat["Codebase Chat (codebase_chat/)<br/>AST chunker + IDF retriever + data-only framing"]
    UI -->|"Record revisions"| Hist["Version History (agent/history.py)<br/>Unified diffs + rollback"]
```

---

## Features

- **Self-Correcting LangGraph Loop**: Generates implementation + unit tests, executes Python in an isolated sandbox, feeds stderr/tracebacks back into repair prompts (up to `MAX_RETRIES = 3`), and streams node progress & every attempt to the UI.
- **Model Routing**: Starts with `openai/gpt-oss-20b` for fast, low-cost first-try generation and escalates to `openai/gpt-oss-120b` on repair retries.
- **Zero-Trust E2B Sandbox**: Disables internet (`allow_internet_access=False`), passes an empty environment (`envs={}` — no app secrets), and enforces `SANDBOX_TIMEOUT_SECONDS = 15`. Never runs `exec()`/`eval()` locally; if E2B is unavailable or the language is non-Python, output is labeled **`not verified`**.
- **Pydantic Structured Output**: Enforces `StructuredCodeOutput` (`code`, `tests`, `explanation`, `assumptions`) via `with_structured_output(..., include_raw=True)` with fallback parsing.
- **Codebase Chat**: Upload a `.zip` (≤5 MB, ≤200 files), skip secret files (`.env`, `*.pem`, `Secrets.toml`, `.git/`), chunk Python by AST function/class, retrieve top chunks, cite exact files/lines, and isolate file contents inside `<file_data>` tags as untrusted data.
- **Version History**: Append-only session snapshots with `difflib` unified diffs and non-destructive rollback.
- **Optional LangSmith Tracing**: Enabled only when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set; works cleanly with tracing off.
- **Quota & Input Protections**: Caps task length (`4000` chars), custom change length (`2000` chars), retries (`3`), and runs per session (`20`).

---

## Local Setup

### 1. Clone & Create Virtual Environment

```bash
git clone https://github.com/punit2006/AI_CODE_GENERATOR.git
cd AI_CODE_GENERATOR
python -m venv .venv
```

Activate it:
- **Windows (PowerShell)**: `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux**: `source .venv/bin/activate`

### 2. Install Pinned Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

Required / optional keys:
- `GROQ_API_KEY` *(required)*: Groq API key from [console.groq.com](https://console.groq.com/keys).
- `E2B_API_KEY` *(recommended)*: E2B key from [e2b.dev](https://e2b.dev) for sandboxed Python verification. Without it, Python runs are labeled `not verified`.
- `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` *(optional)*: Set `LANGSMITH_TRACING=true` to trace LangGraph runs in LangSmith.

### 4. Run the App

```bash
streamlit run app.py
```

---

## Tests & CI

Run the full unit test suite (uses mocked LLMs and mocked E2B sandboxes — no real API keys needed):

```bash
pytest -v
```

Latest verified local test run: **32 passed** (`tests/test_agent.py`, `tests/test_chunker.py`, `tests/test_config.py`, `tests/test_evals.py`, `tests/test_history.py`, `tests/test_sandbox.py`). GitHub Actions CI runs `pytest -v` automatically via `.github/workflows/ci.yml`.

---

## Evaluation Runner & Results

The benchmark suite in `evals/problems.py` contains **22 Python problems** with held-out `hidden_tests` that are never shown to the model.

Run the CLI benchmark (requires `GROQ_API_KEY` and `E2B_API_KEY`):

```bash
python -m evals.runner --models openai/gpt-oss-20b openai/gpt-oss-120b --output evals/results.json
```

Once generated, `evals/results.json` is automatically visualized in the **Eval Dashboard** tab (first-try pass rate, post-repair pass rate, average latency, and token usage per model).

> **Note:** No live benchmark run is checked into `evals/results.json` yet because live `GROQ_API_KEY` and `E2B_API_KEY` credentials were not configured during offline development. Run the command above with your keys to record real numbers.

---

## Limitations

- **Python-only verification**: Non-Python languages are generated and reviewed, but never executed and always labeled `not verified`.
- **Stateless session storage**: Version history and indexed codebase chunks live in `st.session_state` and reset on browser refresh (no external database).
- **Lightweight lexical retrieval**: Codebase Chat uses IDF-weighted + identifier-split matching rather than dense embeddings to keep Streamlit Community Cloud deployments fast and lightweight.
- **Per-session quota caps**: `MAX_RUNS_PER_SESSION = 20` and input character limits protect API quota.

---

## Deploying to Vercel

This repository includes a Vercel-ready **FastAPI serverless backend** ([api/index.py](api/index.py)), a **static web UI** ([public/index.html](public/index.html)), and [vercel.json](vercel.json).

1. Push this repository to GitHub (make sure you have cleaned git history of any old committed secrets first).
2. Import the repository in [vercel.com/new](https://vercel.com/new).
3. Under **Environment Variables**, add:
   - `GROQ_API_KEY` *(required)*
   - `E2B_API_KEY` *(recommended for Python sandbox verification)*
   - `LANGSMITH_TRACING` = `false` *(or `true` with `LANGSMITH_API_KEY`)*
4. Click **Deploy**.

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (make sure you have cleaned git history of any old committed secrets first).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch `main`, and set **Main file path** to `app.py`.
4. Under **Advanced settings -> Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   E2B_API_KEY = "your_e2b_api_key"
   LANGSMITH_TRACING = "false"
   ```
5. Click **Deploy**.
