"""Streamlit UI for the self-correcting LangGraph AI Code Generator."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

import config
from agent.graph import generate_suggestions, run_coding_agent
from agent.history import (
    CodeVersion,
    compute_unified_diff,
    record_version,
    rollback_to_version,
)
from agent.schemas import AgentResult
from codebase_chat.chunker import ZipLoadResult, load_chunks_from_zip
from codebase_chat.retriever import answer_codebase_question

st.set_page_config(page_title="AI Code Generator", page_icon="💻", layout="wide")
_tracing_enabled = config.configure_langsmith_tracing()
st.title("Groq-Powered Self-Correcting Code Agent")
e2b_api_key = config.get_e2b_api_key()
sandbox_label = (
    "E2B Sandbox: enabled (internet off, no secrets)"
    if e2b_api_key
    else "E2B Sandbox: not configured (Python runs labeled 'not verified')"
)
tracing_label = "LangSmith: enabled" if _tracing_enabled else "LangSmith: off"
st.caption(
    f"Routing: `{config.SMALL_MODEL}` → `{config.LARGE_MODEL}` on retries | "
    f"Max retries: `{config.MAX_RETRIES}` | {sandbox_label} | {tracing_label}"
)

if "run_count" not in st.session_state:
    st.session_state.run_count = 0
if "version_history" not in st.session_state:
    st.session_state.version_history = []


def _can_run() -> bool:
    if st.session_state.run_count >= config.MAX_RUNS_PER_SESSION:
        st.error(
            f"Session run limit reached ({config.MAX_RUNS_PER_SESSION} runs). "
            "Refresh the page to start a new session."
        )
        return False
    return True


def _status_label(status: str) -> str:
    if status == "passed":
        return "PASSED"
    if status == "failed":
        return "FAILED"
    return "not verified"


def _run_and_store(
    task_text: str,
    lang_text: str,
    api_key: str,
    source: str = "agent",
) -> None:
    st.session_state.run_count += 1
    with st.status("Running self-correcting agent...", expanded=True) as status_box:
        def _on_progress(node_name: str, update: dict) -> None:
            if node_name == "generate":
                st.write(
                    f"Generated code & tests using `{update.get('model_used', config.SMALL_MODEL)}` "
                    f"({update.get('latency_ms', 0.0):.0f} ms)"
                )
            elif node_name == "verify":
                st.write(
                    f"Verification result: **{_status_label(update.get('status', 'not_verified'))}**"
                )
            elif node_name == "prepare_repair":
                st.write(
                    f"Scheduling repair retry #{update.get('retry_count', 1)}..."
                )

        result = run_coding_agent(
            task=task_text,
            language=lang_text,
            api_key=api_key,
            max_retries=config.MAX_RETRIES,
            e2b_api_key=config.get_e2b_api_key(),
            on_event=_on_progress,
        )
        final_state = "complete" if result.status != "failed" else "error"
        status_box.update(
            label=f"Agent finished — {_status_label(result.status)} ({len(result.attempts)} attempt(s))",
            state=final_state,
        )

    st.session_state.agent_result = result
    st.session_state.generated_code = result.final_code
    st.session_state.task = task_text
    st.session_state.language = lang_text
    st.session_state.version_history = record_version(
        st.session_state.version_history,
        source=source,
        task=task_text,
        language=lang_text,
        code=result.final_code,
        status=result.status,
    )
    st.session_state.pop("suggestions", None)


def _render_attempts(result: AgentResult) -> None:
    if not result.attempts:
        return
    st.subheader(f"Agent Attempts ({len(result.attempts)})")
    for attempt in result.attempts:
        badge = _status_label(attempt.verification.status)
        title = (
            f"Attempt {attempt.attempt_number} — {badge} "
            f"(model: `{attempt.model_used}`)"
        )
        with st.expander(title, expanded=(attempt.attempt_number == len(result.attempts))):
            lang = result.language.lower()
            st.markdown("**Code**")
            st.code(attempt.code, language=lang)
            if attempt.tests:
                st.markdown("**Generated Tests**")
                st.code(attempt.tests, language=lang)
            if attempt.explanation:
                st.markdown(f"**Explanation:** {attempt.explanation}")
            if attempt.assumptions:
                st.markdown(f"**Assumptions:** {attempt.assumptions}")
            if attempt.verification.stdout:
                st.markdown("**Stdout**")
                st.code(attempt.verification.stdout, language="text")
            if attempt.verification.stderr or attempt.verification.error_summary:
                st.markdown("**Verification Note / Error Feedback**")
                st.warning(
                    attempt.verification.stderr or attempt.verification.error_summary
                )


def _render_eval_dashboard() -> None:
    st.subheader("Evaluation Benchmark Dashboard")
    results_path = Path("evals/results.json")
    if not results_path.exists():
        st.info(
            "No recorded evaluation run found at `evals/results.json`. "
            "Run the CLI runner with `GROQ_API_KEY` and `E2B_API_KEY` set:\n\n"
            "```bash\npython -m evals.runner\n```"
        )
        return

    try:
        report = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.error(f"Could not read `evals/results.json`: {exc}")
        return

    st.caption(f"Generated at (UTC): `{report.get('generated_at_utc', 'unknown')}`")
    summaries = report.get("summaries", [])
    if summaries:
        cols = st.columns(len(summaries))
        for col, summary in zip(cols, summaries):
            with col:
                st.markdown(f"**{summary['model']}**")
                st.metric("First-Try Pass Rate", f"{summary['first_try_pass_rate']:.1%}")
                st.metric("After-Repair Pass Rate", f"{summary['pass_rate_after_repair']:.1%}")
                st.metric("Avg Latency", f"{summary['avg_latency_ms']:.0f} ms")
                st.metric("Total Tokens", f"{summary['total_tokens']:,}")
                st.caption(
                    f"Verified: {summary.get('verified_problems', 0)}/{summary.get('total_problems', 0)} | "
                    f"Not verified: {summary.get('not_verified_problems', 0)} | "
                    f"API errors: {summary.get('api_error_problems', 0)}"
                )

    per_problem = report.get("results", [])
    if per_problem:
        st.subheader("Per-Problem Results")
        st.dataframe(per_problem, use_container_width=True)


with st.sidebar:
    st.subheader("Session Quota")
    st.write(f"Runs used: **{st.session_state.run_count} / {config.MAX_RUNS_PER_SESSION}**")

groq_api_key = config.get_groq_api_key()

def _render_codebase_chat_tab(groq_api_key: str | None) -> None:
    st.subheader("Codebase Chat (Upload Zip)")
    st.caption(
        f"Max zip size: {config.MAX_ZIP_BYTES // (1024 * 1024)} MB | "
        f"Allowed types: {', '.join(config.ALLOWED_CODE_EXTENSIONS)} | "
        "Secret files are automatically skipped."
    )

    uploaded = st.file_uploader("Upload a repository .zip", type=["zip"], key="zip_upload")
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if len(raw_bytes) > config.MAX_ZIP_BYTES:
            st.error(
                f"Uploaded zip exceeds {config.MAX_ZIP_BYTES // (1024 * 1024)} MB limit."
            )
        elif (
            st.session_state.get("codebase_zip_name") != uploaded.name
            or st.session_state.get("codebase_zip_size") != len(raw_bytes)
        ):
            try:
                load_res = load_chunks_from_zip(raw_bytes)
                st.session_state.codebase_index = load_res
                st.session_state.codebase_zip_name = uploaded.name
                st.session_state.codebase_zip_size = len(raw_bytes)
            except Exception as exc:
                st.error(f"Failed to index zip: {exc}")

    index: ZipLoadResult | None = st.session_state.get("codebase_index")
    if index is None:
        st.info("Upload a `.zip` archive of your project to ask questions about it.")
        return

    st.success(
        f"Indexed **{len(index.indexed_files)}** files into **{len(index.chunks)}** chunks "
        f"(skipped {len(index.skipped_files)} secret/unsupported files)."
    )
    with st.expander("Indexed & Skipped Files"):
        st.write("**Indexed:**", index.indexed_files)
        if index.skipped_files:
            st.write("**Skipped:**", index.skipped_files)

    if not groq_api_key:
        st.error("GROQ_API_KEY is required to ask questions.")
        return

    question = st.text_area(
        "Ask a question about this codebase:",
        key="codebase_question_input",
        max_chars=config.MAX_CHAT_QUESTION_CHARS,
    )
    if st.button("Ask Codebase", key="ask_codebase_btn"):
        ok_q, err_q = config.validate_input_length(
            question, config.MAX_CHAT_QUESTION_CHARS, "Question"
        )
        if not ok_q:
            st.warning(err_q)
        elif _can_run():
            with st.spinner("Retrieving relevant chunks and answering..."):
                st.session_state.run_count += 1
                answer, used_chunks = answer_codebase_question(
                    question=question,
                    chunks=index.chunks,
                    api_key=groq_api_key,
                )
                st.session_state.codebase_answer = answer
                st.session_state.codebase_used_chunks = used_chunks

    if "codebase_answer" in st.session_state:
        st.markdown("### Answer")
        st.write(st.session_state.codebase_answer)
        used = st.session_state.get("codebase_used_chunks", [])
        if used:
            st.markdown("### Files & Chunks Used")
            for chunk in used:
                label = (
                    f"`{chunk.file_path}` — `{chunk.symbol_name}` "
                    f"(lines {chunk.start_line}-{chunk.end_line})"
                )
                with st.expander(label):
                    st.code(chunk.content, language="python" if chunk.file_path.endswith(".py") else "text")


def _render_version_history_tab() -> None:
    st.subheader("Session Version History & Diffs")
    versions: list[CodeVersion] = st.session_state.get("version_history", [])
    if not versions:
        st.info("No versions recorded yet. Generate or edit code to create history.")
        return

    labels = {
        v.version_id: f"v{v.version_id} | {v.source} | {v.language} | {_status_label(v.status)} | {v.timestamp_utc}"
        for v in versions
    }
    ids = [v.version_id for v in versions]

    col1, col2 = st.columns(2)
    with col1:
        from_id = st.selectbox(
            "Compare from:",
            options=ids,
            index=max(0, len(ids) - 2),
            format_func=lambda vid: labels[vid],
            key="diff_from_version",
        )
    with col2:
        to_id = st.selectbox(
            "Compare to:",
            options=ids,
            index=len(ids) - 1,
            format_func=lambda vid: labels[vid],
            key="diff_to_version",
        )

    from_ver = next(v for v in versions if v.version_id == from_id)
    to_ver = next(v for v in versions if v.version_id == to_id)

    st.markdown("**Unified Diff**")
    diff_text = compute_unified_diff(
        from_ver.code,
        to_ver.code,
        from_label=f"v{from_ver.version_id}",
        to_label=f"v{to_ver.version_id}",
    )
    st.code(diff_text, language="diff")

    st.markdown("**Rollback**")
    rollback_id = st.selectbox(
        "Select version to restore:",
        options=ids,
        index=len(ids) - 1,
        format_func=lambda vid: labels[vid],
        key="rollback_target_version",
    )
    if st.button("Rollback to Selected Version", key="rollback_btn"):
        restored, updated = rollback_to_version(versions, rollback_id)
        st.session_state.version_history = updated
        st.session_state.generated_code = restored.code
        st.session_state.task = restored.task
        st.session_state.language = restored.language
        st.session_state.pop("suggestions", None)
        st.success(f"Rolled back to v{rollback_id} (recorded as v{restored.version_id}).")
        st.rerun()


tab_agent, tab_chat, tab_history, tab_evals = st.tabs(
    ["Code Agent", "Codebase Chat", "Version History", "Eval Dashboard"]
)

with tab_chat:
    _render_codebase_chat_tab(groq_api_key)

with tab_history:
    _render_version_history_tab()

with tab_evals:
    _render_eval_dashboard()

def _render_code_agent_tab(groq_api_key: str | None) -> None:
    task = st.text_area(
        "Enter your coding task:",
        key="task_input",
        max_chars=config.MAX_TASK_CHARS,
    )
    language = st.text_input(
        "Enter the programming language:",
        key="language_input",
        max_chars=config.MAX_LANGUAGE_CHARS,
    )

    if not groq_api_key:
        st.error(
            "GROQ_API_KEY not found. Set it in `.env`, environment variables, or Streamlit secrets."
        )
        return

    if st.button("Generate Code", key="generate_initial_code_button"):
        ok_task, err_task = config.validate_input_length(
            task, config.MAX_TASK_CHARS, "Task"
        )
        ok_lang, err_lang = config.validate_input_length(
            language, config.MAX_LANGUAGE_CHARS, "Language"
        )
        if not ok_task:
            st.warning(err_task)
        elif not ok_lang:
            st.warning(err_lang)
        elif _can_run():
            _run_and_store(task, language, groq_api_key)

    if "generated_code" in st.session_state:
        result: AgentResult | None = st.session_state.get("agent_result")
        status_text = _status_label(result.status) if result else "not verified"
        st.subheader(f"Current Code ({status_text}):")
        st.code(
            st.session_state.generated_code,
            language=st.session_state.language.lower(),
        )

        if result is not None:
            _render_attempts(result)

        st.subheader("Choose your next action:")
        option = st.radio(
            "Select an option:",
            (
                "Get suggestions",
                "Generate code with suggestions",
                "Edit the code manually",
                "Generate another code",
                "Let the model make a change you define",
                "Exit/Final Code",
            ),
            key="user_option",
        )

        if option == "Get suggestions":
            if "suggestions" not in st.session_state and _can_run():
                with st.spinner("Generating suggestions..."):
                    st.session_state.run_count += 1
                    st.session_state.suggestions = generate_suggestions(
                        task=st.session_state.task,
                        language=st.session_state.language,
                        code=st.session_state.generated_code,
                        api_key=groq_api_key,
                    )
            if "suggestions" in st.session_state:
                st.subheader("Suggested Improvements:")
                st.info(st.session_state.suggestions)

        elif option == "Generate code with suggestions":
            if "suggestions" in st.session_state:
                if _can_run():
                    updated_task = (
                        f"{st.session_state.task}\n\n"
                        f"Incorporate the following suggestions:\n"
                        f"{st.session_state.suggestions}"
                    )
                    with st.spinner("Regenerating code with suggestions..."):
                        _run_and_store(
                            updated_task,
                            st.session_state.language,
                            groq_api_key,
                            source="suggestions",
                        )
                    st.rerun()
            else:
                st.warning(
                    "Please get suggestions first before generating code with suggestions."
                )

        elif option == "Edit the code manually":
            st.subheader("Edit the code below:")
            edited_code = st.text_area(
                "Edit Code",
                value=st.session_state.generated_code,
                height=400,
                key="edited_code_area",
            )
            if st.button("Apply Manual Edits"):
                st.session_state.generated_code = edited_code
                st.session_state.version_history = record_version(
                    st.session_state.version_history,
                    source="manual_edit",
                    task=st.session_state.task,
                    language=st.session_state.language,
                    code=edited_code,
                    status="not_verified",
                )
                st.success("Code updated with your manual changes.")

        elif option == "Generate another code":
            st.subheader("Generate Another Code:")
            new_task = st.text_area(
                "Enter the new coding task:",
                key="another_task_input",
                max_chars=config.MAX_TASK_CHARS,
            )
            new_language = st.text_input(
                "Enter the new programming language:",
                key="another_language_input",
                max_chars=config.MAX_LANGUAGE_CHARS,
            )
            if st.button("Generate New Code"):
                ok_task, err_task = config.validate_input_length(
                    new_task, config.MAX_TASK_CHARS, "Task"
                )
                ok_lang, err_lang = config.validate_input_length(
                    new_language, config.MAX_LANGUAGE_CHARS, "Language"
                )
                if not ok_task:
                    st.warning(err_task)
                elif not ok_lang:
                    st.warning(err_lang)
                elif _can_run():
                    with st.spinner("Generating new code..."):
                        _run_and_store(new_task, new_language, groq_api_key)
                    st.rerun()

        elif option == "Let the model make a change you define":
            st.subheader("Request a Custom Change:")
            custom_change = st.text_area(
                "Describe the change you want the model to make:",
                key="custom_change_input",
                max_chars=config.MAX_CUSTOM_CHANGE_CHARS,
            )
            if st.button("Apply Custom Change"):
                ok_chg, err_chg = config.validate_input_length(
                    custom_change, config.MAX_CUSTOM_CHANGE_CHARS, "Custom change"
                )
                if not ok_chg:
                    st.warning(err_chg)
                elif _can_run():
                    updated_task = (
                        f"{st.session_state.task}\n\nUpdate Request: {custom_change}"
                    )
                    with st.spinner("Applying custom change..."):
                        _run_and_store(
                            updated_task,
                            st.session_state.language,
                            groq_api_key,
                            source="custom_change",
                        )
                    st.rerun()

        elif option == "Exit/Final Code":
            st.subheader("Final Code Output:")
            st.code(
                st.session_state.generated_code,
                language=st.session_state.language.lower(),
            )
            st.write("Exiting... Have a productive coding session!")


with tab_agent:
    _render_code_agent_tab(groq_api_key)
