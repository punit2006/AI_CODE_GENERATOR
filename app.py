"""Streamlit UI for the self-correcting LangGraph AI Code Generator."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

import config
from agent.graph import generate_suggestions, run_coding_agent
from agent.schemas import AgentResult

st.set_page_config(page_title="AI Code Generator", page_icon="💻", layout="wide")
st.title("Groq-Powered Self-Correcting Code Agent")
e2b_api_key = config.get_e2b_api_key()
sandbox_label = (
    "E2B Sandbox: enabled (internet off, no secrets)"
    if e2b_api_key
    else "E2B Sandbox: not configured (Python runs labeled 'not verified')"
)
st.caption(
    f"Model: `{config.SMALL_MODEL}` | Max retries: `{config.MAX_RETRIES}` | {sandbox_label}"
)

if "run_count" not in st.session_state:
    st.session_state.run_count = 0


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


def _run_and_store(task_text: str, lang_text: str, api_key: str) -> None:
    st.session_state.run_count += 1
    result = run_coding_agent(
        task=task_text,
        language=lang_text,
        api_key=api_key,
        max_retries=config.MAX_RETRIES,
        e2b_api_key=config.get_e2b_api_key(),
    )
    st.session_state.agent_result = result
    st.session_state.generated_code = result.final_code
    st.session_state.task = task_text
    st.session_state.language = lang_text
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
                if summary.get("not_verified_problems", 0) > 0:
                    st.warning(f"Not verified: {summary['not_verified_problems']}")

    per_problem = report.get("results", [])
    if per_problem:
        st.subheader("Per-Problem Results")
        st.dataframe(per_problem, use_container_width=True)


with st.sidebar:
    st.subheader("Session Quota")
    st.write(f"Runs used: **{st.session_state.run_count} / {config.MAX_RUNS_PER_SESSION}**")

groq_api_key = config.get_groq_api_key()

tab_agent, tab_evals = st.tabs(["Code Agent", "Eval Dashboard"])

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
            with st.spinner("Running self-correcting agent..."):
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
                            updated_task, st.session_state.language, groq_api_key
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
                            updated_task, st.session_state.language, groq_api_key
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
