"""Streamlit UI for the Groq-powered AI Code Generator."""

from __future__ import annotations

import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import config

st.set_page_config(page_title="AI Code Generator", page_icon="💻", layout="wide")
st.title("Groq-Powered Code Generator")
st.caption(
    f"Model: `{config.SMALL_MODEL}` | Execution status: **not verified** (sandbox added in Phase 2)"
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


def _build_chains(api_key: str):
    llm = ChatGroq(
        temperature=config.DEFAULT_TEMPERATURE,
        model=config.SMALL_MODEL,
        api_key=api_key,
    )
    parser = StrOutputParser()

    code_prompt = ChatPromptTemplate.from_template(
        """You are an expert programmer AI tasked with generating clean, efficient, and well-commented code in {language}.

**Task:** {task}

**Instructions:**
- Write efficient, readable code with meaningful comments.
- Ensure it can be executed without errors.
- Provide sample output for the code if applicable.
- If assumptions are made, list them as comments.
- End with a short explanation of why {language} is suitable for this task.
- Give 2 points about possible improvements in the program."""
    )

    suggestion_prompt = ChatPromptTemplate.from_template(
        """You are an expert code reviewer AI.

Task: {task}
Language: {language}

Current generated code:
```{language}
{code}
```

Provide concise, actionable improvement suggestions."""
    )

    return code_prompt | llm | parser, suggestion_prompt | llm | parser


with st.sidebar:
    st.subheader("Session Quota")
    st.write(f"Runs used: **{st.session_state.run_count} / {config.MAX_RUNS_PER_SESSION}**")

groq_api_key = config.get_groq_api_key()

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
else:
    code_chain, suggestion_chain = _build_chains(groq_api_key)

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
            with st.spinner("Generating code..."):
                st.session_state.run_count += 1
                generated_code = code_chain.invoke({"task": task, "language": language})
                st.session_state.generated_code = generated_code
                st.session_state.task = task
                st.session_state.language = language
                st.session_state.pop("suggestions", None)

    if "generated_code" in st.session_state:
        st.subheader("Current Code (not verified):")
        st.code(
            st.session_state.generated_code,
            language=st.session_state.language.lower(),
        )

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
                    st.session_state.suggestions = suggestion_chain.invoke(
                        {
                            "code": st.session_state.generated_code,
                            "language": st.session_state.language,
                            "task": st.session_state.task,
                        }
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
                    with st.spinner("Generating updated code..."):
                        st.session_state.run_count += 1
                        st.session_state.generated_code = code_chain.invoke(
                            {"task": updated_task, "language": st.session_state.language}
                        )
                        st.session_state.task = updated_task
                        st.session_state.pop("suggestions", None)
                    st.subheader("Updated Code:")
                    st.code(
                        st.session_state.generated_code,
                        language=st.session_state.language.lower(),
                    )
            else:
                st.warning("Please get suggestions first before generating code with suggestions.")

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
                        st.session_state.run_count += 1
                        st.session_state.generated_code = code_chain.invoke(
                            {"task": new_task, "language": new_language}
                        )
                        st.session_state.task = new_task
                        st.session_state.language = new_language
                        st.session_state.pop("suggestions", None)
                    st.subheader("Newly Generated Code:")
                    st.code(
                        st.session_state.generated_code,
                        language=st.session_state.language.lower(),
                    )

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
                        st.session_state.run_count += 1
                        st.session_state.generated_code = code_chain.invoke(
                            {"task": updated_task, "language": st.session_state.language}
                        )
                        st.session_state.task = updated_task
                        st.session_state.pop("suggestions", None)
                    st.subheader("Code with Custom Change:")
                    st.code(
                        st.session_state.generated_code,
                        language=st.session_state.language.lower(),
                    )

        elif option == "Exit/Final Code":
            st.subheader("Final Code Output:")
            st.code(
                st.session_state.generated_code,
                language=st.session_state.language.lower(),
            )
            st.write("Exiting... Have a productive coding session!")
