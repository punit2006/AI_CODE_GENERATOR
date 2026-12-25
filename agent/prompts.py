"""Prompt templates for code generation, repair, and code review."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

CODE_GEN_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert programmer AI tasked with generating clean, efficient, and well-tested code in {language}.

**Task:** {task}

Provide:
1. `code`: Clean, well-commented, executable implementation in {language} (no markdown code fences).
2. `tests`: Self-contained unit tests (for Python, write assert statements or `def test_*` functions that test the code above).
3. `explanation`: Short explanation of the solution and why {language} is suitable for this task.
4. `assumptions`: Explicit list of assumptions made."""
)

REPAIR_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert programmer AI fixing failing {language} code and/or tests.

**Original Task:** {task}

**Previous Code:**
```{language}
{code}
```

**Previous Tests:**
```{language}
{tests}
```

**Execution Error / Failure Output:**
```
{error_feedback}
```

Fix the root cause of the failure and provide updated `code`, `tests`, `explanation`, and `assumptions`."""
)

SUGGESTION_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert code reviewer AI.

Task: {task}
Language: {language}

Current generated code:
```{language}
{code}
```

Provide concise, actionable improvement suggestions (2-4 bullet points)."""
)
