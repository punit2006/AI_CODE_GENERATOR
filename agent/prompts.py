"""Prompt templates for code generation, repair, and code review."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

CODE_GEN_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert programmer AI tasked with generating clean, efficient, and well-tested code in {language}.

**Task:** {task}

Respond using EXACTLY these four markdown section headers:

### CODE
```{language}
# Your clean, well-commented implementation here
```

### TESTS
```{language}
# Self-contained unit tests (for Python, write assert statements or pytest functions that import/call the code above)
```

### EXPLANATION
Short explanation of the solution and why {language} is suitable for this task.

### ASSUMPTIONS
Bullet list of any assumptions made (or "None")."""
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

Fix the root cause of the failure. Respond using EXACTLY these four markdown section headers:

### CODE
```{language}
# Fixed implementation
```

### TESTS
```{language}
# Updated self-contained unit tests
```

### EXPLANATION
Brief explanation of what failed and how you fixed it.

### ASSUMPTIONS
Bullet list of any assumptions made (or "None")."""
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
