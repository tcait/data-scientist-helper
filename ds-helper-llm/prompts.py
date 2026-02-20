"""
Prompt utilities for the Data Scientist Helper application.
"""
from __future__ import annotations

from textwrap import dedent

TASK_DESCRIPTIONS = {
    "Explain": "Provide a clear, structured explanation of what the code does.",
    "Debug": "Focus on identifying bugs, risky assumptions, and edge cases.",
    "Optimize": "Highlight performance concerns and propose practical optimizations.",
    "Refactor": "Suggest concise improvements to readability and maintainability without changing behavior.",
}

AVAILABLE_TASKS = list(TASK_DESCRIPTIONS.keys())

LANGUAGE_HINT = {
    "Python": "Python or pandas script",
    "SQL": "SQL query",
}

SUPPORTED_LANGUAGES = list(LANGUAGE_HINT.keys())


def build_prompt(code: str, language: str, task: str, eli5: bool) -> str:
    """
    Build a structured instruction prompt for the model.
    """
    if task not in TASK_DESCRIPTIONS:
        raise ValueError(f"Unsupported task mode: {task}")

    normalized_language = language if language in LANGUAGE_HINT else "Python"
    tone_instruction = (
        "Use welcoming, beginner-friendly language with minimal jargon."
        if eli5
        else "Use precise, professional language that is concise yet complete."
    )

    code_block = code.strip()
    if not code_block:
        raise ValueError("Cannot build a prompt for empty code input.")

    prompt = dedent(
        f"""
        You are the Data Scientist Helper, an expert reviewer for data teams.
        Your job is to read the provided {LANGUAGE_HINT[normalized_language]} and respond in Markdown.
        Task focus: {TASK_DESCRIPTIONS[task]}
        Style instructions: {tone_instruction}

        Always include the following sections with these headings exactly:
        Summary
        Step-by-step explanation
        Bugs & pitfalls
        Performance improvements
        Suggested refactor
        If a section has no content, write "None".

        Analyze the code carefully, infer intent, and keep responses grounded in the snippet.
        Reference specific lines or expressions when possible.

        Code to review:
        ```{normalized_language.lower()}
        {code_block}
        ```
        """
    ).strip()

    return prompt
