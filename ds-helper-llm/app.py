"""
Gradio entrypoint for the Data Scientist Helper web UI.
"""
from __future__ import annotations

import os
from typing import List, Tuple

import gradio as gr

from llm import DEFAULT_MODEL_ID, get_pipeline
from prompts import AVAILABLE_TASKS, SUPPORTED_LANGUAGES, build_prompt

MAX_INPUT_CHARS = 6000
GENERATION_KWARGS = {
    "max_new_tokens": 512,
    "temperature": 0.2,
    "top_p": 0.95,
}

FALLBACK_MODELS = [
    "google/flan-t5-base",
    "google/flan-t5-large",
]


def _model_choices() -> List[str]:
    env_model = os.getenv("HF_MODEL_ID", DEFAULT_MODEL_ID)
    unique = []
    for model in [env_model, *FALLBACK_MODELS]:
        if model not in unique:
            unique.append(model)
    return unique


def _sanitize_code(code: str) -> Tuple[str, bool]:
    if not code or not code.strip():
        raise ValueError("Please paste some Python, pandas, or SQL code first.")

    trimmed = code.strip()
    if len(trimmed) > MAX_INPUT_CHARS:
        return trimmed[:MAX_INPUT_CHARS], True
    return trimmed, False


def analyze_code(
    code: str,
    language: str,
    task: str,
    eli5: bool,
    model_choice: str,
) -> str:
    try:
        cleaned_code, truncated = _sanitize_code(code)
    except ValueError as exc:
        return f"⚠️ {exc}"

    try:
        prompt = build_prompt(cleaned_code, language, task, eli5)
    except ValueError as exc:
        return f"⚠️ {exc}"

    try:
        llm = get_pipeline(model_choice or DEFAULT_MODEL_ID)
    except RuntimeError as exc:
        return f"❌ Model load error: {exc}"

    try:
        outputs = llm(prompt, **GENERATION_KWARGS)
    except Exception as exc:  # pragma: no cover - defensive
        return f"❌ Generation failed: {exc}"

    if not outputs:
        return "⚠️ Model returned no output."

    result = outputs[0].get("generated_text", "").strip()
    if not result:
        return "⚠️ Model produced an empty response."

    if truncated:
        return (
            result
            + "\n\n> Note: Input truncated to "
            + f"{MAX_INPUT_CHARS} characters to keep the analysis responsive."
        )

    return result


def main() -> gr.Blocks:
    model_choices = _model_choices()

    with gr.Blocks(css=".gradio-container {max-width: 1200px;}") as demo:
        gr.Markdown("# Data Scientist Helper")
        with gr.Row():
            with gr.Column(scale=1):
                code_input = gr.Textbox(
                    lines=20,
                    label="Code (Python, pandas, or SQL)",
                    placeholder="Paste your code snippet here...",
                )
                language_dd = gr.Dropdown(
                    choices=SUPPORTED_LANGUAGES,
                    value=SUPPORTED_LANGUAGES[0],
                    label="Language",
                )
                task_dd = gr.Dropdown(
                    choices=AVAILABLE_TASKS,
                    value=AVAILABLE_TASKS[0],
                    label="Task",
                )
                model_dd = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[0],
                    label="Model",
                    allow_custom_value=True,
                )
                eli5_toggle = gr.Checkbox(label="Explain like I'm new to data science", value=False)
                clear_btn = gr.Button("Clear", variant="secondary")
            with gr.Column(scale=1):
                output_md = gr.Markdown("Results will appear here.")

        run_btn = gr.Button("Analyze", variant="primary")

        examples = [
            [
                "import pandas as pd\n\ndf = pd.read_csv('sales.csv')\ndf['unit_price'] = df['revenue'] / df['units']\nsummary = df.groupby('region')['unit_price'].mean()\nprint(summary)",
                "Python",
                "Explain",
                False,
            ],
            [
                "SELECT customer_id, SUM(total_amount) AS total_spend\nFROM orders\nWHERE order_date >= CURRENT_DATE - INTERVAL '90 days'\nGROUP BY customer_id\nHAVING SUM(total_amount) > 1000;",
                "SQL",
                "Optimize",
                False,
            ],
        ]

        gr.Examples(
            examples=examples,
            inputs=[code_input, language_dd, task_dd, eli5_toggle],
        )

        run_btn.click(
            analyze_code,
            inputs=[code_input, language_dd, task_dd, eli5_toggle, model_dd],
            outputs=output_md,
            concurrency_limit=2,
        )

        clear_btn.click(
            lambda: ("", "Results will appear here."),
            inputs=None,
            outputs=[code_input, output_md],
        )

        return demo


if __name__ == "__main__":
    demo = main()
    demo.launch(server_name="127.0.0.1", server_port=7860)
