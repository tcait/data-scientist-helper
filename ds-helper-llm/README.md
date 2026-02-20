# Data Scientist Helper (LLM)

A lightweight Gradio web UI that reviews Python/pandas or SQL snippets locally using a Hugging Face text-generation model. Paste code and instantly get a structured explanation, bugs & pitfalls, optimization ideas, and a concise refactor suggestion. The UI also supports a beginner-friendly (ELI5) tone.

## Setup

### Poetry (recommended)

```bash
cd ds-helper-llm
poetry install
```

Poetry will create and manage the virtual environment automatically (`poetry env info` shows its path).

### pip alternative

Prefer Poetry, but a plain virtual environment still works:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run will download the default `google/flan-t5-large` weights (~3GB). Make sure you have enough disk space and bandwidth.

## Run

Start the UI with Poetry (or replace the command with the equivalent from your venv):

```bash
poetry run python app.py
```

This starts Gradio at http://127.0.0.1:7860. Open that URL in your browser to use the tool.

## Configuration

- **Model selection**
  - By default the app loads `google/flan-t5-large`.
  - Override this by setting `HF_MODEL_ID` before launching, e.g. `export HF_MODEL_ID=google/flan-t5-base`.
  - You can also pick any available model from the dropdown in the UI (custom entries allowed).
- **Hardware**
  - If PyTorch detects a CUDA GPU it will use it automatically; otherwise it falls back to CPU.
  - CPU inference works but may take ~15–20 seconds for the large FLAN model. Consider switching to `flan-t5-base` if you need faster responses.

## Notes

- The UI sanitizes input (trims whitespace, caps at 6,000 characters) to keep responses fast.
- All inference happens locally through `transformers.pipeline`; no external APIs are called.
- For the best experience, keep snippets reasonably small and focused on a single task.
