"""
Model loading utilities for the Data Scientist Helper application.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import torch
from transformers import Pipeline, pipeline

DEFAULT_MODEL_ID = os.getenv("HF_MODEL_ID", "google/flan-t5-large")


def _compute_device() -> int:
    """
    Return the device index understood by transformers.pipeline.
    """
    return 0 if torch.cuda.is_available() else -1


@lru_cache(maxsize=4)
def get_pipeline(model_id: Optional[str] = None) -> Pipeline:
    """
    Lazily create and cache a text2text generation pipeline.
    """
    resolved_model = (model_id or DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
    device = _compute_device()

    try:
        text_pipe: Pipeline = pipeline(
            task="text2text-generation",
            model=resolved_model,
            tokenizer=resolved_model,
            device=device,
        )
    except Exception as exc:  # pragma: no cover - runtime safety
        message = (
            f"Failed to load model '{resolved_model}'. "
            "Verify the model name, available disk space, and that transformers can download weights."
        )
        raise RuntimeError(message) from exc

    return text_pipe
