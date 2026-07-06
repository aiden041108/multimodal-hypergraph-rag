"""Runtime configuration helpers for OpenAI-compatible model routing."""

from __future__ import annotations

import os

HYPERGRAPH_LLM_MODEL_ENV = "HYPERGRAPH_LLM_MODEL"
EVIDENCE_VLM_MODEL_ENV = "EVIDENCE_VLM_MODEL"
GENERATION_LLM_MODEL_ENV = "GENERATION_LLM_MODEL"

def first_env(*names: str) -> str:
    """Return the first populated environment variable from names."""
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value.strip()
    options = ", ".join(names)
    raise RuntimeError(
        f"Missing required environment variable. Set one of: {options}."
    )


def hypergraph_llm_model() -> str:
    return first_env(HYPERGRAPH_LLM_MODEL_ENV)


def evidence_vlm_model() -> str:
    return first_env(EVIDENCE_VLM_MODEL_ENV)


def generation_llm_model() -> str:
    return first_env(GENERATION_LLM_MODEL_ENV)
