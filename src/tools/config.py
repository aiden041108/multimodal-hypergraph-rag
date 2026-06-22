"""Runtime configuration helpers for OpenAI-compatible model routing."""

from __future__ import annotations

import os

HYPERGRAPH_LLM_MODEL_ENV = "HYPERGRAPH_LLM_MODEL"
EVIDENCE_VLM_MODEL_ENV = "EVIDENCE_VLM_MODEL"
GENERATION_LLM_MODEL_ENV = "GENERATION_LLM_MODEL"
LITELLM_MODEL_ENV = "LITELLM_MODEL"
LOCAL_LLM_ENV = "LOCAL_LLM"


def required_env(name: str) -> str:
    """Return a required environment variable or fail with an actionable error."""
    value = os.environ.get(name)
    if value is None or not value.strip():
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            "Set it in .env or in the shell before running this command."
        )
    return value.strip()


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


def local_llm_enabled() -> bool:
    """Return whether calls should use direct OpenAI instead of LiteLLM.

    Temporary cost-control switch:
    - LOCAL_LLM=TRUE  -> direct OpenAI API
    - LOCAL_LLM=FALSE -> LiteLLM proxy

    TODO(publish): remove the LiteLLM branch and always use direct OpenAI.
    """
    value = os.environ.get(LOCAL_LLM_ENV)
    if value is None or not value.strip():
        return True
    return value.strip().casefold() in {"1", "true", "yes", "y", "on"}


def provider_name() -> str:
    return "openai" if local_llm_enabled() else "litellm"


def hypergraph_llm_model() -> str:
    if local_llm_enabled():
        return first_env(HYPERGRAPH_LLM_MODEL_ENV)
    return first_env(LITELLM_MODEL_ENV, HYPERGRAPH_LLM_MODEL_ENV)


def evidence_vlm_model() -> str:
    if local_llm_enabled():
        return first_env(EVIDENCE_VLM_MODEL_ENV)
    return first_env(LITELLM_MODEL_ENV, EVIDENCE_VLM_MODEL_ENV)


def generation_llm_model() -> str:
    if local_llm_enabled():
        return first_env(GENERATION_LLM_MODEL_ENV)
    return first_env(LITELLM_MODEL_ENV, GENERATION_LLM_MODEL_ENV)
