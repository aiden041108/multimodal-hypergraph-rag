"""LLM call for delimiter-based hyper-relation extraction."""

from __future__ import annotations

from typing import Any

from src.tools.llm import call_llm_text, supports_temperature_zero

from .prompts import (
    build_entity_description_summary_messages,
    build_extraction_messages,
)


def extract_hypergraph_fragment(
    *,
    text: str,
    page_number: int,
    source_id: str,
    model: str,
    language: str = "the same language as the input text",
) -> str:
    """Return the raw LLM answer for one page."""
    request: dict[str, Any] = {
        "model": model,
        "messages": build_extraction_messages(
            input_text=text,
            language=language,
        ),
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0

    return call_llm_text(
        request,
        stage="hypergraph_extraction",
        context={
            "item_id": source_id,
            "source_id": source_id,
            "page_number": page_number,
            "model": model,
        },
    )


def summarize_entity_descriptions(
    *,
    entity_name: str,
    descriptions: str,
    model: str,
    language: str = "the same language as the fragments",
) -> str:
    """Summarize multiple description fragments into one coherent description.

    Follows the HyperGraphRAG approach: when an entity accumulates too many
    description fragments across pages, an LLM call merges them into a single
    coherent description.
    """
    request: dict[str, Any] = {
        "model": model,
        "messages": build_entity_description_summary_messages(
            entity_name=entity_name,
            descriptions=descriptions,
            language=language,
        ),
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0

    return call_llm_text(
        request,
        stage="entity_description_summary",
        context={
            "item_id": entity_name,
            "model": model,
        },
    )
