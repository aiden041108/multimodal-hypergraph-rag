"""LLM call for delimiter-based hyper-relation extraction."""

from __future__ import annotations

from typing import Any

from src.tools.llm import call_llm_text, supports_temperature_zero

from .prompts import SYSTEM_PROMPT, build_extraction_prompt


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
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_extraction_prompt(
                    input_text=text,
                    language=language,
                ),
            },
        ],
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


_SUMMARIZE_SYSTEM = "You are a helpful assistant that summarizes entity descriptions."

_SUMMARIZE_PROMPT = """\
You are given multiple description fragments about the entity "{entity_name}".
Each fragment was extracted from a different part of the same document.
Merge them into ONE concise, coherent description that preserves all distinct facts.
Remove redundancy but keep every unique piece of information.
Write in {language}. Return only the merged description, nothing else.

Fragments:
{descriptions}
"""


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
        "messages": [
            {"role": "system", "content": _SUMMARIZE_SYSTEM},
            {
                "role": "user",
                "content": _SUMMARIZE_PROMPT.format(
                    entity_name=entity_name,
                    descriptions=descriptions,
                    language=language,
                ),
            },
        ],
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

