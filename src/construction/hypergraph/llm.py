"""LLM call for delimiter-based hyper-relation extraction."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.tools.llm import call_llm_text, supports_temperature_zero

from .prompts import SYSTEM_PROMPT, build_extraction_prompt


def extract_hypergraph_fragment(
    *,
    text: str,
    page_number: int,
    source_id: str,
    model: str,
    candidate_nodes: Sequence[Mapping[str, Any]] | None = None,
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
                    candidate_nodes=candidate_nodes,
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
