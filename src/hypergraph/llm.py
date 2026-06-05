"""LiteLLM-backed extraction for Semantic HyperGraph construction."""

from __future__ import annotations

from typing import Any, Dict

from src.llm_runtime import call_litellm_json, supports_temperature_zero

from .models import HYPEREDGE_TYPES
from .prompts import SYSTEM_PROMPT, build_extraction_prompt


def extract_hypergraph_fragment(
    text: str,
    page_number: int,
    source_id: str,
    model: str,
    retrieval_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    request: Dict[str, Any] = {
        "model": model,
        "response_format": _hypergraph_response_format(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_extraction_prompt(
                    page_number=page_number,
                    source_id=source_id,
                    text=text,
                    retrieval_context=retrieval_context,
                ),
            },
        ],
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0

    return call_litellm_json(
        request,
        stage="hypergraph_extraction",
        context={
            "item_id": source_id,
            "source_id": source_id,
            "page_number": page_number,
            "model": model,
        },
    )


def _hypergraph_response_format() -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "semantic_hypergraph_fragment",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "hyperedges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": sorted(HYPEREDGE_TYPES),
                                },
                                "description": {"type": "string"},
                                "score": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                                "nodes": {
                                    "type": "array",
                                    "minItems": 2,
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "name": {"type": "string"},
                                            "aliases": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                            "description": {"type": "string"},
                                            "reuse_node_id": {"type": "string"},
                                            "score": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "name",
                                            "aliases",
                                            "description",
                                            "reuse_node_id",
                                            "score",
                                        ],
                                    },
                                },
                            },
                            "required": [
                                "type",
                                "description",
                                "score",
                                "nodes",
                            ],
                        },
                    }
                },
                "required": ["hyperedges"],
            },
        },
    }
