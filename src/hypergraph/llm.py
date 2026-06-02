"""LiteLLM-backed extraction for Semantic HyperGraph construction."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from litellm import completion

from .models import HYPEREDGE_TYPES, NODE_TYPES
from .prompts import SYSTEM_PROMPT, build_extraction_prompt


def extract_hypergraph_fragment(
    text: str,
    page_number: int,
    source_id: str,
    model: str,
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
                ),
            },
        ],
    }
    if _supports_temperature_zero(model):
        request["temperature"] = 0

    api_base = _first_env("LITELLM_BASE_URL", "LITELLM_API_BASE", "OPENAI_API_BASE")
    api_key = _first_env("LITELLM_API_KEY", "OPENAI_API_KEY")
    if api_base:
        request["model"] = _openai_compatible_proxy_model(model)
        request["api_base"] = api_base.rstrip("/")
    if api_key:
        request["api_key"] = api_key

    response = completion(**request)
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError(f"LLM returned empty content for source {source_id}.")
    return json.loads(content)


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _supports_temperature_zero(model: str) -> bool:
    normalized = model.lower()
    fixed_temperature_prefixes = (
        "openai/gpt-5",
        "gpt-5",
        "openai/o",
        "o3",
        "o4",
        "deepseek.r1",
    )
    return not normalized.startswith(fixed_temperature_prefixes)


def _openai_compatible_proxy_model(model: str) -> str:
    if model.startswith("openai/openai/"):
        return model
    return f"openai/{model}"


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
                                            "type": {
                                                "type": "string",
                                                "enum": sorted(NODE_TYPES),
                                            },
                                            "aliases": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                            "description": {"type": "string"},
                                            "score": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "name",
                                            "type",
                                            "aliases",
                                            "description",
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
