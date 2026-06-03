"""LiteLLM-backed Evidence-to-HyperGraph patching."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from litellm import completion

from src.hypergraph.models import HYPEREDGE_TYPES

LINK_ROLES = {"supports", "visualizes", "refines", "qualifies"}

SYSTEM_PROMPT = """You link grounded Evidence Blocks to a Semantic HyperGraph.

Use only the provided evidence, candidate hyperedges, and existing nodes.
Do not create new nodes. Prefer no link over weak or speculative links.
If evidence is decorative, duplicated, boilerplate, unreadable, OCR noise, or
not clearly related to any candidate hyperedge, return empty arrays for it.
"""


def link_evidence_batch(
    *,
    evidence_items: List[Dict[str, Any]],
    candidate_hyperedges: List[Dict[str, Any]],
    candidate_nodes: List[Dict[str, Any]],
    model: str,
) -> Dict[str, Any]:
    request: Dict[str, Any] = {
        "model": model,
        "response_format": _response_format(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_prompt(
                    evidence_items=evidence_items,
                    candidate_hyperedges=candidate_hyperedges,
                    candidate_nodes=candidate_nodes,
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
        raise ValueError("Evidence linking LLM returned empty content.")
    return json.loads(content)


def _build_prompt(
    *,
    evidence_items: List[Dict[str, Any]],
    candidate_hyperedges: List[Dict[str, Any]],
    candidate_nodes: List[Dict[str, Any]],
) -> str:
    payload = {
        "task": (
            "For each Evidence Block, decide whether it should support/refine/"
            "visualize/qualify one of its candidate hyperedges. You may also "
            "create a new hyperedge only when the evidence clearly grounds a "
            "relation among existing candidate nodes and no candidate hyperedge "
            "already captures it."
        ),
        "rules": [
            "Use only provided candidate hyperedge IDs for links.",
            "Use only provided existing node IDs for new_hyperedges.",
            "Do not create new nodes or new concepts.",
            "Do not link noise, decorative regions, boilerplate, duplicated content, or weak matches.",
            "If evidence has no clear graph value, output empty links and new_hyperedges for that evidence.",
            "added_claim must be concise and grounded in the evidence.",
        ],
        "evidence_items": evidence_items,
        "candidate_hyperedges": candidate_hyperedges,
        "candidate_nodes": candidate_nodes,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _response_format() -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "evidence_graph_patch_batch",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "evidence_block_id": {"type": "string"},
                                "links": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "hyperedge_id": {"type": "string"},
                                            "role": {
                                                "type": "string",
                                                "enum": sorted(LINK_ROLES),
                                            },
                                            "added_claim": {"type": "string"},
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "hyperedge_id",
                                            "role",
                                            "added_claim",
                                            "confidence",
                                        ],
                                    },
                                },
                                "new_hyperedges": {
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
                                            "nodes": {
                                                "type": "array",
                                                "minItems": 2,
                                                "items": {"type": "string"},
                                            },
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "type",
                                            "description",
                                            "nodes",
                                            "confidence",
                                        ],
                                    },
                                },
                            },
                            "required": [
                                "evidence_block_id",
                                "links",
                                "new_hyperedges",
                            ],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    }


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
