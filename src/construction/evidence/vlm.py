"""VLM relational interpretation for visual/structural Evidence Blocks."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.tools.llm import call_llm_json, supports_temperature_zero

from .prompt import SYSTEM_PROMPT, build_visual_evidence_prompt


def interpret_visual_evidence(
    *,
    crop_path: str | Path,
    page_image_path: str | Path,
    candidate_nodes: Sequence[Mapping[str, Any]],
    candidate_edges: Sequence[Mapping[str, Any]],
    dla_label: str,
    model: str,
    source_ref: str = "",
) -> dict[str, Any]:
    """Return structured relational metadata for one visual/structural crop."""
    prompt = build_visual_evidence_prompt(
        candidate_nodes=candidate_nodes,
        candidate_edges=candidate_edges,
        dla_label=dla_label,
    )
    content = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "IMAGE 1: PRIMARY CROP EVIDENCE. Analyze this image first."},
        {
            "type": "image_url",
            "image_url": {"url": _image_data_url(Path(crop_path))},
        },
        {"type": "text", "text": "IMAGE 2: FULL PAGE CONTEXT ONLY. Use only for disambiguation."},
        {
            "type": "image_url",
            "image_url": {"url": _image_data_url(Path(page_image_path))},
        },
    ]

    request: dict[str, Any] = {
        "model": model,
        "response_format": _vlm_response_format(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0

    result = call_llm_json(
        request,
        stage="evidence_vlm",
        context={
            "item_id": str(crop_path),
            "crop_path": str(crop_path),
            "page_image_path": str(page_image_path),
            "source_ref": source_ref,
            "dla_label": dla_label,
            "model": model,
        },
    )
    return _normalize_result(result)


def build_search_text(vlm_result: Mapping[str, Any]) -> str:
    """Build retrieval text from VLM relational hyperedge descriptions."""
    descriptions = []
    for item in vlm_result.get("hyperedges", []) or []:
        if isinstance(item, Mapping):
            description = str(item.get("description", "")).strip()
            if description:
                descriptions.append(description)
    return " ".join(descriptions)


def _vlm_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "visual_relational_projection",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "skip": {"type": "boolean"},
                    "hyperedges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "description": {"type": "string"},
                                "entity_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "node_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "score": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                            },
                            "required": ["description", "entity_ids", "node_ids", "score"],
                        },
                    },
                },
                "required": ["skip", "hyperedges"],
            },
        },
    }


def _normalize_result(result: Mapping[str, Any]) -> dict[str, Any]:
    hyperedges = result.get("hyperedges", [])
    if not isinstance(hyperedges, list):
        hyperedges = []
    return {
        "skip": bool(result.get("skip", False)),
        "hyperedges": [_normalize_hyperedge(item) for item in hyperedges if isinstance(item, Mapping)],
    }


def _normalize_hyperedge(item: Mapping[str, Any]) -> dict[str, Any]:
    entity_ids = item.get("entity_ids", item.get("node_ids", []))
    node_ids = item.get("node_ids", entity_ids)
    if not isinstance(entity_ids, list):
        entity_ids = []
    if not isinstance(node_ids, list):
        node_ids = []
    return {
        "description": str(item.get("description", "")).strip(),
        "entity_ids": [str(entity_id) for entity_id in entity_ids],
        "node_ids": [str(node_id) for node_id in node_ids],
        "score": item.get("score", 0.0),
    }


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
