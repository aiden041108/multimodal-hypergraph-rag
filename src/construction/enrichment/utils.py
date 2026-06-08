"""Shared text processing, scoring, and IO utilities for enrichment."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def clean_aliases(values: Any, name: str) -> List[str]:
    if not isinstance(values, list):
        return []

    aliases = []
    seen = set()
    normalized_name = name.lower()
    for value in values:
        alias = clean_text(value)
        if not alias:
            continue
        if alias.lower() == normalized_name:
            continue
        key = alias.lower()
        if key not in seen:
            aliases.append(alias)
            seen.add(key)
    return aliases


def normalize_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score != score:  # NaN check
        return 0.0
    return max(0.0, min(score, 1.0))


# ---------------------------------------------------------------------------
# Batching and ordering
# ---------------------------------------------------------------------------


def chunks(records: List[Dict[str, Any]], size: int) -> Iterable[List[Dict[str, Any]]]:
    for index in range(0, len(records), size):
        yield records[index : index + size]


def records_by_page(records: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["page"], []).append(record)
    return {
        page: sorted(page_records, key=_reading_order_key)
        for page, page_records in sorted(grouped.items())
    }


def _reading_order_key(record: Dict[str, Any]) -> Tuple[float, float, str]:
    bbox = record.get("bbox")
    if not isinstance(bbox, dict):
        return (float("inf"), float("inf"), str(record.get("id", "")))
    return (
        _bbox_number(bbox.get("y0")),
        _bbox_number(bbox.get("x0")),
        str(record.get("id", "")),
    )


def _bbox_number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")

def dedupe_payloads(items: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    output = []
    seen = set()
    for item in items:
        value = item.get(key)
        if value in seen:
            continue
        seen.add(value)
        output.append(item)
    return output



# ---------------------------------------------------------------------------
# Graph node/edge helpers
# ---------------------------------------------------------------------------


def next_numeric_id(items: Iterable[Any], prefix: str) -> int:
    max_number = 0
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    for item in items:
        item_id = getattr(item, "id", None)
        if item_id is None and isinstance(item, Mapping):
            item_id = item.get("id")
        match = pattern.match(str(item_id or ""))
        if match:
            max_number = max(max_number, int(match.group(1)))
    return max_number + 1


def surface_key(value: Any) -> str:
    text = clean_text(value).lower()
    if not text:
        return ""
    return re.sub(r"[^a-z0-9가-힣]+", "", text)


def surface_index(nodes: Iterable[Mapping[str, Any]]) -> Dict[str, str]:
    index: Dict[str, str] = {}
    for node in nodes:
        index_node_surfaces(index, node)
    return index


def index_node_surfaces(index: Dict[str, str], node: Mapping[str, Any]) -> None:
    node_id = clean_text(node.get("id", ""))
    if not node_id:
        return
    for value in [node.get("name", ""), *node.get("aliases", [])]:
        key = surface_key(value)
        if key and key not in index:
            index[key] = node_id


def find_surface_node_id(
    surface_to_node_id: Mapping[str, str],
    node: Mapping[str, Any],
) -> str | None:
    for value in [node.get("name", ""), *node.get("aliases", [])]:
        key = surface_key(value)
        if key in surface_to_node_id:
            return surface_to_node_id[key]
    return None


def merge_node_payload(existing: Dict[str, Any], incoming: Mapping[str, Any]) -> None:
    existing["aliases"] = clean_aliases(
        [*existing.get("aliases", []), incoming.get("name", ""), *incoming.get("aliases", [])],
        existing.get("name", ""),
    )
    existing["pages"] = sorted(set(existing.get("pages", [])) | set(incoming.get("pages", [])))
    incoming_score = normalize_score(incoming.get("score", 0.0))
    if incoming.get("description") and incoming_score > normalize_score(existing.get("score")):
        existing["description"] = incoming["description"]
    existing["score"] = max(normalize_score(existing.get("score")), incoming_score)


def edge_signature(edge: Mapping[str, Any]) -> Tuple[str, Tuple[str, ...], str]:
    return (
        clean_text(edge.get("type", "relation")),
        tuple(sorted(clean_text(node_id) for node_id in edge.get("nodes", []))),
        surface_key(edge.get("description", "")),
    )


def node_dict(node: Any) -> Dict[str, Any]:
    return {
        "id": node.id,
        "name": node.name,
        "aliases": node.aliases,
        "description": node.description,
        "pages": node.pages,
        "score": node.score,
    }


def edge_dict(edge: Any) -> Dict[str, Any]:
    return {
        "id": edge.id,
        "type": edge.type,
        "description": edge.description,
        "nodes": edge.nodes,
        "pages": edge.pages,
        "score": edge.score,
    }


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------


def write_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)
