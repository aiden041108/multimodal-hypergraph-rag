"""Bootstrap QA JSONL candidates from graph/evidence artifacts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def bootstrap_qa_candidates(
    *,
    graph_path: str | Path,
    evidence_blocks_path: str | Path | None = None,
    output_path: str | Path,
    limit: int = 50,
    include_text_only: bool = False,
) -> Path:
    """Create manually editable QA candidates with gold IDs already attached."""
    graph = _read_json(graph_path)
    evidence_by_id = _evidence_by_id(evidence_blocks_path) if evidence_blocks_path else {}
    node_by_id = {
        str(node.get("id")): dict(node)
        for node in graph.get("nodes", []) or []
        if isinstance(node, Mapping) and node.get("id")
    }
    candidates = _candidate_edges(
        graph.get("hyperedges", []) or [],
        evidence_by_id=evidence_by_id,
        include_text_only=include_text_only,
    )[:limit]
    rows = [
        _qa_row(
            document_id=str(graph.get("document_id", "doc")),
            edge=edge,
            node_by_id=node_by_id,
            evidence_by_id=evidence_by_id,
            index=index,
        )
        for index, edge in enumerate(candidates, start=1)
    ]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            json.dump(row, handle, ensure_ascii=False)
            handle.write("\n")
    return path


def _candidate_edges(
    edges: Sequence[Mapping[str, Any]],
    *,
    evidence_by_id: Mapping[str, Mapping[str, Any]],
    include_text_only: bool,
) -> list[Mapping[str, Any]]:
    filtered = []
    for edge in edges:
        if not isinstance(edge, Mapping):
            continue
        description = str(edge.get("description", "")).strip()
        if len(description) < 20:
            continue
        evidence_id = str(edge.get("evidence_id", "")).strip()
        if evidence_id:
            filtered.append(edge)
        elif include_text_only:
            filtered.append(edge)
    return sorted(
        filtered,
        key=lambda edge: (
            0 if str(edge.get("evidence_id", "")).strip() else 1,
            -float(edge.get("score", 0.0) or 0.0),
            str(edge.get("id", "")),
        ),
    )


def _qa_row(
    *,
    document_id: str,
    edge: Mapping[str, Any],
    node_by_id: Mapping[str, Mapping[str, Any]],
    evidence_by_id: Mapping[str, Mapping[str, Any]],
    index: int,
) -> dict[str, Any]:
    edge_id = str(edge.get("id", "")).strip()
    evidence_id = str(edge.get("evidence_id", "")).strip()
    node_ids = [
        str(node_id).strip()
        for node_id in edge.get("nodes", []) or []
        if str(node_id).strip()
    ]
    node_names = [
        str(node_by_id.get(node_id, {}).get("name", "")).strip()
        for node_id in node_ids
        if str(node_by_id.get(node_id, {}).get("name", "")).strip()
    ]
    pages = _positive_ints(edge.get("pages", []))
    edge_type = str(edge.get("type", "")).strip() or "relation"
    description = str(edge.get("description", "")).strip()
    question = _question_for_edge(edge_type=edge_type, description=description)
    tags = ["bootstrap", edge_type]
    if evidence_id:
        tags.append("visual")
    if node_names:
        tags.extend(_tag_name(name) for name in node_names[:2])
    row = {
        "id": f"{_safe_id(document_id)}_bootstrap_{index:04d}",
        "question": question,
        "reference_answer": description,
        "gold_hyperedge_ids": [edge_id] if edge_id else [],
        "gold_evidence_block_ids": [evidence_id] if evidence_id else [],
        "gold_node_ids": node_ids,
        "gold_pages": pages,
        "tags": _unique(tags),
        "requires_visual": bool(evidence_id),
        "review_status": "needs_manual_review",
    }
    if evidence_id and evidence_id in evidence_by_id:
        row["evidence_type"] = evidence_by_id[evidence_id].get("type", "")
        row["crop_path"] = evidence_by_id[evidence_id].get("crop_path", "")
    return row


def _question_for_edge(*, edge_type: str, description: str) -> str:
    cleaned = description.rstrip(".")
    if edge_type in {"picture", "table", "formula", "code"}:
        return f"What does the {edge_type} evidence show about {cleaned}?"
    return f"What does the document state about {cleaned}?"


def _evidence_by_id(path: str | Path | None) -> dict[str, Mapping[str, Any]]:
    if path is None:
        return {}
    payload = _read_json(path)
    return {
        str(block.get("id")): dict(block)
        for block in payload.get("blocks", []) or []
        if isinstance(block, Mapping) and block.get("id")
    }


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _positive_ints(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    result: list[int] = []
    seen: set[int] = set()
    for item in value:
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in seen:
            result.append(number)
            seen.add(number)
    return result


def _safe_id(text: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").casefold()
    return value or "doc"


def _tag_name(text: str) -> str:
    return _safe_id(text)[:40]


def _unique(values: Sequence[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            result.append(text)
            seen.add(text)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap QA JSONL candidates from linked graph artifacts."
    )
    parser.add_argument("--graph-path", required=True)
    parser.add_argument("--evidence-blocks-path", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--include-text-only",
        action="store_true",
        help="Also generate candidates from text-only hyperedges.",
    )
    args = parser.parse_args()
    path = bootstrap_qa_candidates(
        graph_path=args.graph_path,
        evidence_blocks_path=args.evidence_blocks_path,
        output_path=args.output,
        limit=args.limit,
        include_text_only=args.include_text_only,
    )
    print(f"Wrote QA candidates: {path}")


if __name__ == "__main__":
    main()
