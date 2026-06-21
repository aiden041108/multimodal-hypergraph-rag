"""HyperGraphRAG-style text hypergraph builder.

Flow:
1. Load parsed page text as construction chunks.
2. Extract hyper-relations and participant entities from each chunk.
3. Merge repeated entity names and repeated hyper-relations into one graph.

This stage intentionally does not retrieve previous graph nodes for LLM-side
deduplication. It builds the first text-derived relational layer from source
text only, then performs deterministic local merging.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

from .llm import extract_hypergraph_fragment, summarize_entity_descriptions
from .models import HyperEdge, HyperGraphNode, RelationalHyperGraph
from .prompts import COMPLETION_DELIMITER, RECORD_DELIMITER, TUPLE_DELIMITER
from .source import PageText, load_page_texts

HYPERGRAPH_LLM_MODEL = (
    os.environ.get("HYPERGRAPH_LLM_MODEL")
    or os.environ.get("OPENAI_LLM_MODEL")
    or os.environ.get("OPNEAI_LLM_MODEL")
    or os.environ.get("LLM_MODEL")
    # Legacy fallback for quick rollback to older LiteLLM-based env files.
    or os.environ.get("LITELLM_HYPERGRAPH_MODEL")
    or os.environ.get("LITELLM_MODEL")
    or "gpt-4o"
)
DESCRIPTION_SEP = "<SEP>"
DESCRIPTION_SUMMARY_THRESHOLD = 500


def build_hypergraph_from_parsed_pages(
    parsed_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Build a text-derived relational hypergraph from parsed page text."""
    parsed_root = Path(parsed_dir)
    document_id = parsed_root.name
    output_root = Path(output_dir) / document_id
    output_root.mkdir(parents=True, exist_ok=True)

    pages = load_page_texts(parsed_root)
    graph = RelationalHyperGraph(document_id=document_id)

    print(
        f"Building HyperGraph: document={document_id}, pages={len(pages)}, model={HYPERGRAPH_LLM_MODEL}",
        flush=True,
    )

    for page_index, page in enumerate(pages, start=1):
        print(
            f"[{page_index}/{len(pages)}] {page.source_id}: extracting text relations",
            flush=True,
        )
        answer = extract_hypergraph_fragment(
            text=page.text,
            page_number=page.page_number,
            source_id=page.source_id,
            model=HYPERGRAPH_LLM_MODEL,
        )
        segments = _parse_llm_answer(answer)
        _merge_segments(graph, page, segments)

    _summarize_long_descriptions(graph)

    graph.validate()
    graph_path = output_root / "relational_hypergraph.json"
    graph.save(graph_path)
    _write_json(graph.to_bipartite_dict(), output_root / "bipartite_hypergraph.json")
    _write_text(graph.to_readable_markdown(), output_root / "readable_hypergraph.md")
    print(
        f"Done: nodes={len(graph.nodes)}, hyperedges={len(graph.hyperedges)}",
        flush=True,
    )
    return graph_path


# ---------------------------------------------------------------------------
# LLM answer -> graph segments
# ---------------------------------------------------------------------------


def _parse_llm_answer(answer: str) -> list[dict[str, Any]]:
    clean_answer = answer.split(COMPLETION_DELIMITER, 1)[0]
    raw_records = _split_records(clean_answer)

    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_record in raw_records:
        fields = _record_fields(raw_record)
        if not fields:
            continue
        record_type = fields[0].strip().strip('"').strip("'").casefold()
        if record_type == "hyper-relation" and len(fields) >= 3:
            current = {
                "description": fields[1],
                "score": _normalize_score(fields[2], scale=10.0),
                "entities": [],
            }
            segments.append(current)
        elif record_type == "entity" and len(fields) >= 5 and current is not None:
            current["entities"].append(
                {
                    "name": fields[1],
                    "entity_type": fields[2],
                    "description": fields[3],
                    "score": _normalize_score(fields[4], scale=100.0),
                }
            )
    return segments


def _split_records(answer: str) -> list[str]:
    parts = re.split(rf"\s*(?:\*\*)?{re.escape(RECORD_DELIMITER)}(?:\*\*)?\s*", answer)
    records = [part.strip() for part in parts if part.strip()]
    if len(records) > 1:
        return records
    return re.findall(r"\([^()]*\)", answer)


def _record_fields(record: str) -> list[str]:
    text = record.strip().strip(",")
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    fields = [field.strip().strip('"').strip("'") for field in text.split(TUPLE_DELIMITER)]
    return [field for field in fields if field]


# ---------------------------------------------------------------------------
# Segment merge
# ---------------------------------------------------------------------------


def _merge_segments(
    graph: RelationalHyperGraph,
    page: PageText,
    segments: list[dict[str, Any]],
) -> None:
    for segment in segments:
        node_ids: list[str] = []
        seen: set[str] = set()
        for entity in segment.get("entities", []):
            node = _merge_entity(graph, entity)
            if node is None or node.id in seen:
                continue
            node_ids.append(node.id)
            seen.add(node.id)
        if len(node_ids) < 2:
            continue
        _merge_hyperedge(graph, page, segment, node_ids)


def _merge_entity(
    graph: RelationalHyperGraph,
    entity: Mapping[str, Any],
) -> HyperGraphNode | None:
    name = _clean(entity.get("name", ""))
    if not name:
        return None

    existing = _find_existing_node(graph, name)
    if existing is None:
        node = HyperGraphNode(
            id=_next_node_id(graph),
            name=name,
            entity_type=_clean(entity.get("entity_type", "")),
            description=_clean(entity.get("description", "")),
            score=float(entity.get("score", 0.0)),
        )
        graph.add_node(node)
        return node

    if not existing.entity_type:
        existing.entity_type = _clean(entity.get("entity_type", ""))
    description = _clean(entity.get("description", ""))
    if description:
        existing.description = _merge_description(existing.description, description)
    existing.score = max(existing.score, float(entity.get("score", 0.0)))
    return existing


def _find_existing_node(
    graph: RelationalHyperGraph,
    name: str,
) -> HyperGraphNode | None:
    key = _norm_entity(name)
    for node in graph.nodes:
        if key == _norm_entity(node.name):
            return node
    return None

def _merge_hyperedge(
    graph: RelationalHyperGraph,
    page: PageText,
    segment: Mapping[str, Any],
    node_ids: list[str],
) -> None:
    description = _clean(segment.get("description", ""))
    if not description:
        return
    existing = _find_existing_hyperedge(graph, description, node_ids)
    source = page.source_location
    score = float(segment.get("score", 0.0))
    if existing is None:
        graph.add_hyperedge(
            HyperEdge(
                id=_next_hyperedge_id(graph),
                type="relation",
                description=description,
                nodes=node_ids,
                pages=[page.page_number],
                source=[source],
                score=score,
            )
        )
        return

    if page.page_number not in existing.pages:
        existing.pages.append(page.page_number)
        existing.pages.sort()
    if source not in existing.source:
        existing.source.append(source)
    existing.score = max(existing.score, score)


def _find_existing_hyperedge(
    graph: RelationalHyperGraph,
    description: str,
    node_ids: list[str],
) -> HyperEdge | None:
    desc_key = _norm(description)
    node_set = set(node_ids)
    for edge in graph.hyperedges:
        if _norm(edge.description) == desc_key and set(edge.nodes) == node_set:
            return edge
    return None


def _next_node_id(graph: RelationalHyperGraph) -> str:
    return f"n_{len(graph.nodes) + 1:06d}"


def _next_hyperedge_id(graph: RelationalHyperGraph) -> str:
    return f"h_{len(graph.hyperedges) + 1:06d}"


def _normalize_score(value: Any, *, scale: float) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(score / scale, 1.0))




def _merge_description(existing: str, incoming: str) -> str:
    """Join description fragments with <SEP>. Summarization is done later."""
    existing = _clean(existing)
    incoming = _clean(incoming)
    if not existing:
        return incoming
    if not incoming or _norm(incoming) in _norm(existing):
        return existing
    if _norm(existing) in _norm(incoming):
        return incoming
    return f"{existing}{DESCRIPTION_SEP}{incoming}"


def _summarize_long_descriptions(graph: RelationalHyperGraph) -> None:
    """Summarize entity descriptions that exceed the threshold.

    Follows the HyperGraphRAG approach: descriptions are accumulated with
    <SEP> during page-level merging, then any entity whose description
    exceeds DESCRIPTION_SUMMARY_THRESHOLD characters is summarized via LLM.
    """
    candidates = [
        node for node in graph.nodes
        if len(node.description) > DESCRIPTION_SUMMARY_THRESHOLD
    ]
    if not candidates:
        return

    print(
        f"Summarizing {len(candidates)} entity descriptions (threshold={DESCRIPTION_SUMMARY_THRESHOLD} chars)",
        flush=True,
    )
    for node in candidates:
        try:
            summarized = summarize_entity_descriptions(
                entity_name=node.name,
                descriptions=node.description,
                model=HYPERGRAPH_LLM_MODEL,
            )
            if summarized:
                node.description = _clean(summarized)
        except Exception as error:
            print(
                f"  Warning: failed to summarize '{node.name}': {error}",
                flush=True,
            )


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _norm(value: str) -> str:
    return _clean(value).casefold()


def _norm_entity(value: str) -> str:
    text = _norm(value)
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
