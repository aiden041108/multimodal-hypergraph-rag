"""Build Semantic HyperGraphs from parsed page text."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from .llm import extract_hypergraph_fragment
from .models import (
    HYPEREDGE_TYPES,
    NODE_TYPES,
    HyperEdge,
    HyperGraphNode,
    SemanticHyperGraph,
)
from .source import PageText, load_page_texts

NodeIndex = Dict[Tuple[str, str], str]


def build_hypergraph_from_parsed_pages(
    parsed_dir: str | Path,
    output_dir: str | Path,
    model: str,
) -> Path:
    parsed_root = Path(parsed_dir)
    document_id = parsed_root.name
    output_root = Path(output_dir) / document_id
    raw_output_dir = _prepare_raw_output_dir(output_root)

    pages = load_page_texts(parsed_root)
    graph = SemanticHyperGraph(document_id=document_id)
    node_index: NodeIndex = {}

    print(
        f"Building Semantic HyperGraph: document={document_id}, "
        f"pages={len(pages)}, model={model}",
        flush=True,
    )

    for page_index, page in enumerate(pages, start=1):
        started_at = time.monotonic()
        print(
            f"[{page_index}/{len(pages)}] {page.id}: "
            f"calling LLM ({len(page.text):,} chars)",
            flush=True,
        )
        extraction = extract_hypergraph_fragment(
            text=page.text,
            page_number=page.page_number,
            source_id=page.id,
            model=model,
        )
        elapsed = time.monotonic() - started_at
        extracted_hyperedges = extraction.get("hyperedges", [])
        extracted_count = (
            len(extracted_hyperedges)
            if isinstance(extracted_hyperedges, list)
            else "invalid"
        )
        print(
            f"[{page_index}/{len(pages)}] {page.id}: "
            f"LLM returned {extracted_count} hyperedges in {elapsed:.1f}s",
            flush=True,
        )

        node_count_before = len(graph.nodes)
        edge_count_before = len(graph.hyperedges)
        _write_raw_extraction(raw_output_dir, page, extraction)
        _merge_extraction_into_graph(graph, page, extraction, node_index)
        print(
            f"[{page_index}/{len(pages)}] {page.id}: "
            f"graph nodes {node_count_before}->{len(graph.nodes)}, "
            f"hyperedges {edge_count_before}->{len(graph.hyperedges)}",
            flush=True,
        )

    graph.validate()

    print(f"Writing outputs under: {output_root}", flush=True)

    graph_path = output_root / "semantic_hypergraph.json"
    graph.save(graph_path)

    bipartite_path = output_root / "bipartite_hypergraph.json"
    _write_json(graph.to_bipartite_dict(), bipartite_path)

    entity_vector_records_path = output_root / "entity_vector_records.json"
    _write_json(graph.to_entity_vector_records_dict(), entity_vector_records_path)

    hyperedge_vector_records_path = output_root / "hyperedge_vector_records.json"
    _write_json(graph.to_hyperedge_vector_records_dict(), hyperedge_vector_records_path)

    readable_path = output_root / "readable_hypergraph.md"
    _write_text(graph.to_readable_markdown(), readable_path)

    print(
        f"Done: nodes={len(graph.nodes)}, hyperedges={len(graph.hyperedges)}",
        flush=True,
    )

    return graph_path


def _merge_extraction_into_graph(
    graph: SemanticHyperGraph,
    page: PageText,
    extraction: Dict[str, Any],
    node_index: NodeIndex,
) -> None:
    hyperedges = extraction.get("hyperedges", [])
    if not isinstance(hyperedges, list):
        raise ValueError(f"Extraction for {page.id} must contain a hyperedges list.")

    for item in hyperedges:
        edge_nodes = []
        seen_node_ids = set()
        for node_data in item.get("nodes", []):
            node = _node_from_extracted_data(graph, node_index, node_data, page)
            if node.id not in seen_node_ids:
                edge_nodes.append(node.id)
                seen_node_ids.add(node.id)

        if len(edge_nodes) < 2:
            continue

        edge = _edge_from_extracted_data(
            graph=graph,
            data=item,
            page=page,
            node_ids=edge_nodes,
        )
        graph.add_hyperedge(edge)


def _node_from_extracted_data(
    graph: SemanticHyperGraph,
    node_index: NodeIndex,
    data: Dict[str, Any],
    page: PageText,
) -> HyperGraphNode:
    node_type = data["type"]
    if node_type not in NODE_TYPES:
        raise ValueError(f"Unsupported node type from LLM: {node_type}")

    name = _clean_text(data["name"])
    aliases = _clean_aliases(data.get("aliases", []), name)
    score = _normalize_score(data.get("score", 0.0))

    existing = _find_existing_node(graph, node_index, node_type, name, aliases)
    incoming = HyperGraphNode(
        id=existing.id if existing else _next_node_id(graph),
        name=name,
        type=node_type,
        aliases=aliases,
        description=_clean_text(data.get("description", "")),
        pages=[page.page_number],
        score=score,
    )

    if existing is None:
        graph.add_node(incoming)
        _index_node(node_index, incoming)
        return incoming

    _merge_node(existing, incoming)
    _index_node(node_index, existing)
    return existing


def _edge_from_extracted_data(
    graph: SemanticHyperGraph,
    data: Dict[str, Any],
    page: PageText,
    node_ids: List[str],
) -> HyperEdge:
    edge_type = data["type"]
    if edge_type not in HYPEREDGE_TYPES:
        raise ValueError(f"Unsupported hyperedge type from LLM: {edge_type}")

    return HyperEdge(
        id=_next_hyperedge_id(graph),
        type=edge_type,
        description=_clean_text(data.get("description", "")),
        nodes=node_ids,
        pages=[page.page_number],
        score=_normalize_score(data.get("score", 0.0)),
    )


def _find_existing_node(
    graph: SemanticHyperGraph,
    node_index: NodeIndex,
    node_type: str,
    name: str,
    aliases: List[str],
) -> HyperGraphNode | None:
    for key in _node_keys(node_type, [name, *aliases]):
        node_id = node_index.get(key)
        if node_id is None:
            continue
        existing = graph.get_node(node_id)
        if existing is not None:
            return existing
    return None


def _merge_node(existing: HyperGraphNode, incoming: HyperGraphNode) -> None:
    alias_candidates = [*existing.aliases, *incoming.aliases]
    if incoming.name.lower() != existing.name.lower():
        alias_candidates.append(incoming.name)

    existing.aliases = _clean_aliases(alias_candidates, existing.name)
    existing.pages = sorted(set(existing.pages) | set(incoming.pages))

    if incoming.description and (
        not existing.description or incoming.score > existing.score
    ):
        existing.description = incoming.description
    existing.score = max(existing.score, incoming.score)


def _index_node(node_index: NodeIndex, node: HyperGraphNode) -> None:
    for key in _node_keys(node.type, [node.name, *node.aliases]):
        node_index.setdefault(key, node.id)


def _node_keys(node_type: str, names: List[str]) -> Set[Tuple[str, str]]:
    keys = set()
    for name in names:
        for surface in _canonical_surfaces(name):
            keys.add((node_type, surface))
    return keys


def _canonical_surfaces(value: str) -> Set[str]:
    compact = re.sub(r"[^a-zA-Z0-9]+", "", value).lower()
    if not compact:
        return set()

    surfaces = {compact}
    match = re.fullmatch(r"([a-z]+)(\d+)", compact)
    if match is None:
        return surfaces

    prefix, digits = match.groups()
    normalized_digits = str(int(digits))
    surfaces.add(f"{prefix}{normalized_digits}")

    if prefix == "line":
        surfaces.add(f"l{normalized_digits}")
    elif prefix == "l":
        surfaces.add(f"line{normalized_digits}")

    return surfaces


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _clean_aliases(values: Any, name: str) -> List[str]:
    if not isinstance(values, list):
        return []

    aliases = []
    seen = set()
    normalized_name = name.lower()
    for value in values:
        alias = _clean_text(value)
        if not alias:
            continue
        if alias.lower() == normalized_name:
            continue
        key = alias.lower()
        if key not in seen:
            aliases.append(alias)
            seen.add(key)
    return aliases


def _next_node_id(graph: SemanticHyperGraph) -> str:
    return f"n_{len(graph.nodes) + 1:06d}"


def _next_hyperedge_id(graph: SemanticHyperGraph) -> str:
    return f"h_{len(graph.hyperedges) + 1:06d}"


def _write_raw_extraction(
    output_dir: Path,
    page: PageText,
    extraction: Dict[str, Any],
) -> Path:
    path = output_dir / f"{page.id}.json"
    _write_json(
        {
            "page_id": page.id,
            "page_number": page.page_number,
            "source_text_path": str(page.text_path),
            "extraction": extraction,
        },
        path,
    )
    return path


def _write_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)


def _prepare_raw_output_dir(output_root: Path) -> Path:
    raw_output_dir = output_root / "raw_extractions"
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    for stale_path in raw_output_dir.glob("*.json"):
        stale_path.unlink()
    return raw_output_dir


def _normalize_score(value: Any) -> float:
    score = float(value)
    if score > 1.0:
        score = score / 10.0 if score <= 10.0 else score / 100.0
    return max(0.0, min(score, 1.0))
