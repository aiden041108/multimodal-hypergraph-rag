"""Build Semantic HyperGraphs from parsed page text."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from src.retrieval import NanoVectorStore, retrieve
from src.run_report import RunReport

from .llm import extract_hypergraph_fragment
from .models import (
    HYPEREDGE_TYPES,
    HyperEdge,
    HyperGraphNode,
    SemanticHyperGraph,
)
from .source import PageText, load_page_texts

NodeIndex = Dict[str, str]


def build_hypergraph_from_parsed_pages(
    parsed_dir: str | Path,
    output_dir: str | Path,
    model: str,
    embedding_model: str | None = None,
) -> Path:
    parsed_root = Path(parsed_dir)
    document_id = parsed_root.name
    output_root = Path(output_dir) / document_id
    raw_output_dir = _prepare_raw_output_dir(output_root)
    report = RunReport(output_root, "Semantic HyperGraph Construction")

    pages = load_page_texts(parsed_root)
    graph = SemanticHyperGraph(document_id=document_id)
    node_index: NodeIndex = {}
    vector_store = _make_vector_store(
        document_id=document_id,
        output_root=output_root,
        embedding_model=embedding_model or os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3"),
    )

    print(
        f"Building Semantic HyperGraph: document={document_id}, "
        f"pages={len(pages)}, model={model}, retrieval=nano",
        flush=True,
    )

    for page_index, page in enumerate(pages, start=1):
        started_at = time.monotonic()
        retrieval_context = _retrieve_existing_context(
            graph=graph,
            vector_store=vector_store,
            page=page,
        )
        candidate_node_ids = {
            node["node_id"] for node in (retrieval_context or {}).get("nodes", [])
        }
        print(
            f"[{page_index}/{len(pages)}] {page.id}: "
            f"calling LLM ({len(page.text):,} chars, "
            f"candidate_nodes={len(candidate_node_ids)})",
            flush=True,
        )
        try:
            extraction = extract_hypergraph_fragment(
                text=page.text,
                page_number=page.page_number,
                source_id=page.id,
                model=model,
                retrieval_context=retrieval_context,
            )
        except Exception as error:
            elapsed = time.monotonic() - started_at
            print(
                f"[{page_index}/{len(pages)}] {page.id}: "
                f"LLM failed after {elapsed:.1f}s; page skipped",
                flush=True,
            )
            report.error(
                stage="hypergraph_extraction",
                item_id=page.id,
                error=error,
                handled=True,
                page_number=page.page_number,
                elapsed_seconds=round(elapsed, 3),
            )
            _write_raw_extraction_error(raw_output_dir, page, error)
            continue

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
        try:
            warnings = _merge_extraction_into_graph(
                graph,
                page,
                extraction,
                node_index,
                candidate_node_ids,
                vector_store,
            )
        except Exception as error:
            print(
                f"[{page_index}/{len(pages)}] {page.id}: "
                "merge failed; page extraction saved but skipped",
                flush=True,
            )
            report.error(
                stage="hypergraph_merge",
                item_id=page.id,
                error=error,
                handled=True,
                page_number=page.page_number,
            )
            continue
        for warning in warnings:
            warning_details = dict(warning)
            warning_message = warning_details.pop("message")
            report.warning(
                stage="hypergraph_merge",
                item_id=page.id,
                message=warning_message,
                page_number=page.page_number,
                **warning_details,
            )
        print(
            f"[{page_index}/{len(pages)}] {page.id}: "
            f"graph nodes {node_count_before}->{len(graph.nodes)}, "
            f"hyperedges {edge_count_before}->{len(graph.hyperedges)}",
            flush=True,
        )
        report.success(
            stage="hypergraph_extraction",
            item_id=page.id,
            message="Page extracted and merged.",
            page_number=page.page_number,
            elapsed_seconds=round(elapsed, 3),
            hyperedges_returned=extracted_count,
            nodes_added=len(graph.nodes) - node_count_before,
            hyperedges_added=len(graph.hyperedges) - edge_count_before,
            retrieved_candidate_nodes=len(candidate_node_ids),
            retrieved_candidate_hyperedges=len(
                (retrieval_context or {}).get("hyperedges", [])
            ),
            warnings=len(warnings),
        )

    try:
        graph.validate()
    except Exception as error:
        report.error(
            stage="hypergraph_validation",
            item_id=document_id,
            error=error,
            handled=False,
            nodes=len(graph.nodes),
            hyperedges=len(graph.hyperedges),
        )
        report.write_summary()
        raise

    print(f"Writing outputs under: {output_root}", flush=True)

    graph_path = output_root / "semantic_hypergraph.json"
    graph.save(graph_path)

    bipartite_path = output_root / "bipartite_hypergraph.json"
    _write_json(graph.to_bipartite_dict(), bipartite_path)

    entity_vector_records_path = output_root / "entity_vector_records.json"
    _write_json(graph.to_entity_vector_records_dict(), entity_vector_records_path)

    hyperedge_vector_records_path = output_root / "hyperedge_vector_records.json"
    _write_json(graph.to_hyperedge_vector_records_dict(), hyperedge_vector_records_path)

    vector_store.write_artifacts(graph.to_dict(), output_root / "vdb")

    readable_path = output_root / "readable_hypergraph.md"
    _write_text(graph.to_readable_markdown(), readable_path)

    print(
        f"Done: nodes={len(graph.nodes)}, hyperedges={len(graph.hyperedges)}",
        flush=True,
    )
    report.write_summary()

    return graph_path


def _merge_extraction_into_graph(
    graph: SemanticHyperGraph,
    page: PageText,
    extraction: Dict[str, Any],
    node_index: NodeIndex,
    candidate_node_ids: Set[str],
    vector_store: Any | None = None,
) -> List[Dict[str, Any]]:
    warnings: List[Dict[str, Any]] = []
    hyperedges = extraction.get("hyperedges", [])
    if not isinstance(hyperedges, list):
        raise ValueError(f"Extraction for {page.id} must contain a hyperedges list.")

    for edge_index, item in enumerate(hyperedges):
        if not isinstance(item, dict):
            warnings.append(
                {
                    "edge_index": edge_index,
                    "message": "Skipped non-object hyperedge item.",
                    "value_type": type(item).__name__,
                }
            )
            continue

        node_items = item.get("nodes", [])
        if not isinstance(node_items, list):
            warnings.append(
                {
                    "edge_index": edge_index,
                    "message": "Skipped hyperedge with non-list nodes.",
                    "value_type": type(node_items).__name__,
                }
            )
            continue

        edge_nodes = []
        seen_node_ids = set()
        for node_index_value, node_data in enumerate(node_items):
            if not isinstance(node_data, dict) or not _clean_text(node_data.get("name", "")):
                warnings.append(
                    {
                        "edge_index": edge_index,
                        "node_index": node_index_value,
                        "message": "Skipped invalid node item.",
                    }
                )
                continue
            reuse_node_id = _clean_text(node_data.get("reuse_node_id", ""))
            if reuse_node_id and reuse_node_id not in candidate_node_ids:
                warnings.append(
                    {
                        "edge_index": edge_index,
                        "node_index": node_index_value,
                        "message": "Ignored reuse_node_id outside retrieved candidates.",
                        "reuse_node_id": reuse_node_id,
                    }
                )
            node = _node_from_extracted_data(
                graph,
                node_index,
                node_data,
                page,
                candidate_node_ids,
                vector_store,
            )
            if node.id not in seen_node_ids:
                edge_nodes.append(node.id)
                seen_node_ids.add(node.id)

        if len(edge_nodes) < 2:
            warnings.append(
                {
                    "edge_index": edge_index,
                    "message": "Skipped hyperedge with fewer than two valid nodes.",
                }
            )
            continue

        try:
            edge = _edge_from_extracted_data(
                graph=graph,
                data=item,
                page=page,
                node_ids=edge_nodes,
            )
        except Exception as error:
            warnings.append(
                {
                    "edge_index": edge_index,
                    "message": "Skipped invalid hyperedge.",
                    "error": str(error),
                }
            )
            continue
        graph.add_hyperedge(edge)
        if vector_store is not None:
            vector_store.upsert_hyperedge(_edge_dict(edge))
    return warnings


def _node_from_extracted_data(
    graph: SemanticHyperGraph,
    node_index: NodeIndex,
    data: Dict[str, Any],
    page: PageText,
    candidate_node_ids: Set[str],
    vector_store: Any | None = None,
) -> HyperGraphNode:
    name = _clean_text(data["name"])
    aliases = _clean_aliases(data.get("aliases", []), name)
    score = _normalize_score(data.get("score", 0.0))

    reuse_node_id = _clean_text(data.get("reuse_node_id", ""))
    existing = None
    if reuse_node_id and reuse_node_id in candidate_node_ids:
        existing = graph.get_node(reuse_node_id)
    if existing is None:
        existing = _find_existing_node(graph, node_index, name, aliases)
    incoming = HyperGraphNode(
        id=existing.id if existing else _next_node_id(graph),
        name=name,
        aliases=aliases,
        description=_clean_text(data.get("description", "")),
        pages=[page.page_number],
        score=score,
    )

    if existing is None:
        graph.add_node(incoming)
        _index_node(node_index, incoming)
        if vector_store is not None:
            vector_store.upsert_node(_node_dict(incoming))
        return incoming

    _merge_node(existing, incoming)
    _index_node(node_index, existing)
    if vector_store is not None:
        vector_store.upsert_node(_node_dict(existing))
    return existing


def _retrieve_existing_context(
    *,
    graph: SemanticHyperGraph,
    vector_store: Any,
    page: PageText,
) -> Dict[str, Any] | None:
    if not graph.nodes:
        return None
    return retrieve(
        query=_retrieval_query_text(page.text),
        graph=graph.to_dict(),
        vector_store=vector_store,
        top_nodes_per_entity=8,
        node_score_threshold=0.3,
        top_seed_nodes=20,
        top_hyperedges=6,
        max_expanded_hyperedges=16,
        max_expanded_nodes=24,
    )


def _retrieval_query_text(text: str) -> str:
    return text[:4000]


def _make_vector_store(
    *,
    document_id: str,
    output_root: Path,
    embedding_model: str,
) -> Any:
    store = NanoVectorStore.create_for_document(
        document_id=document_id,
        artifact_dir=output_root / "vdb",
        embedding_model=embedding_model,
    )
    store.reset_document()
    return store


def _node_dict(node: HyperGraphNode) -> Dict[str, Any]:
    return {
        "id": node.id,
        "name": node.name,
        "aliases": node.aliases,
        "description": node.description,
        "pages": node.pages,
        "score": node.score,
    }


def _edge_dict(edge: HyperEdge) -> Dict[str, Any]:
    return {
        "id": edge.id,
        "type": edge.type,
        "description": edge.description,
        "nodes": edge.nodes,
        "pages": edge.pages,
        "score": edge.score,
    }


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
    name: str,
    aliases: List[str],
) -> HyperGraphNode | None:
    for key in _node_keys([name, *aliases]):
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
    for key in _node_keys([node.name, *node.aliases]):
        node_index.setdefault(key, node.id)


def _node_keys(names: List[str]) -> Set[str]:
    keys = set()
    for name in names:
        for surface in _canonical_surfaces(name):
            keys.add(surface)
    return keys


def _canonical_surfaces(value: str) -> Set[str]:
    compact = re.sub(r"[^a-zA-Z0-9]+", "", value).lower()
    if not compact:
        return set()
    return {compact}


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


def _write_raw_extraction_error(
    output_dir: Path,
    page: PageText,
    error: Exception,
) -> Path:
    path = output_dir / f"{page.id}.error.json"
    payload = {
        "page_id": page.id,
        "page_number": page.page_number,
        "source_text_path": str(page.text_path),
        "status": "error",
        "error_type": type(error).__name__,
        "error": str(error),
    }
    if hasattr(error, "to_dict"):
        payload["llm_error"] = error.to_dict()  # type: ignore[attr-defined]
    _write_json(payload, path)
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
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score > 1.0:
        score = score / 10.0 if score <= 10.0 else score / 100.0
    return max(0.0, min(score, 1.0))
