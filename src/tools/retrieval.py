"""HyperGraphRAG-style retrieval over a vector DB plus JSON HyperGraph.

Active retrieval policy:
  query entity/keyword extraction (LLM)
  → entity vector search (kV = 60)
  → hyperedge vector search (kH = 60)
  → expand hyperedges from retrieved entities (τV = 50)
  → expand entities from retrieved hyperedges (τV = 50)
  → fuse retrieved n-ary relational facts
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from src.construction.hypergraph.prompts import (
    COMPLETION_DELIMITER,
    RECORD_DELIMITER,
    TUPLE_DELIMITER,
    build_extraction_prompt,
)
from src.tools.embedding import (
    MANIFEST_NAME,
    NanoVectorStore,
    default_manifest_path,
    usable_vdb_manifest,
)
from src.tools.graph_store import HyperGraph
from src.tools.llm import call_llm_text, supports_temperature_zero

# ---------------------------------------------------------------------------
# HyperGraphRAG paper retrieval hyperparameters
# Entity retrieval: kV = 60 (VDB top-k), τV = 50 (used after expansion)
# Hyperedge retrieval: kH = 60 (VDB top-k), τH = 5 (direct search results)
# ---------------------------------------------------------------------------
DEFAULT_TOP_NODES_PER_ENTITY = 60       # kV: entity VDB search top-k
DEFAULT_NODE_SCORE_THRESHOLD = 0.0      # No score filtering; rank-based τV instead
DEFAULT_TOP_HYPEREDGES = 60             # kH: hyperedge VDB search top-k
DEFAULT_MAX_EXPANDED_HYPEREDGES = 50    # τV: expanded hyperedges from seed entities
DEFAULT_MAX_EXPANDED_NODES = 50         # τV: expanded nodes from seed hyperedges


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════


def retrieve(
    *,
    query: str,
    graph_path: str | Path | None = None,
    graph: Mapping[str, Any] | None = None,
    vector_store: Any | None = None,
    vdb_manifest_path: str | Path | None = None,
    top_nodes_per_entity: int = DEFAULT_TOP_NODES_PER_ENTITY,
    node_score_threshold: float = DEFAULT_NODE_SCORE_THRESHOLD,
    top_hyperedges: int = DEFAULT_TOP_HYPEREDGES,
    max_expanded_hyperedges: int = DEFAULT_MAX_EXPANDED_HYPEREDGES,
    max_expanded_nodes: int = DEFAULT_MAX_EXPANDED_NODES,
    query_extraction_model: str | None = None,
) -> Dict[str, Any]:
    """Retrieve graph context with the HyperGraphRAG retrieval strategy.

    Public output is intentionally compact:
        {"hyperedges": [...]}

    The active policy follows the paper/repo pipeline:
      query entity extraction
      -> entity vector search and hyperedge vector search
      -> expand hyperedges from retrieved entities
      -> expand entities from retrieved hyperedges
      -> fuse retrieved n-ary relational facts.
    """

    graph_data = None
    if graph is None:
        if graph_path is None:
            return _empty_result()
        graph_path = Path(graph_path)
        if not graph_path.exists():
            return _empty_result()
        graph_data = _read_json(graph_path)
    else:
        graph_data = dict(graph)

    hypergraph = HyperGraph(graph_data)
    actual_vdb_manifest_path = Path(vdb_manifest_path) if vdb_manifest_path else None
    if vector_store is None:
        if actual_vdb_manifest_path is None and graph_path is not None:
            actual_vdb_manifest_path = default_manifest_path(graph_path)
        if actual_vdb_manifest_path is not None and not usable_vdb_manifest(
            actual_vdb_manifest_path,
            graph_data,
        ):
            raise FileNotFoundError(
                "Retrieval requires an existing VDB manifest that matches the graph. "
                f"Checked: {actual_vdb_manifest_path}"
            )
        vector_store = _load_vector_store(
            graph_path=Path(graph_path) if graph_path is not None else None,
            vdb_manifest_path=actual_vdb_manifest_path,
        )
    elif actual_vdb_manifest_path is None and hasattr(vector_store, "artifact_dir"):
        actual_vdb_manifest_path = Path(vector_store.artifact_dir) / MANIFEST_NAME
    if hypergraph.document_id != vector_store.document_id:
        raise ValueError(
            "Document mismatch between graph and vector DB: "
            f"graph={hypergraph.document_id}, vdb={vector_store.document_id}"
        )

    query_extraction = _extract_query_terms_hgrag(
        query=query,
        model=query_extraction_model,
    )
    ranked_hyperedges, ranked_nodes = _retrieve_hypergraphrag(
        query=query,
        query_extraction=query_extraction,
        hypergraph=hypergraph,
        vector_store=vector_store,
        top_nodes_per_entity=top_nodes_per_entity,
        node_score_threshold=node_score_threshold,
        top_hyperedges=top_hyperedges,
        max_expanded_hyperedges=max_expanded_hyperedges,
        max_expanded_nodes=max_expanded_nodes,
    )
    return {
        "hyperedges": ranked_hyperedges,
        "nodes": ranked_nodes,
        "query_extraction": query_extraction,
        "retrieval_policy": "hypergraphrag_entity_vector_expand",
    }


# ═══════════════════════════════════════════════════════════════════════════
# Query entity/keyword extraction (LLM)
# ═══════════════════════════════════════════════════════════════════════════


def _extract_query_terms_hgrag(
    *,
    query: str,
    model: str | None,
) -> Dict[str, Any]:
    """Extract low-level and high-level keywords from the query via LLM."""
    if model is None:
        return _extract_query_terms_fallback(query)
    try:
        answer = _extract_query_terms_with_llm(query=query, model=model)
        parsed = _parse_query_extraction_records(answer)
        if parsed.get("low_level_keywords") or parsed.get("high_level_keywords"):
            return parsed
        return _extract_query_terms_fallback(query)
    except Exception:
        return _extract_query_terms_fallback(query)


def _extract_query_terms_with_llm(*, query: str, model: str) -> str:
    prompt = build_extraction_prompt(
        input_text=query,
        entity_types=["CONCEPT", "METHOD", "METRIC", "DATASET", "TOOL"],
    )
    temperature_kwargs = {"temperature": 0} if supports_temperature_zero(model) else {}
    return call_llm_text(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            **temperature_kwargs,
        },
        stage="query_extraction",
        context={"query": query, "model": model},
    )


def _parse_query_extraction_records(answer: str) -> Dict[str, Any]:
    records = _split_query_records(answer)
    low: list[str] = []
    high: list[str] = []
    for record in records:
        fields = _record_fields(record)
        if not fields:
            continue
        record_type = fields[0].strip().strip("\"'").casefold()
        if record_type == "entity" and len(fields) >= 2:
            keyword = fields[1].strip().strip("\"'")
            if keyword:
                low.append(keyword.upper())
        elif record_type == "hyper-relation" and len(fields) >= 2:
            keyword = fields[1].strip().strip("\"'")
            if keyword:
                high.append(f"<hyperedge>{keyword}")
        elif record_type == "low_level_keywords" and len(fields) >= 2:
            low.extend(
                keyword.strip().strip("\"'")
                for keyword in fields[1].split(",")
                if keyword.strip().strip("\"'")
            )
        elif record_type == "high_level_keywords" and len(fields) >= 2:
            high.extend(
                keyword.strip().strip("\"'")
                for keyword in fields[1].split(",")
                if keyword.strip().strip("\"'")
            )
    return {"low_level_keywords": low, "high_level_keywords": high}


def _split_query_records(answer: str) -> list[str]:
    clean_answer = answer.split(COMPLETION_DELIMITER, 1)[0]
    parts = re.split(rf"\s*(?:\*\*)?{re.escape(RECORD_DELIMITER)}(?:\*\*)?\s*", clean_answer)
    records = [part.strip() for part in parts if part.strip()]
    if len(records) > 1:
        return records
    return re.findall(r"\([^()]*\)", clean_answer)


def _record_fields(record: str) -> list[str]:
    text = record.strip().strip(",")
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    fields = [field.strip().strip("\"'") for field in text.split(TUPLE_DELIMITER)]
    return [field for field in fields if field]


def _extract_query_terms_fallback(query: str) -> Dict[str, Any]:
    """Regex-based fallback when no LLM is available."""
    entities = _regex_query_entities(query)
    return {
        "low_level_keywords": entities,
        "high_level_keywords": [query],
    }


def _regex_query_entities(query: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s-]", " ", query)
    tokens = [
        token.strip() for token in cleaned.split() if len(token.strip()) >= 2
    ]
    return tokens[:10]


# ═══════════════════════════════════════════════════════════════════════════
# Core HyperGraphRAG retrieval
# ═══════════════════════════════════════════════════════════════════════════


def _retrieve_hypergraphrag(
    *,
    query: str,
    query_extraction: Mapping[str, Any],
    hypergraph: HyperGraph,
    vector_store: Any,
    top_nodes_per_entity: int,
    node_score_threshold: float,
    top_hyperedges: int,
    max_expanded_hyperedges: int,
    max_expanded_nodes: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    low_keywords = [
        str(item).strip()
        for item in query_extraction.get("low_level_keywords", []) or []
        if str(item).strip()
    ]
    high_keywords = [
        str(item).strip()
        for item in query_extraction.get("high_level_keywords", []) or []
        if str(item).strip()
    ]
    if not low_keywords and not high_keywords:
        low_keywords = [query]
        high_keywords = [f"<hyperedge>{query}"]

    seed_nodes = _entity_vector_search(
        keywords=low_keywords or [query],
        hypergraph=hypergraph,
        vector_store=vector_store,
        top_k=top_nodes_per_entity,
        score_threshold=node_score_threshold,
    )
    direct_hyperedges = _hyperedge_vector_search(
        keywords=high_keywords or [f"<hyperedge>{query}"],
        hypergraph=hypergraph,
        vector_store=vector_store,
        top_k=top_hyperedges,
    )
    expanded_hyperedges = _expand_hyperedges_from_entities_hgrag(
        seed_nodes=seed_nodes,
        hypergraph=hypergraph,
        limit=max_expanded_hyperedges,
    )
    expanded_nodes = _expand_entities_from_hyperedges_hgrag(
        hyperedges=direct_hyperedges,
        hypergraph=hypergraph,
        limit=max_expanded_nodes,
    )
    fused_hyperedges = _fuse_hyperedges(direct_hyperedges, expanded_hyperedges)
    fused_nodes = _fuse_nodes(seed_nodes, expanded_nodes)
    for edge in fused_hyperedges:
        edge["retrieval_details"] = {
            "policy": "hypergraphrag_entity_vector_expand",
            "query_low_level_keywords": low_keywords,
            "query_high_level_keywords": high_keywords,
        }
    return fused_hyperedges[: max(top_hyperedges, max_expanded_hyperedges)], fused_nodes[
        :max_expanded_nodes
    ]


# ═══════════════════════════════════════════════════════════════════════════
# Vector search
# ═══════════════════════════════════════════════════════════════════════════


def _entity_vector_search(
    *,
    keywords: Sequence[str],
    hypergraph: HyperGraph,
    vector_store: Any,
    top_k: int,
    score_threshold: float,
) -> List[Dict[str, Any]]:
    query_text = ", ".join(_clean(keyword) for keyword in keywords if _clean(keyword))
    if not query_text:
        return []
    hits_by_query, _diag = vector_store.search_nodes([query_text], limit=top_k)
    seed_nodes: list[dict[str, Any]] = []
    for rank, hit in enumerate(hits_by_query.get(query_text, []), start=1):
        score = float(hit.get("score", 0.0))
        if score < score_threshold:
            continue
        node_id = str(hit.get("record_id", ""))
        node = hypergraph.node(node_id)
        if node is None:
            continue
        seed_nodes.append(
            _node_payload(
                {
                    "node_id": node_id,
                    "score": score,
                    "retrieval_sources": {"entity_vector_search"},
                    "matched_query_entities": [
                        {
                            "query_text": query_text,
                            "source": "query_entity_extraction",
                            "rank": rank,
                            "score": round(score, 6),
                            "matched_record_text": hit.get("text", ""),
                        }
                    ],
                },
                node,
            )
        )
    return seed_nodes


def _hyperedge_vector_search(
    *,
    keywords: Sequence[str],
    hypergraph: HyperGraph,
    vector_store: Any,
    top_k: int,
) -> List[Dict[str, Any]]:
    query_text = ", ".join(_clean(keyword) for keyword in keywords if _clean(keyword))
    if not query_text:
        return []
    hits_by_query, _diag = vector_store.search_hyperedges(query_text, limit=top_k)
    direct: list[dict[str, Any]] = []
    for rank, hit in enumerate(hits_by_query.get(query_text, []), start=1):
        edge_id = str(hit.get("record_id", ""))
        edge = hypergraph.hyperedge(edge_id)
        if edge is None:
            continue
        payload = _hyperedge_payload(
            edge=edge,
            hypergraph=hypergraph,
            score=float(hit.get("score", 0.0)),
            sources=["hyperedge_vector_search"],
        )
        payload["vector_rank"] = rank
        payload["matched_hyperedge_query"] = query_text
        direct.append(payload)
    return direct


# ═══════════════════════════════════════════════════════════════════════════
# Expansion
# ═══════════════════════════════════════════════════════════════════════════


def _expand_hyperedges_from_entities_hgrag(
    *,
    seed_nodes: Sequence[Mapping[str, Any]],
    hypergraph: HyperGraph,
    limit: int,
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for seed in seed_nodes:
        node_id = str(seed["node_id"])
        seed_score = float(seed.get("retrieval_score", 0.0))
        for edge in hypergraph.hyperedges_for_node(node_id):
            entry = acc.setdefault(
                edge["id"],
                _hyperedge_payload(
                    edge=edge,
                    hypergraph=hypergraph,
                    score=0.0,
                    sources=["expanded_from_retrieved_entity"],
                ),
            )
            entry["retrieval_score"] += seed_score
            entry["seed_node_ids"] = _unique([*entry.get("seed_node_ids", []), node_id])
            entry["retrieval_sources"] = _unique(
                [*entry.get("retrieval_sources", []), "expanded_from_retrieved_entity"]
            )
    ranked = sorted(
        acc.values(),
        key=lambda item: (
            float(item.get("retrieval_score", 0.0)),
            len(item.get("seed_node_ids", [])),
            str(item.get("hyperedge_id", "")),
        ),
        reverse=True,
    )
    return ranked[:limit]


def _expand_entities_from_hyperedges_hgrag(
    *,
    hyperedges: Sequence[Mapping[str, Any]],
    hypergraph: HyperGraph,
    limit: int,
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for edge in hyperedges:
        edge_id = str(edge["hyperedge_id"])
        edge_score = float(edge.get("retrieval_score", 0.0))
        for node in hypergraph.nodes_for_hyperedge(edge_id):
            node_id = str(node["id"])
            entry = acc.setdefault(
                node_id,
                {
                    "node_id": node_id,
                    "score": 0.0,
                    "retrieval_sources": set(),
                    "matched_query_entities": [],
                    "supporting_hyperedge_ids": [],
                },
            )
            entry["score"] += edge_score
            entry["retrieval_sources"].add("expanded_from_retrieved_hyperedge")
            entry["supporting_hyperedge_ids"].append(edge_id)
    ranked = [
        _node_payload(entry, hypergraph.node(entry["node_id"]))
        for entry in sorted(
            acc.values(),
            key=lambda item: (float(item["score"]), str(item["node_id"])),
            reverse=True,
        )
    ]
    return ranked[:limit]


# ═══════════════════════════════════════════════════════════════════════════
# Fusion
# ═══════════════════════════════════════════════════════════════════════════


def _fuse_hyperedges(
    *groups: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for group in groups:
        for edge in group:
            edge_id = str(edge["hyperedge_id"])
            existing = acc.get(edge_id)
            if existing is None:
                acc[edge_id] = dict(edge)
                continue
            existing["retrieval_score"] = max(
                float(existing.get("retrieval_score", 0.0)),
                float(edge.get("retrieval_score", 0.0)),
            )
            existing["retrieval_sources"] = _unique(
                [*existing.get("retrieval_sources", []), *edge.get("retrieval_sources", [])]
            )
            existing["seed_node_ids"] = _unique(
                [*existing.get("seed_node_ids", []), *edge.get("seed_node_ids", [])]
            )
    ranked = sorted(
        acc.values(),
        key=lambda item: (
            float(item.get("retrieval_score", 0.0)),
            len(item.get("seed_node_ids", [])),
            str(item.get("hyperedge_id", "")),
        ),
        reverse=True,
    )
    return ranked


def _fuse_nodes(
    *groups: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for group in groups:
        for node in group:
            node_id = str(node["node_id"])
            existing = acc.get(node_id)
            if existing is None:
                acc[node_id] = dict(node)
                continue
            existing["retrieval_score"] = max(
                float(existing.get("retrieval_score", 0.0)),
                float(node.get("retrieval_score", 0.0)),
            )
            existing["retrieval_sources"] = _unique(
                [*existing.get("retrieval_sources", []), *node.get("retrieval_sources", [])]
            )
            existing["matched_query_entities"] = _unique(
                [
                    *existing.get("matched_query_entities", []),
                    *node.get("matched_query_entities", []),
                ]
            )[:8]
    ranked = sorted(
        acc.values(),
        key=lambda item: (
            float(item.get("retrieval_score", 0.0)),
            str(item.get("node_id", "")),
        ),
        reverse=True,
    )
    return ranked


# ═══════════════════════════════════════════════════════════════════════════
# VDB helpers
# ═══════════════════════════════════════════════════════════════════════════


def _load_vector_store(
    *,
    graph_path: Path | None,
    vdb_manifest_path: Path | None,
) -> Any:
    if vdb_manifest_path is None:
        if graph_path is None:
            raise ValueError("vdb_manifest_path is required when graph_path is not provided.")
        vdb_manifest_path = default_manifest_path(graph_path)
    return NanoVectorStore.from_manifest(vdb_manifest_path)


# ═══════════════════════════════════════════════════════════════════════════
# Payload builders
# ═══════════════════════════════════════════════════════════════════════════


def _node_payload(entry: Mapping[str, Any], node: Mapping[str, Any] | None) -> Dict[str, Any]:
    if node is None:
        node = {"id": entry["node_id"]}
    matched_query_entities = entry.get("matched_query_entities", [])[:8]
    return {
        "node_id": entry["node_id"],
        "name": node.get("name", ""),
        "description": node.get("description", ""),
        "retrieval_score": round(float(entry["score"]), 6),
        "retrieval_sources": sorted(entry.get("retrieval_sources", [])),
        "matched_query_entities": matched_query_entities,
        "matched_keywords": matched_query_entities,
        "supporting_hyperedge_ids": _unique(entry.get("supporting_hyperedge_ids", []))[:12],
    }


def _hyperedge_payload(
    *,
    edge: Mapping[str, Any],
    hypergraph: HyperGraph,
    score: float,
    sources: Sequence[str],
) -> Dict[str, Any]:
    return {
        "citation_id": f"H:{edge['id']}",
        "hyperedge_id": edge["id"],
        "type": edge.get("type", ""),
        "description": edge.get("description", ""),
        "pages": edge.get("pages", []),
        "source": edge.get("source", []),
        "retrieval_score": round(float(score), 6),
        "retrieval_sources": list(sources),
        "nodes": [
            _brief_node(node)
            for node in hypergraph.nodes_for_hyperedge(edge["id"])
        ],
        "evidence_claims": edge.get("evidence_claims", []),
        "linked_evidence_block_ids": _edge_evidence_ids(edge),
        "selected_evidence_block_ids": [],
    }


def _brief_node(node: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "node_id": node["id"],
        "name": node.get("name", ""),
        "entity_type": node.get("entity_type", node.get("type", "")),
        "description": node.get("description", ""),
    }


def _edge_evidence_ids(edge: Mapping[str, Any]) -> List[str]:
    ids: List[str] = []
    for key in [
        "evidence_id",
        "evidence_block_ids",
        "linked_evidence_block_ids",
        "supporting_evidence_block_ids",
        "visual_evidence_block_ids",
    ]:
        value = edge.get(key)
        if isinstance(value, str) and value.startswith("eb_"):
            ids.append(value)
        if isinstance(value, list):
            ids.extend(str(item) for item in value if str(item).startswith("eb_"))
    for claim in edge.get("evidence_claims", []) or []:
        if not isinstance(claim, Mapping):
            continue
        for key in ["evidence_block_id", "evidence_id", "id"]:
            value = claim.get(key)
            if isinstance(value, str) and value.startswith("eb_"):
                ids.append(value)
    return _unique(ids)


# ═══════════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════════


def _empty_result() -> Dict[str, Any]:
    return {"hyperedges": []}


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _unique(values: Sequence[Any]) -> List[Any]:
    seen = set()
    output = []
    for value in values:
        key = _dedupe_key(value)
        if key in seen:
            continue
        seen.add(key)
        output.append(value)
    return output


def _dedupe_key(value: Any) -> str:
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return str(value)


def _read_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
