"""HyperGraphRAG-style retrieval over a vector DB plus JSON HyperGraph."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from src.tools.graph_store import HyperGraph
from src.tools.embedding import (
    MANIFEST_NAME,
    NanoVectorStore,
    default_manifest_path,
)

DEFAULT_TOP_NODES_PER_ENTITY = 8
DEFAULT_FULL_QUERY_NODE_TOP_K = 5
DEFAULT_NODE_SCORE_THRESHOLD = 0.3
DEFAULT_TOP_HYPEREDGES = 8
DEFAULT_MAX_EXPANDED_HYPEREDGES = 40
DEFAULT_MAX_EXPANDED_NODES = 80
SPACY_MODEL = "en_core_web_sm"
_SPACY_NLP = None

STOPWORDS = {
    # Articles & prepositions
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "before",
    "by",
    "during",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "through",
    "to",
    "using",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
    "without",
    # Pronouns — universally non-informative as query entities
    "i",
    "me",
    "my",
    "mine",
    "myself",
    "we",
    "us",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "it",
    "its",
    "itself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "this",
    "that",
    "these",
    "those",
    # General-purpose verbs too vague to retrieve on
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "can",
    "could",
    "will",
    "would",
    "should",
    "may",
    "might",
    "shall",
    "was",
    "were",
    "been",
    "being",
}


def retrieve(
    *,
    query: str,
    graph_path: str | Path | None = None,
    graph: Mapping[str, Any] | None = None,
    vector_store: Any | None = None,
    vdb_manifest_path: str | Path | None = None,
    top_nodes_per_entity: int = DEFAULT_TOP_NODES_PER_ENTITY,
    full_query_node_top_k: int = DEFAULT_FULL_QUERY_NODE_TOP_K,
    node_score_threshold: float = DEFAULT_NODE_SCORE_THRESHOLD,
    top_hyperedges: int = DEFAULT_TOP_HYPEREDGES,
    max_expanded_hyperedges: int = DEFAULT_MAX_EXPANDED_HYPEREDGES,
    max_expanded_nodes: int = DEFAULT_MAX_EXPANDED_NODES,
) -> Dict[str, Any]:
    """Retrieve graph context by vector-searching IDs, then expanding JSON graph.

    Public output is intentionally compact:
        {"nodes": [...], "hyperedges": [...]}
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
            actual_vdb_manifest_path = _default_vdb_manifest_path(
                graph_path,
                hypergraph.document_id,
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

    query_entities = extract_query_entities(query)
    node_queries = _node_search_queries(
        query=query,
        query_entities=query_entities,
        full_query_limit=full_query_node_top_k,
        entity_limit=top_nodes_per_entity,
    )
    if node_queries:
        node_hits, _node_diag = vector_store.search_nodes(
            [item["text"] for item in node_queries],
            limit=max(item["limit"] for item in node_queries),
        )
    else:
        node_hits, _node_diag = {}, {"backend": "nano", "query_count": 0}
    hyperedge_hits, _hyperedge_diag = vector_store.search_hyperedges(
        query,
        limit=top_hyperedges,
    )

    seed_nodes = _seed_nodes(
        node_queries=node_queries,
        hypergraph=hypergraph,
        node_hits=node_hits,
        node_score_threshold=node_score_threshold,
    )
    direct_hyperedges = _direct_hyperedges(
        query=query,
        hypergraph=hypergraph,
        hyperedge_hits=hyperedge_hits,
    )
    expanded_hyperedges = _expand_hyperedges_from_nodes(
        seed_nodes=seed_nodes,
        hypergraph=hypergraph,
    )[:max_expanded_hyperedges]
    expanded_nodes = _expand_nodes_from_hyperedges(
        direct_hyperedges=direct_hyperedges,
        hypergraph=hypergraph,
    )[:max_expanded_nodes]
    fused_hyperedges = _fuse_hyperedges(direct_hyperedges, expanded_hyperedges)
    fused_nodes = _fuse_nodes(seed_nodes, expanded_nodes)
    return {
        "nodes": fused_nodes,
        "hyperedges": fused_hyperedges,
    }


def extract_query_entities(query: str) -> List[Dict[str, Any]]:
    """Extract query entities with SpaCy noun phrases, without an LLM."""

    text = _clean(query)
    if not text:
        return []

    candidates: Dict[str, Dict[str, Any]] = {}
    doc = _spacy_nlp()(text)
    for chunk in doc.noun_chunks:
        entity = _clean(chunk.text)
        if _valid_query_entity(entity):
            _add_query_entity(
                candidates,
                entity,
                "noun_phrase",
                _query_entity_score(entity, 3.0),
            )

    ranked = sorted(
        candidates.values(),
        key=lambda item: (item["score"], len(item["entity"]), item["entity"]),
        reverse=True,
    )
    return [
        {
            "entity": item["entity"],
            "keyword": item["entity"],
            "source": item["source"],
            "score": round(float(item["score"]), 4),
        }
        for item in ranked
    ]


def extract_keywords(query: str) -> List[Dict[str, Any]]:
    """Backward-compatible alias for query entity extraction."""

    return extract_query_entities(query)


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


def _node_search_queries(
    *,
    query: str,
    query_entities: Sequence[Mapping[str, Any]],
    full_query_limit: int,
    entity_limit: int,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    full_query = _clean(query)
    if full_query:
        output.append(
            {
                "text": full_query,
                "source": "full_query_node_vector_search",
                "score": 1.0,
                "limit": full_query_limit,
            }
        )
    for item in query_entities:
        entity = _clean(str(item.get("entity") or item.get("keyword") or ""))
        if not entity:
            continue
        output.append(
            {
                "text": entity,
                "source": "noun_phrase_node_vector_search",
                "score": float(item.get("score", 1.0)),
                "limit": entity_limit,
            }
        )
    return _unique_node_queries(output)


def _unique_node_queries(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for item in items:
        key = str(item["text"]).lower()
        current = acc.get(key)
        if current is None:
            acc[key] = dict(item)
            continue
        current["score"] = max(float(current["score"]), float(item["score"]))
        current["limit"] = max(int(current["limit"]), int(item["limit"]))
        sources = set(str(current["source"]).split("+"))
        sources.add(str(item["source"]))
        current["source"] = "+".join(sorted(sources))
    return list(acc.values())


def _default_vdb_manifest_path(graph_path: Path, document_id: str) -> Path:
    local_path = default_manifest_path(graph_path)
    if local_path.exists():
        return local_path
    hypergraph_path = Path("data/hypergraphs") / document_id / "vdb" / MANIFEST_NAME
    if hypergraph_path.exists():
        return hypergraph_path
    return local_path


def _seed_nodes(
    *,
    node_queries: Sequence[Mapping[str, Any]],
    hypergraph: HyperGraph,
    node_hits: Mapping[str, Sequence[Mapping[str, Any]]],
    node_score_threshold: float,
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for item in node_queries:
        query_text = item["text"]
        for hit in node_hits.get(query_text, [])[: int(item["limit"])]:
            score = float(hit.get("score", 0.0))
            if score < node_score_threshold:
                continue
            node_id = str(hit["record_id"])
            node = hypergraph.node(node_id)
            if node is None:
                continue
            entry = acc.setdefault(
                node_id,
                {
                    "node_id": node_id,
                    "score": 0.0,
                    "matched_query_entities": [],
                    "retrieval_sources": set(),
                },
            )
            entry["score"] += score * max(float(item.get("score", 1.0)), 1.0)
            entry["retrieval_sources"].add(str(item["source"]))
            entry["matched_query_entities"].append(
                {
                    "query_text": query_text,
                    "source": item["source"],
                    "score": round(score, 6),
                    "matched_record_text": hit.get("text", ""),
                }
            )

    ranked_nodes = sorted(
        acc.values(),
        key=lambda entry: (entry["score"], entry["node_id"]),
        reverse=True,
    )
    return [
        _node_payload(entry, hypergraph.node(entry["node_id"]))
        for entry in ranked_nodes
    ]


def _direct_hyperedges(
    *,
    query: str,
    hypergraph: HyperGraph,
    hyperedge_hits: Mapping[str, Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    output = []
    for hit in hyperedge_hits.get(query, []):
        edge_id = str(hit["record_id"])
        edge = hypergraph.hyperedge(edge_id)
        if edge is None:
            continue
        output.append(
            _hyperedge_payload(
                edge=edge,
                hypergraph=hypergraph,
                score=float(hit.get("score", 0.0)),
                sources=["direct_hyperedge_vector_search"],
            )
        )
    return output


def _expand_hyperedges_from_nodes(
    *,
    seed_nodes: Sequence[Mapping[str, Any]],
    hypergraph: HyperGraph,
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for seed in seed_nodes:
        node_id = seed["node_id"]
        for edge in hypergraph.hyperedges_for_node(node_id):
            entry = acc.setdefault(
                edge["id"],
                _hyperedge_payload(
                    edge=edge,
                    hypergraph=hypergraph,
                    score=0.0,
                    sources=["expanded_from_seed_node"],
                ),
            )
            entry["retrieval_score"] += float(seed["retrieval_score"]) * 0.5
            entry.setdefault("seed_node_ids", []).append(node_id)
    return sorted(
        acc.values(),
        key=lambda item: (item["retrieval_score"], item["hyperedge_id"]),
        reverse=True,
    )


def _expand_nodes_from_hyperedges(
    *,
    direct_hyperedges: Sequence[Mapping[str, Any]],
    hypergraph: HyperGraph,
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for edge in direct_hyperedges:
        for node in edge.get("nodes", []):
            node_id = node["node_id"]
            source = acc.setdefault(
                node_id,
                {
                    "node_id": node_id,
                    "score": 0.0,
                    "matched_keywords": [],
                    "retrieval_sources": set(),
                    "supporting_hyperedge_ids": [],
                },
            )
            source["score"] += float(edge["retrieval_score"]) * 0.5
            source["retrieval_sources"].add("expanded_from_direct_hyperedge")
            source["supporting_hyperedge_ids"].append(edge["hyperedge_id"])
    return [
        _node_payload(entry, hypergraph.node(entry["node_id"]))
        for entry in sorted(
            acc.values(),
            key=lambda item: (item["score"], item["node_id"]),
            reverse=True,
        )
        if hypergraph.node(entry["node_id"]) is not None
    ]


def _fuse_hyperedges(
    direct_hyperedges: Sequence[Mapping[str, Any]],
    expanded_hyperedges: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for source_items in [direct_hyperedges, expanded_hyperedges]:
        for item in source_items:
            edge_id = item["hyperedge_id"]
            entry = acc.setdefault(edge_id, dict(item))
            if entry is not item:
                entry["retrieval_score"] = max(
                    float(entry["retrieval_score"]), float(item["retrieval_score"])
                )
                entry["retrieval_sources"] = sorted(
                    set(entry.get("retrieval_sources", []))
                    | set(item.get("retrieval_sources", []))
                )
                entry["seed_node_ids"] = _unique(
                    [*entry.get("seed_node_ids", []), *item.get("seed_node_ids", [])]
                )
    return sorted(
        acc.values(),
        key=lambda item: (item["retrieval_score"], item["hyperedge_id"]),
        reverse=True,
    )


def _fuse_nodes(
    seed_nodes: Sequence[Mapping[str, Any]],
    expanded_nodes: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, Any]] = {}
    for source_items in [seed_nodes, expanded_nodes]:
        for item in source_items:
            node_id = item["node_id"]
            entry = acc.setdefault(node_id, dict(item))
            if entry is not item:
                entry["retrieval_score"] = max(
                    float(entry["retrieval_score"]), float(item["retrieval_score"])
                )
                entry["retrieval_sources"] = sorted(
                    set(entry.get("retrieval_sources", []))
                    | set(item.get("retrieval_sources", []))
                )
                entry["supporting_hyperedge_ids"] = _unique(
                    [
                        *entry.get("supporting_hyperedge_ids", []),
                        *item.get("supporting_hyperedge_ids", []),
                    ]
                )
    return sorted(
        acc.values(),
        key=lambda item: (item["retrieval_score"], item["node_id"]),
        reverse=True,
    )


def _node_payload(entry: Mapping[str, Any], node: Mapping[str, Any] | None) -> Dict[str, Any]:
    if node is None:
        node = {"id": entry["node_id"]}
    matched_query_entities = entry.get("matched_query_entities", [])[:8]
    return {
        "node_id": entry["node_id"],
        "name": node.get("name", ""),
        "aliases": node.get("aliases", []),
        "description": node.get("description", ""),
        "pages": node.get("pages", []),
        "source_pages": node.get("source_pages", []),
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
        "source_pages": edge.get("source_pages", []),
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
        "aliases": node.get("aliases", []),
        "description": node.get("description", ""),
    }


def _edge_evidence_ids(edge: Mapping[str, Any]) -> List[str]:
    ids: List[str] = []
    for key in [
        "evidence_block_ids",
        "linked_evidence_block_ids",
        "supporting_evidence_block_ids",
        "visual_evidence_block_ids",
    ]:
        value = edge.get(key)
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


def _spacy_nlp() -> Any:
    global _SPACY_NLP
    if _SPACY_NLP is None:
        import spacy

        _SPACY_NLP = spacy.load(SPACY_MODEL)
    return _SPACY_NLP


def _add_query_entity(
    candidates: Dict[str, Dict[str, Any]],
    entity: str,
    source: str,
    score: float,
) -> None:
    cleaned = _clean(entity.strip(" ,;:()[]{}"))
    if not cleaned:
        return
    key = cleaned.lower()
    current = candidates.get(key)
    if current is None or score > current["score"]:
        candidates[key] = {"entity": cleaned, "source": source, "score": score}


def _valid_query_entity(entity: str) -> bool:
    tokens = [token for token in entity.split() if token]
    if not tokens:
        return False
    lowered = [token.lower() for token in tokens]
    if all(token in STOPWORDS for token in lowered):
        return False
    if len(tokens) == 1 and len(tokens[0]) < 2:
        return False
    return True


def _query_entity_score(entity: str, base: float) -> float:
    token_count = len([token for token in entity.split() if token])
    return base + min(float(token_count), 4.0) * 0.25


def _empty_result() -> Dict[str, Any]:
    return {"nodes": [], "hyperedges": []}


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _unique(values: Sequence[Any]) -> List[Any]:
    seen = set()
    output = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _read_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
