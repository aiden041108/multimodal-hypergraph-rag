"""HyperGraphRAG-style retrieval over a vector DB plus JSON HyperGraph."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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
DEFAULT_TOP_EVIDENCE = 10
DEFAULT_EVIDENCE_SCORE_THRESHOLD = 0.35
DEFAULT_MAX_EVIDENCE = 30
DEFAULT_MAX_EXPANDED_HYPEREDGES = 40
DEFAULT_MAX_EXPANDED_NODES = 80
DEFAULT_DENSE_EMBED_BATCH_SIZE = 8
DEFAULT_DENSE_MAX_SEQ_LENGTH = 512
SPACY_MODEL = "en_core_web_sm"
_SPACY_NLP = None

STOPWORDS = {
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
}


def retrieve(
    *,
    query: str,
    graph_path: str | Path | None = None,
    graph: Mapping[str, Any] | None = None,
    vector_store: Any | None = None,
    vdb_manifest_path: str | Path | None = None,
    evidence_path: str | Path | None = None,
    top_nodes_per_entity: int = DEFAULT_TOP_NODES_PER_ENTITY,
    full_query_node_top_k: int = DEFAULT_FULL_QUERY_NODE_TOP_K,
    node_score_threshold: float = DEFAULT_NODE_SCORE_THRESHOLD,
    top_hyperedges: int = DEFAULT_TOP_HYPEREDGES,
    top_evidence: int = DEFAULT_TOP_EVIDENCE,
    evidence_score_threshold: float = DEFAULT_EVIDENCE_SCORE_THRESHOLD,
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
    max_expanded_hyperedges: int = DEFAULT_MAX_EXPANDED_HYPEREDGES,
    max_expanded_nodes: int = DEFAULT_MAX_EXPANDED_NODES,
    cache_dir: str | Path = "outputs/rag_index",
) -> Dict[str, Any]:
    """Retrieve graph context by vector-searching IDs, then expanding JSON graph."""

    graph_data = None
    if graph is None:
        if graph_path is None:
            return _empty_result(query, graph_path, evidence_path, "missing_graph_source")
        graph_path = Path(graph_path)
        if not graph_path.exists():
            return _empty_result(query, graph_path, evidence_path, "graph_path_not_found")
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
        node_hits, node_diag = vector_store.search_nodes(
            [item["text"] for item in node_queries],
            limit=max(item["limit"] for item in node_queries),
        )
    else:
        node_hits, node_diag = {}, {"backend": "nano", "query_count": 0}
    hyperedge_hits, hyperedge_diag = vector_store.search_hyperedges(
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
    nary_facts = _nary_facts(fused_hyperedges, hypergraph)

    evidence_items: List[Dict[str, Any]] = []
    evidence_diag: Dict[str, Any] = {}
    if evidence_path is not None:
        evidence_items, evidence_diag = _retrieve_evidence(
            query=query,
            evidence_path=evidence_path,
            document_id=hypergraph.document_id,
            hyperedges=fused_hyperedges,
            embedding_model=getattr(vector_store, "embedding_model", "BAAI/bge-m3"),
            cache_dir=Path(cache_dir) / hypergraph.document_id,
            evidence_score_threshold=evidence_score_threshold,
            max_evidence=max_evidence,
        )

    return {
        "document_id": hypergraph.document_id,
        "query": query,
        "graph_path": str(graph_path) if graph_path is not None else None,
        "vdb_manifest_path": str(actual_vdb_manifest_path) if actual_vdb_manifest_path else None,
        "evidence_path": str(evidence_path) if evidence_path is not None else None,
        "retrieval": {
            "backend": "nano",
            "embedding_model": getattr(vector_store, "embedding_model", ""),
            "query_entity_extraction": "spacy_noun_chunks",
            "spacy_model": SPACY_MODEL,
            "top_nodes_per_entity": top_nodes_per_entity,
            "full_query_node_top_k": full_query_node_top_k,
            "node_score_threshold": node_score_threshold,
            "top_hyperedges": top_hyperedges,
            "top_evidence": top_evidence if evidence_path is not None else 0,
            "evidence_score_threshold": evidence_score_threshold,
            "max_evidence": max_evidence,
            "max_expanded_hyperedges": max_expanded_hyperedges,
            "max_expanded_nodes": max_expanded_nodes,
        },
        "query_entities": query_entities,
        "keywords": query_entities,
        "seed_nodes": seed_nodes,
        "direct_hyperedges": direct_hyperedges,
        "expanded_nodes": expanded_nodes,
        "expanded_hyperedges": expanded_hyperedges,
        "nodes": fused_nodes,
        "hyperedges": fused_hyperedges,
        "nary_facts": nary_facts,
        "evidence": evidence_items,
        "diagnostics": {
            "graph_nodes": hypergraph.node_count,
            "graph_hyperedges": hypergraph.hyperedge_count,
            "incidence_edges": len(hypergraph.incidence_edges),
            "evidence_records": evidence_diag.get("evidence_records", 0),
            "scoring": {
                "nodes": node_diag,
                "hyperedges": hyperedge_diag,
                "evidence": evidence_diag.get("scoring", {}),
            },
        },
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


def _nary_facts(
    hyperedges: Sequence[Mapping[str, Any]],
    hypergraph: HyperGraph,
) -> List[Dict[str, Any]]:
    facts = []
    for item in hyperedges:
        edge = hypergraph.hyperedge(item["hyperedge_id"])
        if edge is None:
            continue
        facts.append(
            {
                "hyperedge_id": edge["id"],
                "type": edge.get("type", ""),
                "description": edge.get("description", ""),
                "pages": edge.get("pages", []),
                "retrieval_score": item["retrieval_score"],
                "retrieval_sources": item.get("retrieval_sources", []),
                "nodes": [
                    _brief_node(node)
                    for node in hypergraph.nodes_for_hyperedge(edge["id"])
                ],
                "linked_evidence_block_ids": _edge_evidence_ids(edge),
            }
        )
    return facts


def _retrieve_evidence(
    *,
    query: str,
    evidence_path: str | Path,
    document_id: str,
    hyperedges: Sequence[Mapping[str, Any]],
    embedding_model: str,
    cache_dir: Path,
    evidence_score_threshold: float = DEFAULT_EVIDENCE_SCORE_THRESHOLD,
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Retrieve evidence blocks using hyperedge evidence_claims as primary source.

    Primary path: collect evidence linked via evidence_claims on retrieved
    hyperedges.  Each claim carries role, claim text, and confidence.
    Fallback: if claims yield fewer than 3 results, supplement with direct
    vector search using score threshold.
    """
    evidence_collection = _read_json(evidence_path)
    if evidence_collection["document_id"] != document_id:
        raise ValueError(
            "Document mismatch: "
            f"graph={document_id}, evidence={evidence_collection['document_id']}"
        )
    block_by_id = {block["id"]: block for block in evidence_collection.get("blocks", [])}
    records = _evidence_records(evidence_collection.get("blocks", []))

    # --- Primary: evidence_claims from retrieved hyperedges ---
    acc: Dict[str, Dict[str, Any]] = {}
    for edge in hyperedges:
        edge_score = float(edge.get("retrieval_score", 0.0))
        for claim in edge.get("evidence_claims", []):
            evidence_id = claim.get("evidence_block_id", "")
            if evidence_id not in block_by_id:
                continue
            claim_confidence = float(claim.get("confidence", 0.0))
            # Score = edge retrieval score weighted by claim confidence
            claim_score = edge_score * max(claim_confidence, 0.5)
            entry = acc.setdefault(
                evidence_id,
                {
                    "score": 0.0,
                    "sources": set(),
                    "linked_hyperedge_ids": [],
                    "claims": [],
                },
            )
            entry["score"] = max(entry["score"], claim_score)
            entry["sources"].add("evidence_claims")
            entry["linked_hyperedge_ids"].append(edge["hyperedge_id"])
            entry["claims"].append(
                {
                    "hyperedge_id": edge["hyperedge_id"],
                    "role": claim.get("role", ""),
                    "claim": claim.get("claim", ""),
                    "confidence": claim_confidence,
                }
            )
        # Also check plain linked_evidence_block_ids (backward compat)
        for evidence_id in edge.get("linked_evidence_block_ids", []):
            if evidence_id in acc or evidence_id not in block_by_id:
                continue
            entry = acc.setdefault(
                evidence_id,
                {
                    "score": 0.0,
                    "sources": set(),
                    "linked_hyperedge_ids": [],
                    "claims": [],
                },
            )
            entry["score"] = max(entry["score"], edge_score * 0.85)
            entry["sources"].add("linked_hyperedge_evidence")
            entry["linked_hyperedge_ids"].append(edge["hyperedge_id"])

    # --- Fallback: direct vector search if claims yield too few ---
    fallback_used = False
    if len(acc) < 3 and records:
        fallback_used = True
        scores, actual_backend, scoring = _score_records(
            queries=[query],
            records=records,
            embedding_model=embedding_model,
            cache_dir=cache_dir,
            cache_name="evidence",
        )
        for evidence_id, score in scores.get(query, {}).items():
            if float(score) < evidence_score_threshold:
                continue
            if evidence_id in acc:
                # Boost existing entry if direct score is higher
                acc[evidence_id]["score"] = max(acc[evidence_id]["score"], float(score))
                acc[evidence_id]["sources"].add("direct_evidence_search")
            else:
                acc[evidence_id] = {
                    "score": float(score),
                    "sources": {"direct_evidence_search"},
                    "linked_hyperedge_ids": [],
                    "claims": [],
                }
    else:
        actual_backend = "skipped"
        scoring = {}

    # --- Select by threshold + cap ---
    ranked = sorted(acc.items(), key=lambda x: (x[1]["score"], x[0]), reverse=True)
    selected = [
        (eid, entry) for eid, entry in ranked
        if entry["score"] >= evidence_score_threshold
    ][:max_evidence]

    return [
        _evidence_payload(block_by_id[eid], entry)
        for eid, entry in selected
        if eid in block_by_id
    ], {
        "evidence_records": len(records),
        "claims_primary_count": sum(
            1 for e in acc.values() if "evidence_claims" in e.get("sources", set())
        ),
        "fallback_used": fallback_used,
        "actual_backend": actual_backend,
        "scoring": scoring,
    }


def _score_records(
    *,
    queries: Sequence[str],
    records: Sequence[Mapping[str, Any]],
    embedding_model: str,
    cache_dir: Path,
    cache_name: str,
) -> Tuple[Dict[str, Dict[str, float]], str, Dict[str, Any]]:
    return _dense_scores(
        queries=queries,
        records=records,
        embedding_model=embedding_model,
        cache_dir=cache_dir,
        cache_name=cache_name,
    )


def _dense_scores(
    *,
    queries: Sequence[str],
    records: Sequence[Mapping[str, Any]],
    embedding_model: str,
    cache_dir: Path,
    cache_name: str,
) -> Tuple[Dict[str, Dict[str, float]], str, Dict[str, Any]]:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    scores = {query: {} for query in queries}
    if not records:
        return scores, "dense", {"backend": "dense", "cache_hit": False}

    cache_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(embedding_model, device="cpu")
    model_max_seq_length = getattr(model, "max_seq_length", DEFAULT_DENSE_MAX_SEQ_LENGTH)
    if model_max_seq_length:
        model.max_seq_length = min(int(model_max_seq_length), DEFAULT_DENSE_MAX_SEQ_LENGTH)
    query_embeddings = np.asarray(
        model.encode(
            list(queries),
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=DEFAULT_DENSE_EMBED_BATCH_SIZE,
        )
    )
    record_embeddings, cache_hit = _record_embeddings(
        model=model,
        records=records,
        embedding_model=embedding_model,
        cache_dir=cache_dir,
        cache_name=cache_name,
    )
    raw = query_embeddings @ record_embeddings.T
    for query_index, query in enumerate(queries):
        scores[query] = {
            record["id"]: float(raw[query_index, record_index])
            for record_index, record in enumerate(records)
        }
    return scores, "dense", {
        "backend": "dense",
        "embedding_model": embedding_model,
        "cache_hit": cache_hit,
    }


def _record_embeddings(
    *,
    model: Any,
    records: Sequence[Mapping[str, Any]],
    embedding_model: str,
    cache_dir: Path,
    cache_name: str,
) -> Tuple[Any, bool]:
    import numpy as np

    cache_key = _records_cache_key(embedding_model, records)
    cache_path = cache_dir / f"{cache_name}_{cache_key}.npz"
    if cache_path.exists():
        with np.load(cache_path) as data:
            return data["embeddings"], True
    embeddings = np.asarray(
        model.encode(
            [record.get("text", "") for record in records],
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=DEFAULT_DENSE_EMBED_BATCH_SIZE,
        )
    )
    np.savez_compressed(cache_path, embeddings=embeddings)
    return embeddings, False


def _evidence_records(blocks: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    records = []
    for block in blocks:
        if block.get("type") in {"page_header", "page_footer"}:
            continue
        text = _evidence_text(block)
        if len(text) < 20:
            continue
        records.append(
            {
                "id": block["id"],
                "text": text,
                "page": block.get("page", 0),
                "type": block.get("type", ""),
            }
        )
    return records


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


def _evidence_payload(block: Mapping[str, Any], entry: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "citation_id": f"EB:{block['id']}",
        "evidence_block_id": block["id"],
        "page": block.get("page", 0),
        "page_id": block.get("page_id", ""),
        "type": block.get("type", ""),
        "bbox": block.get("bbox"),
        "crop_path": block.get("crop_path", ""),
        "page_image_path": block.get("page_image_path", ""),
        "text": _evidence_text(block),
        "retrieval_score": round(float(entry["score"]), 6),
        "retrieval_sources": sorted(entry.get("sources", [])),
        "linked_hyperedges": [
            {"hyperedge_id": edge_id} for edge_id in _unique(entry.get("linked_hyperedge_ids", []))
        ],
        "claims": entry.get("claims", []),
    }


def _evidence_text(block: Mapping[str, Any]) -> str:
    raw = block.get("raw", {}) if isinstance(block.get("raw"), Mapping) else {}
    parts = [
        block.get("text", ""),
        raw.get("docling_text", ""),
        raw.get("ocr_text", ""),
        raw.get("table_text", ""),
        raw.get("vlm_text", ""),
    ]
    return _clean("\n".join(str(part) for part in parts if part))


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


def _records_cache_key(
    embedding_model: str,
    records: Sequence[Mapping[str, Any]],
) -> str:
    payload = {
        "embedding_model": embedding_model,
        "records": [
            {
                "id": record.get("id"),
                "text_hash": hashlib.sha256(
                    str(record.get("text", "")).encode("utf-8")
                ).hexdigest(),
            }
            for record in records
        ],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _empty_result(
    query: str,
    graph_path: str | Path | None,
    evidence_path: str | Path | None,
    reason: str,
) -> Dict[str, Any]:
    return {
        "document_id": "",
        "query": query,
        "graph_path": str(graph_path) if graph_path is not None else None,
        "vdb_manifest_path": None,
        "evidence_path": str(evidence_path) if evidence_path is not None else None,
        "retrieval": {
            "backend": "none",
            "embedding_model": "",
            "query_entity_extraction": "",
            "spacy_model": "",
            "top_nodes_per_entity": 0,
            "full_query_node_top_k": 0,
            "node_score_threshold": 0.0,
            "top_hyperedges": 0,
            "top_evidence": 0,
            "max_expanded_hyperedges": 0,
            "max_expanded_nodes": 0,
        },
        "keywords": [],
        "seed_nodes": [],
        "direct_hyperedges": [],
        "expanded_nodes": [],
        "expanded_hyperedges": [],
        "nodes": [],
        "hyperedges": [],
        "nary_facts": [],
        "evidence": [],
        "diagnostics": {
            "source_available": False,
            "reason": reason,
            "graph_nodes": 0,
            "graph_hyperedges": 0,
            "evidence_records": 0,
            "scoring": {
                "nodes": {},
                "hyperedges": {},
                "evidence": {},
            },
        },
    }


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
