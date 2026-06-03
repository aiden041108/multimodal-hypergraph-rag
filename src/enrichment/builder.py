"""Link raw Evidence Blocks to Semantic HyperGraph structure."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from src.evidence.models import EvidenceBlock, EvidenceBlockCollection
from src.hypergraph.models import (
    HYPEREDGE_TYPES,
    HyperEdge,
    HyperGraphNode,
    SemanticHyperGraph,
)

LINK_ROLES = {"supports", "visualizes", "refines", "qualifies"}
VECTOR_CANDIDATE_COUNT = 5
SAME_PAGE_CANDIDATE_COUNT = 5
BATCH_EVIDENCE_COUNT = 12
MAX_EVIDENCE_TEXT_CHARS = 1200
MIN_EVIDENCE_TEXT_CHARS = 20
MIN_LLM_CONFIDENCE = 0.65
SKIP_EVIDENCE_TYPES = {"page_header", "page_footer"}


def enrich_hypergraph_with_evidence(
    *,
    hypergraph_path: str | Path,
    evidence_blocks_path: str | Path,
    output_dir: str | Path,
    model: str,
    embedding_model: str,
) -> Path:
    graph = SemanticHyperGraph.load(hypergraph_path)
    evidence = EvidenceBlockCollection.load(evidence_blocks_path)
    if graph.document_id != evidence.document_id:
        raise ValueError(
            f"Document mismatch: graph={graph.document_id}, evidence={evidence.document_id}"
        )

    output_root = Path(output_dir) / graph.document_id
    output_root.mkdir(parents=True, exist_ok=True)

    node_by_id = {node.id: node for node in graph.nodes}
    edge_by_id = {edge.id: edge for edge in graph.hyperedges}
    edge_records = _hyperedge_search_records(graph, node_by_id)
    evidence_records = _evidence_search_records(evidence.blocks)

    print(
        f"Enriching graph: document={graph.document_id}, "
        f"evidence_records={len(evidence_records)}, hyperedges={len(edge_records)}, "
        f"embedding_model={embedding_model}, llm={model}",
        flush=True,
    )

    candidate_records = _candidate_records(
        evidence_records=evidence_records,
        edge_records=edge_records,
        embedding_model=embedding_model,
    )
    patches = _build_llm_patches(
        evidence_records=evidence_records,
        candidate_records=candidate_records,
        edge_by_id=edge_by_id,
        node_by_id=node_by_id,
        model=model,
    )
    links, new_hyperedges = _flatten_valid_patches(
        patches=patches,
        graph=graph,
        candidate_records=candidate_records,
    )
    enriched_graph = _enriched_graph_dict(
        graph=graph,
        links=links,
        new_hyperedges=new_hyperedges,
    )

    _write_json(
        {
            "document_id": graph.document_id,
            "records": evidence_records,
        },
        output_root / "evidence_search_records.json",
    )
    _write_json(
        {
            "document_id": graph.document_id,
            "records": candidate_records,
        },
        output_root / "candidate_hyperedges.json",
    )
    _write_json(
        {
            "document_id": graph.document_id,
            "patches": patches,
        },
        output_root / "evidence_graph_patches.json",
    )
    _write_json(
        {
            "document_id": graph.document_id,
            "links": links,
            "new_hyperedges": new_hyperedges,
        },
        output_root / "evidence_graph_links.json",
    )

    enriched_path = output_root / "enriched_hypergraph.json"
    _write_json(enriched_graph, enriched_path)
    _write_text(_readable_summary(enriched_graph), output_root / "readable_enrichment.md")

    print(
        f"Done: links={len(links)}, new_hyperedges={len(new_hyperedges)}",
        flush=True,
    )
    return enriched_path


def _evidence_search_records(blocks: List[EvidenceBlock]) -> List[Dict[str, Any]]:
    records = []
    for block in blocks:
        if block.type in SKIP_EVIDENCE_TYPES:
            continue
        search_text = _evidence_search_text(block)
        if len(search_text) < MIN_EVIDENCE_TEXT_CHARS:
            continue
        records.append(
            {
                "id": block.id,
                "page": block.page,
                "type": block.type,
                "text": search_text,
                "bbox": block.bbox,
                "crop_path": block.crop_path,
            }
        )
    return records


def _evidence_search_text(block: EvidenceBlock) -> str:
    parts = [
        block.raw.docling_text,
        block.raw.table_text,
        block.raw.ocr_text,
        block.raw.vlm_text,
    ]
    return _clean_text("\n".join(part for part in parts if part and part.strip()))


def _hyperedge_search_records(
    graph: SemanticHyperGraph,
    node_by_id: Dict[str, HyperGraphNode],
) -> List[Dict[str, Any]]:
    records = []
    for edge in graph.hyperedges:
        node_texts = []
        for node_id in edge.nodes:
            node = node_by_id.get(node_id)
            if node is None:
                continue
            aliases = f" aliases: {', '.join(node.aliases)}" if node.aliases else ""
            node_texts.append(f"{node.id}: {node.name}{aliases}. {node.description}")
        text = _clean_text(
            "\n".join(
                [
                    f"Type: {edge.type}",
                    f"Description: {edge.description}",
                    "Nodes:",
                    *node_texts,
                ]
            )
        )
        records.append(
            {
                "id": edge.id,
                "type": edge.type,
                "pages": edge.pages,
                "nodes": edge.nodes,
                "text": text,
            }
        )
    return records


def _candidate_records(
    *,
    evidence_records: List[Dict[str, Any]],
    edge_records: List[Dict[str, Any]],
    embedding_model: str,
) -> List[Dict[str, Any]]:
    scored_by_evidence = _score_evidence_to_edges(
        evidence_records=evidence_records,
        edge_records=edge_records,
        embedding_model=embedding_model,
    )
    edge_by_id = {record["id"]: record for record in edge_records}

    candidate_records = []
    for evidence_record in evidence_records:
        scores = scored_by_evidence[evidence_record["id"]]
        vector_candidates = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:VECTOR_CANDIDATE_COUNT]
        selected_ids = {edge_id for edge_id, _score in vector_candidates}

        same_page_candidates = []
        for edge_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
            edge = edge_by_id[edge_id]
            if edge_id in selected_ids:
                continue
            if evidence_record["page"] not in edge["pages"]:
                continue
            same_page_candidates.append((edge_id, score))
            selected_ids.add(edge_id)
            if len(same_page_candidates) >= SAME_PAGE_CANDIDATE_COUNT:
                break

        candidates = [
            _candidate_payload(edge_by_id[edge_id], score, "vector")
            for edge_id, score in vector_candidates
        ]
        candidates.extend(
            _candidate_payload(edge_by_id[edge_id], score, "same_page_slot")
            for edge_id, score in same_page_candidates
        )
        candidate_records.append(
            {
                "evidence_block_id": evidence_record["id"],
                "page": evidence_record["page"],
                "type": evidence_record["type"],
                "candidates": candidates,
            }
        )
    return candidate_records


def _candidate_payload(
    edge_record: Dict[str, Any],
    score: float,
    source: str,
) -> Dict[str, Any]:
    return {
        "hyperedge_id": edge_record["id"],
        "source": source,
        "score": round(float(score), 6),
        "pages": edge_record["pages"],
        "type": edge_record["type"],
        "nodes": edge_record["nodes"],
    }


def _score_evidence_to_edges(
    *,
    evidence_records: List[Dict[str, Any]],
    edge_records: List[Dict[str, Any]],
    embedding_model: str,
) -> Dict[str, Dict[str, float]]:
    if not evidence_records or not edge_records:
        return {record["id"]: {} for record in evidence_records}

    try:
        return _embedding_scores(
            evidence_records=evidence_records,
            edge_records=edge_records,
            embedding_model=embedding_model,
        )
    except Exception as error:
        print(
            f"Embedding search unavailable ({error}); using lexical scores.",
            flush=True,
        )
        return _lexical_scores(evidence_records, edge_records)


def _embedding_scores(
    *,
    evidence_records: List[Dict[str, Any]],
    edge_records: List[Dict[str, Any]],
    embedding_model: str,
) -> Dict[str, Dict[str, float]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding_model)
    evidence_embeddings = model.encode(
        [record["text"] for record in evidence_records],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    edge_embeddings = model.encode(
        [record["text"] for record in edge_records],
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    scores: Dict[str, Dict[str, float]] = {}
    for evidence_index, evidence_record in enumerate(evidence_records):
        edge_scores = {}
        evidence_embedding = evidence_embeddings[evidence_index]
        for edge_index, edge_record in enumerate(edge_records):
            score = float(evidence_embedding @ edge_embeddings[edge_index])
            edge_scores[edge_record["id"]] = score
        scores[evidence_record["id"]] = edge_scores
    return scores


def _lexical_scores(
    evidence_records: List[Dict[str, Any]],
    edge_records: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    scores: Dict[str, Dict[str, float]] = {}
    edge_terms = {record["id"]: _terms(record["text"]) for record in edge_records}
    for evidence_record in evidence_records:
        terms = _terms(evidence_record["text"])
        edge_scores = {}
        for edge_record in edge_records:
            candidate_terms = edge_terms[edge_record["id"]]
            edge_scores[edge_record["id"]] = _jaccard(terms, candidate_terms)
        scores[evidence_record["id"]] = edge_scores
    return scores


def _build_llm_patches(
    *,
    evidence_records: List[Dict[str, Any]],
    candidate_records: List[Dict[str, Any]],
    edge_by_id: Dict[str, HyperEdge],
    node_by_id: Dict[str, HyperGraphNode],
    model: str,
) -> List[Dict[str, Any]]:
    from .llm import link_evidence_batch

    evidence_by_id = {record["id"]: record for record in evidence_records}
    candidates_by_evidence = {
        record["evidence_block_id"]: record["candidates"] for record in candidate_records
    }

    patches = []
    for page, page_records in _records_by_page(evidence_records).items():
        batches = list(_chunks(page_records, BATCH_EVIDENCE_COUNT))
        for batch_index, batch in enumerate(batches, start=1):
            evidence_items = []
            batch_edge_ids = set()
            for evidence_record in batch:
                candidates = candidates_by_evidence.get(evidence_record["id"], [])
                if not candidates:
                    continue
                batch_edge_ids.update(candidate["hyperedge_id"] for candidate in candidates)
                evidence_items.append(
                    {
                        "id": evidence_record["id"],
                        "page": evidence_record["page"],
                        "type": evidence_record["type"],
                        "text": evidence_record["text"][:MAX_EVIDENCE_TEXT_CHARS],
                        "candidate_hyperedge_ids": [
                            candidate["hyperedge_id"] for candidate in candidates
                        ],
                    }
                )
            if not evidence_items:
                continue

            candidate_edges = [
                _edge_prompt_payload(edge_by_id[edge_id], node_by_id)
                for edge_id in sorted(batch_edge_ids)
            ]
            candidate_nodes = _candidate_node_payloads(candidate_edges, node_by_id)
            print(
                f"Page {page} batch {batch_index}/{len(batches)}: "
                f"evidence={len(evidence_items)}, candidates={len(candidate_edges)}",
                flush=True,
            )
            patch = link_evidence_batch(
                evidence_items=evidence_items,
                candidate_hyperedges=candidate_edges,
                candidate_nodes=candidate_nodes,
                model=model,
            )
            patch["page"] = page
            patch["batch_index"] = batch_index
            patch["candidate_evidence_ids"] = [item["id"] for item in evidence_items]
            patches.append(patch)

    return patches


def _edge_prompt_payload(
    edge: HyperEdge,
    node_by_id: Dict[str, HyperGraphNode],
) -> Dict[str, Any]:
    return {
        "id": edge.id,
        "type": edge.type,
        "description": edge.description,
        "pages": edge.pages,
        "nodes": [
            {
                "id": node_id,
                "name": node_by_id[node_id].name if node_id in node_by_id else node_id,
            }
            for node_id in edge.nodes
        ],
    }


def _candidate_node_payloads(
    candidate_edges: List[Dict[str, Any]],
    node_by_id: Dict[str, HyperGraphNode],
) -> List[Dict[str, Any]]:
    node_ids = sorted(
        {
            node["id"]
            for edge in candidate_edges
            for node in edge["nodes"]
            if node["id"] in node_by_id
        }
    )
    return [
        {
            "id": node.id,
            "name": node.name,
            "aliases": node.aliases,
            "description": node.description,
        }
        for node in (node_by_id[node_id] for node_id in node_ids)
    ]


def _flatten_valid_patches(
    *,
    patches: List[Dict[str, Any]],
    graph: SemanticHyperGraph,
    candidate_records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    candidate_ids_by_evidence = {
        record["evidence_block_id"]: {
            candidate["hyperedge_id"] for candidate in record["candidates"]
        }
        for record in candidate_records
    }
    node_ids = {node.id for node in graph.nodes}
    links = []
    new_hyperedges = []
    next_edge_number = 1

    for patch in patches:
        for item in patch.get("items", []):
            evidence_id = item.get("evidence_block_id")
            if evidence_id not in candidate_ids_by_evidence:
                continue
            candidate_edge_ids = candidate_ids_by_evidence.get(evidence_id, set())
            for link in item.get("links", []):
                confidence = _normalize_score(link.get("confidence", 0.0))
                hyperedge_id = link.get("hyperedge_id", "")
                role = link.get("role", "supports")
                added_claim = _clean_text(link.get("added_claim", ""))
                if confidence < MIN_LLM_CONFIDENCE or hyperedge_id not in candidate_edge_ids:
                    continue
                if role not in LINK_ROLES or not added_claim:
                    continue
                links.append(
                    {
                        "evidence_block_id": evidence_id,
                        "hyperedge_id": hyperedge_id,
                        "role": role,
                        "added_claim": added_claim,
                        "confidence": confidence,
                    }
                )

            for new_edge in item.get("new_hyperedges", []):
                confidence = _normalize_score(new_edge.get("confidence", 0.0))
                nodes = list(dict.fromkeys(new_edge.get("nodes", [])))
                if confidence < MIN_LLM_CONFIDENCE:
                    continue
                if len(nodes) < 2 or any(node_id not in node_ids for node_id in nodes):
                    continue
                edge_type = new_edge.get("type", "relation")
                if edge_type not in HYPEREDGE_TYPES:
                    continue
                description = _clean_text(new_edge.get("description", ""))
                if not description:
                    continue
                new_hyperedges.append(
                    {
                        "id": f"eh_{next_edge_number:06d}",
                        "type": edge_type,
                        "description": description,
                        "nodes": nodes,
                        "pages": [patch["page"]],
                        "score": confidence,
                        "evidence_block_ids": [evidence_id],
                        "evidence_claims": [
                            {
                                "evidence_block_id": evidence_id,
                                "role": "supports",
                                "claim": description,
                                "confidence": confidence,
                            }
                        ],
                        "source": "evidence_enrichment",
                    }
                )
                next_edge_number += 1

    return links, new_hyperedges


def _enriched_graph_dict(
    *,
    graph: SemanticHyperGraph,
    links: List[Dict[str, Any]],
    new_hyperedges: List[Dict[str, Any]],
) -> Dict[str, Any]:
    payload = graph.to_dict()
    edge_by_id = {edge["id"]: edge for edge in payload["hyperedges"]}
    for edge in payload["hyperedges"]:
        edge["evidence_block_ids"] = []
        edge["evidence_claims"] = []
        edge["source"] = "semantic_hypergraph"

    for link in links:
        edge = edge_by_id.get(link["hyperedge_id"])
        if edge is None:
            continue
        if link["evidence_block_id"] not in edge["evidence_block_ids"]:
            edge["evidence_block_ids"].append(link["evidence_block_id"])
        edge["evidence_claims"].append(
            {
                "evidence_block_id": link["evidence_block_id"],
                "role": link["role"],
                "claim": link["added_claim"],
                "confidence": link["confidence"],
            }
        )

    payload["hyperedges"].extend(new_hyperedges)
    payload["enrichment"] = {
        "linked_evidence_count": len({link["evidence_block_id"] for link in links}),
        "link_count": len(links),
        "new_hyperedge_count": len(new_hyperedges),
    }
    return payload


def _records_by_page(records: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["page"], []).append(record)
    return dict(sorted(grouped.items()))


def _chunks(records: List[Dict[str, Any]], size: int) -> Iterable[List[Dict[str, Any]]]:
    for index in range(0, len(records), size):
        yield records[index : index + size]


def _readable_summary(enriched_graph: Dict[str, Any]) -> str:
    enrichment = enriched_graph["enrichment"]
    lines = [
        f"# Enriched HyperGraph: {enriched_graph['document_id']}",
        "",
        "## Summary",
        "",
        f"- Linked evidence blocks: {enrichment['linked_evidence_count']}",
        f"- Evidence links: {enrichment['link_count']}",
        f"- New evidence hyperedges: {enrichment['new_hyperedge_count']}",
        "",
    ]
    for edge in enriched_graph["hyperedges"]:
        evidence_ids = edge.get("evidence_block_ids", [])
        if not evidence_ids:
            continue
        lines.extend(
            [
                f"## {edge['id']}",
                "",
                f"- Type: {edge['type']}",
                f"- Pages: {edge.get('pages', [])}",
                f"- Evidence: {', '.join(evidence_ids)}",
                f"- Description: {edge['description']}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _terms(value: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9가-힣_]+", value)
        if len(token) > 1
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _normalize_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(score):
        return 0.0
    return max(0.0, min(score, 1.0))


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _write_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)
