"""Single-step enrichment: evidence + retrieval context → graph improvements.

For each evidence record with retrieval context, calls the LLM once to:
  1. Extract local nodes from the evidence (provenance: evidence)
  2. Map local nodes to retrieved graph nodes where they match
  3. Classify graph improvements as SUPPORT / REINFORCE / DISCOVER

The LLM is told about the full pipeline: that embedding-based retrieval was
already performed, and the retrieved nodes/hyperedges are existing graph
knowledge.  This lets it distinguish graph-context from evidence-content
without a separate contextualization step.
"""

from __future__ import annotations

from typing import Any, Dict, List

from src.construction._logging import RunReport

from .utils import chunks, dedupe_payloads, records_by_page

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BATCH_EVIDENCE_COUNT = 12

# TODO(ablation): Candidate cap controls how many retrieved graph nodes/edges
# are sent to the LLM per batch.  Higher = more context but higher token cost.
# Without cap, batches averaged ~246 nodes / ~109 edges, causing ~$10+ per run.
# Current values reduce tokens by ~75%.  Needs ablation: 60 vs 100 vs uncapped.
# (see known_limitations.md)
MAX_CANDIDATE_NODES = 60
MAX_CANDIDATE_HYPEREDGES = 40


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def enrich_evidence_batch_with_graph(
    *,
    evidence_records: List[Dict[str, Any]],
    retrieval_contexts: List[Dict[str, Any]],
    model: str,
    report: RunReport,
) -> List[Dict[str, Any]]:
    """Single LLM call per page-batch: extract + classify in one pass.

    Returns a list of enrichment results, each containing:
      - evidence_block_id, page, type
      - useful: whether this evidence has graph value
      - local_nodes: concepts extracted FROM THE EVIDENCE (provenance: evidence)
        with matched_graph_node_id linking to retrieved graph nodes
      - support / reinforce / discoveries: graph improvement patches
      - graph_context: which retrieved nodes/edges were provided (provenance: graph)
    """
    from .llm import enrich_evidence_graph_batch

    context_by_id = {ctx["evidence_block_id"]: ctx for ctx in retrieval_contexts}
    enrichable = [
        record
        for record in evidence_records
        if record["id"] in context_by_id
    ]

    all_results: List[Dict[str, Any]] = []
    for page, page_records in records_by_page(enrichable).items():
        batches = list(chunks(page_records, BATCH_EVIDENCE_COUNT))
        for batch_index, batch in enumerate(batches, start=1):
            enrich_items = []
            batch_node_ids = set()
            batch_edge_ids = set()

            for record in batch:
                evidence_id = record["id"]
                ctx = context_by_id[evidence_id]
                candidate_node_ids = [n["id"] for n in ctx.get("retrieved_nodes", [])]
                candidate_edge_ids = [e["id"] for e in ctx.get("retrieved_hyperedges", [])]
                batch_node_ids.update(candidate_node_ids)
                batch_edge_ids.update(candidate_edge_ids)
                enrich_items.append(
                    {
                        "evidence_block_id": evidence_id,
                        "page": record["page"],
                        "type": record["type"],
                        # Provenance: evidence (raw document content)
                        "evidence_text": record["text"],
                        # Provenance: graph (retrieved via embedding search)
                        "candidate_node_ids": candidate_node_ids,
                        "candidate_hyperedge_ids": candidate_edge_ids,
                    }
                )
            if not enrich_items:
                continue

            # Build batch-level candidate sets (deduplicated)
            candidate_nodes = dedupe_payloads(
                [
                    node
                    for record in batch
                    for node in context_by_id[record["id"]].get(
                        "retrieved_nodes", []
                    )
                    if node["id"] in batch_node_ids
                ],
                "id",
            )
            candidate_hyperedges = dedupe_payloads(
                [
                    edge
                    for record in batch
                    for edge in context_by_id[record["id"]].get(
                        "retrieved_hyperedges", []
                    )
                    if edge["id"] in batch_edge_ids
                ],
                "id",
            )

            # Cap candidates to control token cost (sorted by retrieval score)
            candidate_nodes.sort(
                key=lambda n: n.get("retrieval_score", 0.0), reverse=True
            )
            candidate_nodes = candidate_nodes[:MAX_CANDIDATE_NODES]
            candidate_hyperedges.sort(
                key=lambda e: e.get("retrieval_score", 0.0), reverse=True
            )
            candidate_hyperedges = candidate_hyperedges[:MAX_CANDIDATE_HYPEREDGES]

            print(
                f"Page {page} enrich batch {batch_index}/{len(batches)}: "
                f"evidence={len(enrich_items)}, "
                f"candidate_nodes={len(candidate_nodes)}, "
                f"candidate_hyperedges={len(candidate_hyperedges)}",
                flush=True,
            )
            try:
                raw_result = enrich_evidence_graph_batch(
                    enrich_items=enrich_items,
                    candidate_nodes=candidate_nodes,
                    candidate_hyperedges=candidate_hyperedges,
                    model=model,
                )
            except Exception as error:
                report.error(
                    stage="graph_enrichment",
                    item_id=f"page_{page}_batch_{batch_index}",
                    error=error,
                    handled=True,
                    page=page,
                    batch_index=batch_index,
                    evidence_ids=[item["evidence_block_id"] for item in enrich_items],
                    candidate_nodes=len(candidate_nodes),
                    candidate_hyperedges=len(candidate_hyperedges),
                )
                continue

            # Attach batch metadata and provenance
            enrichment_results = _attach_provenance(
                raw_items=raw_result.get("items", []),
                enrich_items=enrich_items,
                context_by_id=context_by_id,
            )
            all_results.extend(enrichment_results)

            report.success(
                stage="graph_enrichment",
                item_id=f"page_{page}_batch_{batch_index}",
                message="Evidence enrichment completed.",
                page=page,
                batch_index=batch_index,
                evidence_count=len(enrich_items),
                candidate_nodes=len(candidate_nodes),
                candidate_hyperedges=len(candidate_hyperedges),
                result_items=len(enrichment_results),
                useful_count=len([r for r in enrichment_results if r.get("useful")]),
            )
    return all_results


# ---------------------------------------------------------------------------
# Provenance attachment
# ---------------------------------------------------------------------------


def _attach_provenance(
    *,
    raw_items: list,
    enrich_items: List[Dict[str, Any]],
    context_by_id: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Attach provenance metadata to LLM results.

    Each result records:
      - evidence_text (provenance: evidence)
      - graph_context (provenance: graph — what was retrieved)
      - local_nodes, support, reinforce, discoveries (provenance: LLM decision)
    """
    input_by_id = {item["evidence_block_id"]: item for item in enrich_items}
    results = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        evidence_id = raw.get("evidence_block_id", "")
        if evidence_id not in input_by_id:
            continue
        input_item = input_by_id[evidence_id]
        ctx = context_by_id.get(evidence_id, {})

        results.append(
            {
                "evidence_block_id": evidence_id,
                "page": input_item["page"],
                "type": input_item["type"],
                "useful": raw.get("useful", False),
                # Provenance: evidence (what the document says)
                "evidence_text": input_item["evidence_text"],
                # Provenance: LLM extraction from evidence
                "local_nodes": raw.get("local_nodes", []),
                # Provenance: graph (what retrieval found)
                "graph_context": {
                    "retrieved_node_ids": [
                        n["id"] for n in ctx.get("retrieved_nodes", [])
                    ],
                    "retrieved_hyperedge_ids": [
                        e["id"] for e in ctx.get("retrieved_hyperedges", [])
                    ],
                },
                # Provenance: LLM decision (informed by both evidence + graph)
                "support": raw.get("support", []),
                "reinforce": raw.get("reinforce", []),
                "discoveries": raw.get("discoveries", []),
            }
        )
    return results
