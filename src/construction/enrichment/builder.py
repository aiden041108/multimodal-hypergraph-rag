"""Evidence-centric refinement of a Semantic HyperGraph.

Orchestrates the enrichment pipeline:
  Phase 1 (search.py)           — Build search records from evidence blocks
  Phase 2 (search.py)           — Retrieve graph context per evidence via retrieval module
  Phase 3 (contextualize.py)    — Single LLM call: extract + classify (SUPPORT/REINFORCE/DISCOVER)
  Phase 4 (overlay.py)          — Validate patches and build enriched graph
"""

from __future__ import annotations

from pathlib import Path

from src.construction.evidence.models import EvidenceBlockCollection
from src.construction.hypergraph.models import SemanticHyperGraph
from src.construction._logging import RunReport

from .contextualize import enrich_evidence_batch_with_graph
from .overlay import build_enriched_graph_dict, build_enrichment_overlay, build_readable_summary
from .search import (
    build_evidence_search_records,
    load_vector_store_for_graph,
    retrieve_graph_contexts_for_evidence,
)
from .utils import write_json, write_text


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
    report = RunReport(output_root, "HyperGraph-Evidence Enrichment")

    # Phase 1: Build evidence search records
    evidence_records = build_evidence_search_records(evidence.blocks)

    print(
        f"Enriching graph: document={graph.document_id}, "
        f"evidence_records={len(evidence_records)}, "
        f"nodes={len(graph.nodes)}, hyperedges={len(graph.hyperedges)}, "
        f"embedding_model={embedding_model}, llm={model}",
        flush=True,
    )

    # Phase 2: Retrieve graph context for each evidence record (no LLM)
    print("\n[Phase 2/4] Retrieving graph context for each evidence record...", flush=True)
    vector_store = load_vector_store_for_graph(hypergraph_path, graph)
    retrieval_contexts = retrieve_graph_contexts_for_evidence(
        evidence_records=evidence_records,
        graph=graph,
        vector_store=vector_store,
        report=report,
    )
    print(f"  → {len(retrieval_contexts)} retrieval contexts built.\n", flush=True)

    # Phase 3: Single LLM call — extract local nodes + classify graph improvements
    print(f"[Phase 3/4] Enriching evidence with graph context (LLM: {model})...", flush=True)
    enrichment_results = enrich_evidence_batch_with_graph(
        evidence_records=evidence_records,
        retrieval_contexts=retrieval_contexts,
        model=model,
        report=report,
    )
    useful_count = len([r for r in enrichment_results if r.get("useful")])
    print(f"  → {len(enrichment_results)} results, {useful_count} useful.\n", flush=True)

    # Phase 4: Overlay construction and enriched graph
    print("[Phase 4/4] Building enrichment overlay and enriched graph...", flush=True)
    overlay_fragments = _results_to_overlay_fragments(enrichment_results)
    overlay_contexts = _retrieval_to_overlay_contexts(retrieval_contexts)
    overlay_patches = _results_to_overlay_patches(enrichment_results)

    overlay = build_enrichment_overlay(
        graph=graph,
        fragments=overlay_fragments,
        contexts=overlay_contexts,
        patches=overlay_patches,
    )
    enriched_graph = build_enriched_graph_dict(graph=graph, overlay=overlay)

    # Write all artifacts
    _write_artifacts(
        output_root=output_root,
        graph=graph,
        evidence_records=evidence_records,
        retrieval_contexts=retrieval_contexts,
        enrichment_results=enrichment_results,
        overlay=overlay,
        enriched_graph=enriched_graph,
    )

    enriched_path = output_root / "enriched_hypergraph.json"
    summary = overlay["summary"]
    print(
        "Done: "
        f"useful={len([r for r in enrichment_results if r.get('useful')])} evidence, "
        f"edge_groundings={summary['edge_grounding_count']}, "
        f"edge_reinforcements={summary['edge_reinforcement_count']}, "
        f"discovered_nodes={summary['discovered_node_count']}, "
        f"discovered_hyperedges={summary['discovered_hyperedge_count']}",
        flush=True,
    )
    report.success(
        stage="enrichment_summary",
        item_id=graph.document_id,
        message="Enrichment artifacts written.",
        evidence_records=len(evidence_records),
        retrieval_contexts=len(retrieval_contexts),
        enrichment_results=len(enrichment_results),
        edge_groundings=summary["edge_grounding_count"],
        edge_reinforcements=summary["edge_reinforcement_count"],
        discovered_nodes=summary["discovered_node_count"],
        discovered_hyperedges=summary["discovered_hyperedge_count"],
    )
    report.write_summary()
    return enriched_path


# ---------------------------------------------------------------------------
# Adapters: enrichment results → overlay-compatible structures
# ---------------------------------------------------------------------------


def _results_to_overlay_fragments(results: list) -> list:
    """Extract the local_nodes as overlay-compatible 'fragments'.

    Overlay uses fragments to resolve DISCOVER node references (fragment_node_id → local node).
    """
    fragments = []
    for item in results:
        nodes = [
            {
                "local_id": n.get("local_id", ""),
                "name": n.get("name", ""),
                "aliases": n.get("aliases", []),
                "description": n.get("description", ""),
                "confidence": 0.8,
            }
            for n in item.get("local_nodes", [])
        ]
        fragments.append(
            {
                "evidence_block_id": item["evidence_block_id"],
                "page": item["page"],
                "type": item["type"],
                "useful": item.get("useful", False),
                "nodes": nodes,
                "facts": [],
            }
        )
    return fragments


def _retrieval_to_overlay_contexts(retrieval_contexts: list) -> list:
    """Convert retrieval contexts to overlay-compatible candidate lists."""
    return [
        {
            "evidence_block_id": ctx["evidence_block_id"],
            "page": ctx["page"],
            "candidate_nodes": ctx.get("retrieved_nodes", []),
            "candidate_hyperedges": ctx.get("retrieved_hyperedges", []),
        }
        for ctx in retrieval_contexts
    ]


def _results_to_overlay_patches(results: list) -> list:
    """Extract SUPPORT/REINFORCE/DISCOVER from results as overlay-compatible patches."""
    patches = []
    items_by_page: dict = {}
    for item in results:
        if not item.get("useful"):
            continue
        page = item["page"]
        items_by_page.setdefault(page, []).append(item)

    for page, page_items in items_by_page.items():
        patch = {
            "page": page,
            "batch_index": 1,
            "candidate_evidence_ids": [item["evidence_block_id"] for item in page_items],
            "items": [
                {
                    "evidence_block_id": item["evidence_block_id"],
                    "support": item.get("support", []),
                    "reinforce": item.get("reinforce", []),
                    "discoveries": item.get("discoveries", []),
                }
                for item in page_items
            ],
        }
        patches.append(patch)
    return patches


# ---------------------------------------------------------------------------
# Artifact output
# ---------------------------------------------------------------------------


def _write_artifacts(
    *,
    output_root: Path,
    graph: SemanticHyperGraph,
    evidence_records,
    retrieval_contexts,
    enrichment_results,
    overlay,
    enriched_graph,
) -> None:
    """Write all enrichment artifacts to disk."""
    doc_id = graph.document_id

    write_json(
        {"document_id": doc_id, "records": evidence_records},
        output_root / "evidence_search_records.json",
    )
    write_json(
        {"document_id": doc_id, "contexts": retrieval_contexts},
        output_root / "retrieval_contexts.json",
    )
    write_json(
        {"document_id": doc_id, "enrichment_results": enrichment_results},
        output_root / "enrichment_results.json",
    )
    write_json(overlay, output_root / "enrichment_overlay.json")
    write_json(enriched_graph, output_root / "enriched_hypergraph.json")
    write_text(build_readable_summary(overlay), output_root / "readable_enrichment.md")
