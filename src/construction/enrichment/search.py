"""Build search records and retrieve graph context for each evidence block.

Phase 1: Convert Evidence Blocks into searchable text records.
Phase 2: Use the retrieval module to find related graph nodes and hyperedges
         for each evidence record.  No LLM call — embedding + graph expansion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from src.construction.evidence.models import EvidenceBlock
from src.construction.hypergraph.models import SemanticHyperGraph
from src.tools.embedding import NanoVectorStore
from src.tools.retrieval import retrieve
from src.construction._logging import RunReport

from .utils import clean_text

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# TODO(ablation): 20자 기준은 경험적 수치. DLA가 이미 의미 단위로 분할하므로
# 짧은 evidence도 figure/item reference 등 유용할 수 있음.
# 추후 10, 0(제거) 등과 비교 ablation 필요. (see known_limitations.md #2)
MIN_EVIDENCE_TEXT_CHARS = 20
SKIP_EVIDENCE_TYPES = {"page_header", "page_footer"}

# Retrieval parameters
RETRIEVAL_TOP_NODES_PER_ENTITY = 8
RETRIEVAL_NODE_SCORE_THRESHOLD = 0.3
RETRIEVAL_TOP_HYPEREDGES = 8
RETRIEVAL_MAX_EXPANDED_HYPEREDGES = 16
RETRIEVAL_MAX_EXPANDED_NODES = 24
RETRIEVAL_FULL_QUERY_NODE_TOP_K = 5


# ---------------------------------------------------------------------------
# Phase 1: Build evidence search records
# ---------------------------------------------------------------------------


def build_evidence_search_records(blocks: List[EvidenceBlock]) -> List[Dict[str, Any]]:
    """Convert Evidence Blocks into text records for enrichment search."""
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
    return clean_text("\n".join(part for part in parts if part and part.strip()))


# ---------------------------------------------------------------------------
# Phase 2: Retrieve graph context per evidence record
# ---------------------------------------------------------------------------


def retrieve_graph_contexts_for_evidence(
    *,
    evidence_records: List[Dict[str, Any]],
    graph: SemanticHyperGraph,
    vector_store: NanoVectorStore,
    report: RunReport,
) -> List[Dict[str, Any]]:
    """For each evidence record, retrieve related nodes and hyperedges via
    the retrieval module (SpaCy entity extraction + VDB search + graph expansion).
    No LLM calls — purely embedding-based.
    """
    graph_dict = graph.to_dict()
    contexts: List[Dict[str, Any]] = []
    total = len(evidence_records)

    for idx, record in enumerate(evidence_records, start=1):
        evidence_id = record["id"]
        page = record["page"]
        query_text = record["text"]

        if idx == 1 or idx % 50 == 0 or idx == total:
            print(
                f"  Retrieval: {idx}/{total} evidence records processed...",
                flush=True,
            )

        try:
            result = retrieve(
                query=query_text,
                graph=graph_dict,
                vector_store=vector_store,
                top_nodes_per_entity=RETRIEVAL_TOP_NODES_PER_ENTITY,
                full_query_node_top_k=RETRIEVAL_FULL_QUERY_NODE_TOP_K,
                node_score_threshold=RETRIEVAL_NODE_SCORE_THRESHOLD,
                top_hyperedges=RETRIEVAL_TOP_HYPEREDGES,
                max_expanded_hyperedges=RETRIEVAL_MAX_EXPANDED_HYPEREDGES,
                max_expanded_nodes=RETRIEVAL_MAX_EXPANDED_NODES,
            )
        except Exception as error:
            report.error(
                stage="evidence_graph_retrieval",
                item_id=evidence_id,
                error=error,
                handled=True,
                page=page,
            )
            continue

        # Build context from retrieval result: nodes, hyperedges, nary_facts.
        # Provenance: every item has retrieval_score and retrieval_sources
        # so downstream can distinguish graph-context from evidence-content.
        retrieved_nodes = [
            {
                "id": node["node_id"],
                "name": node.get("name", ""),
                "aliases": node.get("aliases", []),
                "description": node.get("description", ""),
                "pages": node.get("pages", []),
                "retrieval_score": node.get("retrieval_score", 0.0),
                "retrieval_sources": node.get("retrieval_sources", []),
            }
            for node in result.get("nodes", [])
        ]
        retrieved_hyperedges = [
            {
                "id": edge["hyperedge_id"],
                "type": edge.get("type", ""),
                "description": edge.get("description", ""),
                "pages": edge.get("pages", []),
                "retrieval_score": edge.get("retrieval_score", 0.0),
                "retrieval_sources": edge.get("retrieval_sources", []),
                "nodes": [
                    {"id": n["node_id"], "name": n.get("name", "")}
                    for n in edge.get("nodes", [])
                ],
            }
            for edge in result.get("hyperedges", [])
        ]

        contexts.append(
            {
                "evidence_block_id": evidence_id,
                "page": page,
                "query_text": query_text,
                "retrieved_nodes": retrieved_nodes,
                "retrieved_hyperedges": retrieved_hyperedges,
                "diagnostics": {
                    "query_entities": result.get("query_entities", []),
                    "seed_node_count": len(result.get("seed_nodes", [])),
                    "direct_hyperedge_count": len(result.get("direct_hyperedges", [])),
                    "expanded_node_count": len(result.get("expanded_nodes", [])),
                    "expanded_hyperedge_count": len(result.get("expanded_hyperedges", [])),
                },
            }
        )

    report.success(
        stage="evidence_graph_retrieval",
        item_id=graph.document_id,
        message=f"Retrieved graph context for {len(contexts)}/{len(evidence_records)} evidence records.",
        evidence_records=len(evidence_records),
        contexts_built=len(contexts),
    )
    return contexts


def load_vector_store_for_graph(
    hypergraph_path: str | Path,
    graph: SemanticHyperGraph,
) -> NanoVectorStore:
    """Load or auto-build a NanoVectorStore for the given hypergraph."""
    hypergraph_path = Path(hypergraph_path)
    vdb_dir = hypergraph_path.parent / "vdb"
    manifest_path = vdb_dir / "manifest.json"

    if manifest_path.exists():
        return NanoVectorStore.from_manifest(manifest_path)

    # Auto-build if missing
    from src.tools.embedding import build_nano_vdb_from_graph
    return build_nano_vdb_from_graph(
        graph_dict=graph.to_dict(),
        artifact_dir=vdb_dir,
    )
