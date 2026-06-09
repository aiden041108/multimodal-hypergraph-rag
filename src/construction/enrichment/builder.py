"""Evidence 기반 HyperGraph enrichment 오케스트레이터.

이 모듈은 Enrichment 파이프라인의 4단계를 순서대로 실행합니다:

    Phase 1 (search.py)        — Evidence Block → 검색 레코드 변환
    Phase 2 (search.py)        — VDB 검색으로 그래프 context 수집 (LLM 없음)
    Phase 3 (contextualize.py) — LLM 호출: extract + classify (SUPPORT/REINFORCE/DISCOVER)
    Phase 4 (overlay.py)       — 패치 검증 + enriched graph 구축

데이터 흐름:
    evidence_blocks.json + semantic_hypergraph.json
      → Phase 1: 검색 텍스트 생성
      → Phase 2: VDB 벡터 검색 → retrieval contexts
      → Phase 3: LLM enrichment → support/reinforce/discoveries
      → Phase 4: overlay 구축 → enriched_hypergraph.json

출력 파일 (data/enriched/<doc_id>/):
    ├── evidence_search_records.json   ← Phase 1 결과
    ├── retrieval_contexts.json        ← Phase 2 결과
    ├── enrichment_results.json        ← Phase 3 결과
    ├── enrichment_overlay.json        ← Phase 4 overlay
    ├── enriched_hypergraph.json       ← 최종 enriched graph
    └── readable_enrichment.md         ← 사람이 읽기 쉬운 요약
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


# ═══════════════════════════════════════════════════════════════════════════
# 메인 오케스트레이터
# ═══════════════════════════════════════════════════════════════════════════


def enrich_hypergraph_with_evidence(
    *,
    hypergraph_path: str | Path,
    evidence_blocks_path: str | Path,
    output_dir: str | Path,
    model: str,
    embedding_model: str,
) -> Path:
    """Evidence 기반으로 Semantic HyperGraph를 enrichment합니다.

    4단계를 순서대로 실행하고 모든 중간/최종 결과를 파일로 저장합니다.

    Args:
        hypergraph_path:      semantic_hypergraph.json 경로
        evidence_blocks_path: evidence_blocks.json 경로
        output_dir:           출력 디렉토리 (예: data/enriched)
        model:                LLM 모델명
        embedding_model:      임베딩 모델명 (VDB용)

    Returns:
        Path — enriched_hypergraph.json 경로
    """
    # 입력 로드
    graph = SemanticHyperGraph.load(hypergraph_path)
    evidence = EvidenceBlockCollection.load(evidence_blocks_path)
    if graph.document_id != evidence.document_id:
        raise ValueError(
            f"Document mismatch: graph={graph.document_id}, evidence={evidence.document_id}"
        )

    output_root = Path(output_dir) / graph.document_id
    output_root.mkdir(parents=True, exist_ok=True)
    report = RunReport(output_root, "HyperGraph-Evidence Enrichment")

    # ── Phase 1: Evidence Block → 검색 레코드 ────────────────────────
    evidence_records = build_evidence_search_records(evidence.blocks)

    print(
        f"Enriching graph: document={graph.document_id}, "
        f"evidence_records={len(evidence_records)}, "
        f"nodes={len(graph.nodes)}, hyperedges={len(graph.hyperedges)}, "
        f"embedding_model={embedding_model}, llm={model}",
        flush=True,
    )

    # ── Phase 2: VDB 검색으로 그래프 context 수집 (LLM 없음) ────────
    print("\n[Phase 2/4] Retrieving graph context for each evidence record...", flush=True)
    vector_store = load_vector_store_for_graph(hypergraph_path, graph)
    retrieval_contexts = retrieve_graph_contexts_for_evidence(
        evidence_records=evidence_records,
        graph=graph,
        vector_store=vector_store,
        report=report,
    )
    print(f"  → {len(retrieval_contexts)} retrieval contexts built.\n", flush=True)

    # ── Phase 3: LLM enrichment (extract + classify) ────────────────
    print(f"[Phase 3/4] Enriching evidence with graph context (LLM: {model})...", flush=True)
    enrichment_results = enrich_evidence_batch_with_graph(
        evidence_records=evidence_records,
        retrieval_contexts=retrieval_contexts,
        model=model,
        report=report,
    )
    useful_count = len([r for r in enrichment_results if r.get("useful")])
    print(f"  → {len(enrichment_results)} results, {useful_count} useful.\n", flush=True)

    # ── Phase 4: Overlay 구축 + Enriched Graph 생성 ─────────────────
    print("[Phase 4/4] Building enrichment overlay and enriched graph...", flush=True)

    # enrichment 결과를 overlay 호환 구조로 변환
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

    # ── 아티팩트 저장 ────────────────────────────────────────────────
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


# ═══════════════════════════════════════════════════════════════════════════
# 어댑터: enrichment 결과 → overlay 호환 구조
# ═══════════════════════════════════════════════════════════════════════════


def _results_to_overlay_fragments(results: list) -> list:
    """enrichment 결과에서 overlay 호환 'fragment' 리스트를 생성합니다.

    overlay는 DISCOVER 노드 참조 해석 시 fragment의 local_id를 사용합니다.
    (fragment_node_id → local node)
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
                "page_id": item.get("page_id", ""),
                "source_document_id": item.get("source_document_id", ""),
                "source_pdf": item.get("source_pdf", ""),
                "source_pdf_name": item.get("source_pdf_name", ""),
                "source_page": item.get("source_page", 0),
                "type": item["type"],
                "useful": item.get("useful", False),
                "nodes": nodes,
                "facts": [],
            }
        )
    return fragments


def _retrieval_to_overlay_contexts(retrieval_contexts: list) -> list:
    """VDB 검색 결과를 overlay 호환 후보 리스트로 변환합니다."""
    return [
        {
            "evidence_block_id": ctx["evidence_block_id"],
            "page": ctx["page"],
            "page_id": ctx.get("page_id", ""),
            "source_document_id": ctx.get("source_document_id", ""),
            "source_pdf": ctx.get("source_pdf", ""),
            "source_pdf_name": ctx.get("source_pdf_name", ""),
            "source_page": ctx.get("source_page", 0),
            "candidate_nodes": ctx.get("retrieved_nodes", []),
            "candidate_hyperedges": ctx.get("retrieved_hyperedges", []),
        }
        for ctx in retrieval_contexts
    ]


def _results_to_overlay_patches(results: list) -> list:
    """enrichment 결과에서 SUPPORT/REINFORCE/DISCOVER를 overlay 패치로 변환합니다.

    useful=False인 항목은 제외합니다.
    페이지별로 그룹화하여 패치를 생성합니다.
    """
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


# ═══════════════════════════════════════════════════════════════════════════
# 아티팩트 출력
# ═══════════════════════════════════════════════════════════════════════════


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
    """모든 enrichment 아티팩트를 디스크에 저장합니다.

    저장 파일:
        - evidence_search_records.json: Phase 1 (검색 레코드)
        - retrieval_contexts.json:      Phase 2 (VDB 검색 결과)
        - enrichment_results.json:      Phase 3 (LLM enrichment 결과)
        - enrichment_overlay.json:      Phase 4 (overlay)
        - enriched_hypergraph.json:     최종 enriched graph
        - readable_enrichment.md:       사람이 읽기 쉬운 요약
    """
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
