"""Evidence Block과 그래프를 연결하기 위한 검색 모듈.

Enrichment의 첫 두 단계를 담당합니다:

Phase 1: Evidence Block → 검색 가능한 텍스트 레코드 변환
    각 evidence block의 텍스트(docling + ocr + vlm + table)를 합쳐
    하나의 검색 쿼리 텍스트로 만듭니다.
    너무 짧거나(20자 미만) 의미 없는(page_header/footer) evidence는 제외합니다.

Phase 2: 각 evidence 레코드에 대해 그래프에서 관련 노드/엣지 검색
    VDB 벡터 검색 + 그래프 확장으로 관련 context를 가져옵니다.
    LLM 호출 없이 순수하게 임베딩 기반입니다.

데이터 흐름:
    evidence_blocks.json
      → build_evidence_search_records()        ← 검색 텍스트 생성
      → retrieve_graph_contexts_for_evidence()  ← VDB 검색 + 확장
      → [{"evidence_block_id": ..., "retrieved_nodes": [...], "retrieved_hyperedges": [...]}]
      → 다음 단계(LLM contextualize)에서 사용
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

# ═══════════════════════════════════════════════════════════════════════════
# 상수
# ═══════════════════════════════════════════════════════════════════════════

# Evidence 텍스트 최소 길이: 이보다 짧으면 검색에서 제외.
# TODO(ablation): 20자 기준은 경험적 수치. DLA가 이미 의미 단위로 분할하므로
# 짧은 evidence도 figure/item reference 등 유용할 수 있음.
# 추후 10, 0(제거) 등과 비교 ablation 필요. (see known_limitations.md #2)
MIN_EVIDENCE_TEXT_CHARS = 20

# page_header, page_footer는 구조적 요소로 의미 있는 evidence가 아님
SKIP_EVIDENCE_TYPES = {"page_header", "page_footer"}

# Retrieval 파라미터 (VDB 검색 + 그래프 확장)
RETRIEVAL_TOP_NODES_PER_ENTITY = 8       # entity당 최대 노드 후보 수
RETRIEVAL_NODE_SCORE_THRESHOLD = 0.3     # 유사도 임계값
RETRIEVAL_TOP_HYPEREDGES = 8             # 직접 검색 하이퍼엣지 수
RETRIEVAL_MAX_EXPANDED_HYPEREDGES = 16   # 확장 후 최대 엣지 수
RETRIEVAL_MAX_EXPANDED_NODES = 24        # 확장 후 최대 노드 수
RETRIEVAL_FULL_QUERY_NODE_TOP_K = 5      # 전체 쿼리 벡터 검색 top-k


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1: Evidence Block → 검색 레코드 변환
# ═══════════════════════════════════════════════════════════════════════════


def build_evidence_search_records(blocks: List[EvidenceBlock]) -> List[Dict[str, Any]]:
    """Evidence Block들을 검색 가능한 텍스트 레코드로 변환합니다.

    필터링:
        - page_header, page_footer 유형 제외
        - 텍스트가 20자 미만인 evidence 제외

    Args:
        blocks: EvidenceBlock 리스트

    Returns:
        List[dict] — 검색 레코드:
            [{"id": "eb_000001", "page": 1, "type": "text", "text": "..."}, ...]
    """
    records = []
    for block in blocks:
        if block.type in SKIP_EVIDENCE_TYPES:
            continue
        # docling + table + ocr + vlm 텍스트를 합침
        search_text = _evidence_search_text(block)
        if len(search_text) < MIN_EVIDENCE_TEXT_CHARS:
            continue
        records.append(
            {
                "id": block.id,
                "page": block.page,
                "page_id": block.page_id,
                "source_document_id": block.source_document_id,
                "source_pdf": block.source_pdf,
                "source_pdf_name": block.source_pdf_name,
                "source_page": block.source_page,
                "type": block.type,
                "text": search_text,
            }
        )
    return records


def _evidence_search_text(block: EvidenceBlock) -> str:
    """evidence block의 모든 텍스트 소스를 합칩니다.

    우선순위: docling > table > ocr > vlm
    빈 소스는 건너뛰고, 줄바꿈으로 연결한 뒤 공백을 정규화합니다.
    """
    parts = [
        block.raw.docling_text,
        block.raw.table_text,
        block.raw.ocr_text,
        block.raw.vlm_text,
    ]
    return clean_text("\n".join(part for part in parts if part and part.strip()))


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2: VDB 검색으로 그래프 context 수집
# ═══════════════════════════════════════════════════════════════════════════


def retrieve_graph_contexts_for_evidence(
    *,
    evidence_records: List[Dict[str, Any]],
    graph: SemanticHyperGraph,
    vector_store: NanoVectorStore,
    report: RunReport,
) -> List[Dict[str, Any]]:
    """각 evidence 레코드에 대해 관련 그래프 노드/엣지를 VDB 검색합니다.

    LLM 호출 없이 순수하게 임베딩 기반으로 동작합니다:
    1. evidence 텍스트 → SpaCy noun phrase 추출
    2. noun phrase → VDB 노드/엣지 벡터 검색
    3. 검색된 노드/엣지 → 그래프 구조로 확장

    Args:
        evidence_records: Phase 1에서 생성된 검색 레코드 리스트
        graph:            SemanticHyperGraph 인스턴스
        vector_store:     nano-vectordb 인스턴스
        report:           실행 로그 기록용

    Returns:
        List[dict] — 각 evidence에 대한 그래프 context:
            [{
                "evidence_block_id": "eb_000001",
                "page": 1,
                "query_text": "...",
                "retrieved_nodes": [
                    {"id": "n_001", "name": "GNN", "retrieval_score": 0.85, ...}
                ],
                "retrieved_hyperedges": [
                    {"id": "he_001", "description": "...", "nodes": [...], ...}
                ],
                "diagnostics": {
                    "retrieved_node_count": 3,
                    "retrieved_hyperedge_count": 2,
                }
            }]
    """
    graph_dict = graph.to_dict()
    contexts: List[Dict[str, Any]] = []
    total = len(evidence_records)

    for idx, record in enumerate(evidence_records, start=1):
        evidence_id = record["id"]
        page = record["page"]
        query_text = record["text"]

        # 진행률 출력 (매 50개마다)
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

        # retrieve() 결과를 enrichment용 context 구조로 변환
        retrieved_nodes = [
            {
                "id": node["node_id"],
                "name": node.get("name", ""),
                "aliases": node.get("aliases", []),
                "description": node.get("description", ""),
                "pages": node.get("pages", []),
                "source_pages": node.get("source_pages", []),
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
                "source_pages": edge.get("source_pages", []),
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
                "page_id": record.get("page_id", ""),
                "source_document_id": record.get("source_document_id", ""),
                "source_pdf": record.get("source_pdf", ""),
                "source_pdf_name": record.get("source_pdf_name", ""),
                "source_page": record.get("source_page", 0),
                "query_text": query_text,
                "retrieved_nodes": retrieved_nodes,
                "retrieved_hyperedges": retrieved_hyperedges,
                "diagnostics": {
                    "retrieved_node_count": len(retrieved_nodes),
                    "retrieved_hyperedge_count": len(retrieved_hyperedges),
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


# ═══════════════════════════════════════════════════════════════════════════
# VDB 로드
# ═══════════════════════════════════════════════════════════════════════════


def load_vector_store_for_graph(
    hypergraph_path: str | Path,
    graph: SemanticHyperGraph,
) -> NanoVectorStore:
    """하이퍼그래프에 대한 nano-vectordb를 로드합니다.

    VDB 디렉토리(vdb/)에 manifest.json이 있으면 거기서 로드하고,
    없으면 그래프에서 자동으로 빌드합니다.

    Args:
        hypergraph_path: semantic_hypergraph.json 경로
        graph:           SemanticHyperGraph 인스턴스

    Returns:
        NanoVectorStore — 로드된 벡터 저장소
    """
    hypergraph_path = Path(hypergraph_path)
    vdb_dir = hypergraph_path.parent / "vdb"
    manifest_path = vdb_dir / "manifest.json"

    if manifest_path.exists():
        return NanoVectorStore.from_manifest(manifest_path)

    # manifest가 없으면 그래프에서 자동 빌드
    from src.tools.embedding import build_nano_vdb_from_graph
    return build_nano_vdb_from_graph(
        graph_dict=graph.to_dict(),
        artifact_dir=vdb_dir,
    )
