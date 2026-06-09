"""Evidence + 그래프 context → LLM enrichment 통합 모듈.

각 evidence record에 대해 VDB 검색으로 가져온 그래프 context와 함께
LLM을 한 번 호출하여 다음을 수행합니다:

    1. Evidence에서 local node(개념) 추출 (출처: evidence)
    2. Local node를 기존 그래프 노드와 매칭
    3. 그래프 개선점을 3가지로 분류:
       - SUPPORT:   기존 하이퍼엣지의 evidence link 추가
       - REINFORCE: 기존 하이퍼엣지의 설명/점수 보강
       - DISCOVER:  새로운 하이퍼엣지 발견

데이터 흐름:
    evidence_records (Phase 1)
    + retrieval_contexts (Phase 2)
        → 페이지별 배치 분할 (12개씩)
        → LLM 호출 (enrich_evidence_graph_batch)
        → enrichment 결과 (support/reinforce/discoveries)
        → overlay.py에서 그래프에 적용

출처 추적 (Provenance):
    - evidence_text: 원본 문서에서 온 텍스트 (출처: evidence)
    - graph_context: VDB 검색으로 가져온 노드/엣지 (출처: graph)
    - local_nodes, support, reinforce, discoveries: LLM 판단 결과
"""

from __future__ import annotations

from typing import Any, Dict, List

from src.construction._logging import RunReport

from .utils import chunks, dedupe_payloads, records_by_page

# ═══════════════════════════════════════════════════════════════════════════
# 상수
# ═══════════════════════════════════════════════════════════════════════════

# LLM에 한번에 보낼 evidence 수
BATCH_EVIDENCE_COUNT = 12

# LLM에 전달할 후보 노드/엣지 수 제한 (토큰 비용 제어)
# TODO(ablation): cap 없으면 배치당 평균 ~246 노드 / ~109 엣지, 비용 ~$10+.
# 현재 값은 토큰 ~75% 절감. 60 vs 100 vs uncapped 비교 ablation 필요.
MAX_CANDIDATE_NODES = 60
MAX_CANDIDATE_HYPEREDGES = 40


# ═══════════════════════════════════════════════════════════════════════════
# 메인 함수
# ═══════════════════════════════════════════════════════════════════════════


def enrich_evidence_batch_with_graph(
    *,
    evidence_records: List[Dict[str, Any]],
    retrieval_contexts: List[Dict[str, Any]],
    model: str,
    report: RunReport,
) -> List[Dict[str, Any]]:
    """Evidence + 그래프 context → LLM enrichment.

    페이지별로 evidence를 배치 분할하고, 각 배치에 대해 LLM을 한 번 호출합니다.

    처리 흐름 (배치당):
        1. 배치 내 evidence들의 retrieval context 수집
        2. 후보 노드/엣지를 중복 제거 + retrieval_score로 정렬 + cap 적용
        3. LLM 호출 → support/reinforce/discoveries
        4. 출처(provenance) 메타데이터 첨부

    Args:
        evidence_records:   Phase 1의 검색 레코드
        retrieval_contexts: Phase 2의 그래프 context
        model:              LLM 모델명
        report:             실행 로그 기록용

    Returns:
        List[dict] — enrichment 결과 리스트:
            [{
                "evidence_block_id": "eb_000001",
                "page": 1,
                "type": "text",
                "useful": true,
                "evidence_text": "...",           ← 출처: evidence
                "local_nodes": [...],             ← LLM이 추출한 개념
                "graph_context": {...},           ← 출처: graph (VDB 검색)
                "support": [...],                 ← 기존 엣지 link 추가
                "reinforce": [...],               ← 기존 엣지 보강
                "discoveries": [...]              ← 새 엣지 발견
            }]
    """
    from .llm import enrich_evidence_graph_batch

    # evidence_block_id → retrieval context 매핑
    context_by_id = {ctx["evidence_block_id"]: ctx for ctx in retrieval_contexts}
    # retrieval context가 있는 evidence만 처리
    enrichable = [
        record
        for record in evidence_records
        if record["id"] in context_by_id
    ]

    all_results: List[Dict[str, Any]] = []

    # 페이지별로 그룹화 → 배치 분할
    for page, page_records in records_by_page(enrichable).items():
        batches = list(chunks(page_records, BATCH_EVIDENCE_COUNT))

        for batch_index, batch in enumerate(batches, start=1):
            enrich_items = []
            batch_node_ids = set()     # 이 배치에서 참조하는 모든 노드 ID
            batch_edge_ids = set()     # 이 배치에서 참조하는 모든 엣지 ID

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
                        "page_id": record.get("page_id", ""),
                        "source_document_id": record.get("source_document_id", ""),
                        "source_pdf": record.get("source_pdf", ""),
                        "source_pdf_name": record.get("source_pdf_name", ""),
                        "source_page": record.get("source_page", 0),
                        "type": record["type"],
                        # 출처: evidence (원본 문서 텍스트)
                        "evidence_text": record["text"],
                        # 출처: graph (VDB 검색 결과)
                        "candidate_node_ids": candidate_node_ids,
                        "candidate_hyperedge_ids": candidate_edge_ids,
                    }
                )
            if not enrich_items:
                continue

            # 배치 수준 후보 집합 구축 (중복 제거)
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

            # 토큰 비용 제어: retrieval_score 순으로 정렬 후 cap 적용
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

            # LLM 호출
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

            # 출처(provenance) 메타데이터 첨부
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


# ═══════════════════════════════════════════════════════════════════════════
# 출처(provenance) 메타데이터 첨부
# ═══════════════════════════════════════════════════════════════════════════


def _attach_provenance(
    *,
    raw_items: list,
    enrich_items: List[Dict[str, Any]],
    context_by_id: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """LLM 결과에 출처(provenance) 메타데이터를 첨부합니다.

    각 결과에는 3가지 출처가 명확히 구분됩니다:
        - evidence_text: 원본 문서에서 온 텍스트 (출처: evidence)
        - graph_context: VDB 검색으로 가져온 노드/엣지 ID (출처: graph)
        - support/reinforce/discoveries: LLM 판단 결과 (출처: LLM)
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
                "page_id": input_item.get("page_id", ""),
                "source_document_id": input_item.get("source_document_id", ""),
                "source_pdf": input_item.get("source_pdf", ""),
                "source_pdf_name": input_item.get("source_pdf_name", ""),
                "source_page": input_item.get("source_page", 0),
                "type": input_item["type"],
                "useful": raw.get("useful", False),
                # 출처: evidence (원본 문서 텍스트)
                "evidence_text": input_item["evidence_text"],
                # 출처: LLM이 evidence에서 추출한 개념
                "local_nodes": raw.get("local_nodes", []),
                # 출처: graph (VDB 검색)
                "graph_context": {
                    "retrieved_node_ids": [
                        n["id"] for n in ctx.get("retrieved_nodes", [])
                    ],
                    "retrieved_hyperedge_ids": [
                        e["id"] for e in ctx.get("retrieved_hyperedges", [])
                    ],
                },
                # 출처: LLM 판단 (evidence + graph 모두 고려)
                "support": raw.get("support", []),
                "reinforce": raw.get("reinforce", []),
                "discoveries": raw.get("discoveries", []),
            }
        )
    return results
