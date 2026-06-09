"""페이지 텍스트에서 Semantic HyperGraph를 구축하는 메인 빌더 모듈.

이 모듈은 파이프라인의 두 번째 단계(Stage 2-1: HyperGraph Construction)를 담당합니다.

전체 처리 흐름 (페이지 단위 반복):
    1. 이전 페이지에서 구축된 그래프를 VDB로 검색 → retrieval_context
    2. 페이지 텍스트 + retrieval_context를 LLM에 전달 → JSON extraction
    3. LLM 응답을 파싱하여 노드/엣지를 기존 그래프에 병합
    4. 새로 추가된 노드/엣지를 VDB에 upsert
    5. 모든 페이지 처리 후 최종 출력물 저장

출력 파일:
    data/hypergraphs/<document_id>/
      ├── semantic_hypergraph.json       ← 핵심: 전체 노드 + 하이퍼엣지
      ├── bipartite_hypergraph.json      ← 이분 그래프 뷰 (인접 리스트)
      ├── entity_vector_records.json     ← 노드 VDB 레코드
      ├── hyperedge_vector_records.json  ← 하이퍼엣지 VDB 레코드
      ├── readable_hypergraph.md         ← 사람이 읽을 수 있는 마크다운
      ├── vdb/                           ← nano-vectordb 파일
      │   ├── vdb_entities.json
      │   └── vdb_hyperedges.json
      └── raw_extractions/              ← 페이지별 LLM 원본 응답
          ├── page_0001.json
          ├── page_0002.json
          └── ...
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from src.tools.embedding import NanoVectorStore
from src.tools.retrieval import retrieve
from src.construction._logging import RunReport

from .llm import extract_hypergraph_fragment
from .models import (
    HYPEREDGE_TYPES,
    HyperEdge,
    HyperGraphNode,
    SemanticHyperGraph,
)
from .source import PageText, load_page_texts


# ═══════════════════════════════════════════════════════════════════════════
# 메인 빌드 함수
# ═══════════════════════════════════════════════════════════════════════════


def build_hypergraph_from_parsed_pages(
    parsed_dir: str | Path,
    output_dir: str | Path,
    model: str,
    embedding_model: str | None = None,
) -> Path:
    """파싱된 페이지 텍스트에서 Semantic HyperGraph를 구축합니다.

    각 페이지를 순차적으로 처리하며:
    1. VDB로 기존 그래프에서 관련 노드/엣지를 검색
    2. LLM으로 새 노드/엣지를 추출
    3. reuse_node_id 메커니즘으로 기존 노드 재사용 (중복 방지)
    4. 새 노드/엣지를 그래프와 VDB에 추가

    Args:
        parsed_dir:      파싱 결과 디렉토리 (예: data/parsed_pages/20_gnn_1_769c1133fcfe)
        output_dir:      출력 디렉토리 (예: data/hypergraphs)
        model:           LLM 모델명
        embedding_model: 임베딩 모델명 (VDB용)

    Returns:
        Path — semantic_hypergraph.json 경로
    """
    parsed_root = Path(parsed_dir)
    document_id = parsed_root.name  # 디렉토리 이름 = document_id
    output_root = Path(output_dir) / document_id
    # raw_extractions/ 디렉토리 초기화 (기존 파일 삭제)
    raw_output_dir = _prepare_raw_output_dir(output_root)
    # 실행 로그 기록용 리포터
    report = RunReport(output_root, "Semantic HyperGraph Construction")

    # 모든 페이지의 텍스트를 로드 (빈 페이지는 자동 제외)
    pages = load_page_texts(parsed_root)
    # 빈 그래프로 시작
    graph = SemanticHyperGraph(document_id=document_id)
    # nano-vectordb 벡터 저장소 초기화 (노드/하이퍼엣지 검색용)
    vector_store = _make_vector_store(
        document_id=document_id,
        output_root=output_root,
        embedding_model=embedding_model or os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3"),
    )

    print(
        f"Building Semantic HyperGraph: document={document_id}, "
        f"pages={len(pages)}, model={model}, retrieval=nano",
        flush=True,
    )

    # ── 페이지 반복 처리 ─────────────────────────────────────────────
    for page_index, page in enumerate(pages, start=1):
        started_at = time.monotonic()

        # Step 1: VDB에서 현재 페이지 텍스트와 관련된 기존 노드/엣지 검색
        # → LLM에 "이 노드들은 이미 있으니 reuse_node_id로 재사용해" 라고 전달
        retrieval_context = _retrieve_existing_context(
            graph=graph,
            vector_store=vector_store,
            page=page,
        )
        # retrieval된 노드 ID 집합 (LLM이 이 ID만 reuse할 수 있음)
        candidate_node_ids = {
            node["node_id"] for node in (retrieval_context or {}).get("nodes", [])
        }
        print(
            f"[{page_index}/{len(pages)}] {page.id}: "
            f"calling LLM ({len(page.text):,} chars, "
            f"candidate_nodes={len(candidate_node_ids)})",
            flush=True,
        )

        # Step 2: LLM 호출 → 하이퍼그래프 fragment 추출
        try:
            extraction = extract_hypergraph_fragment(
                text=page.text,
                page_number=page.page_number,
                source_id=page.source_id,
                model=model,
                retrieval_context=retrieval_context,
            )
        except Exception as error:
            # LLM 호출 실패 → 해당 페이지를 건너뛰고 에러 기록
            elapsed = time.monotonic() - started_at
            print(
                f"[{page_index}/{len(pages)}] {page.id}: "
                f"LLM failed after {elapsed:.1f}s; page skipped",
                flush=True,
            )
            report.error(
                stage="hypergraph_extraction",
                item_id=page.id,
                error=error,
                handled=True,
                page_number=page.page_number,
                elapsed_seconds=round(elapsed, 3),
            )
            _write_raw_extraction_error(raw_output_dir, page, error)
            continue

        elapsed = time.monotonic() - started_at
        extracted_hyperedges = extraction.get("hyperedges", [])
        extracted_count = (
            len(extracted_hyperedges)
            if isinstance(extracted_hyperedges, list)
            else "invalid"
        )
        print(
            f"[{page_index}/{len(pages)}] {page.id}: "
            f"LLM returned {extracted_count} hyperedges in {elapsed:.1f}s",
            flush=True,
        )

        # Step 3: LLM 응답을 기존 그래프에 병합
        node_count_before = len(graph.nodes)
        edge_count_before = len(graph.hyperedges)
        # LLM 원본 응답을 raw_extractions/에 저장 (디버깅용)
        _write_raw_extraction(raw_output_dir, page, extraction)
        try:
            warnings = _merge_extraction_into_graph(
                graph,
                page,
                extraction,
                candidate_node_ids,
                vector_store,
            )
        except Exception as error:
            # 병합 실패 → 원본 응답은 저장됨, 해당 페이지 건너뜀
            print(
                f"[{page_index}/{len(pages)}] {page.id}: "
                "merge failed; page extraction saved but skipped",
                flush=True,
            )
            report.error(
                stage="hypergraph_merge",
                item_id=page.id,
                error=error,
                handled=True,
                page_number=page.page_number,
            )
            continue

        # 병합 중 발생한 경고 기록
        for warning in warnings:
            warning_details = dict(warning)
            warning_message = warning_details.pop("message")
            report.warning(
                stage="hypergraph_merge",
                item_id=page.id,
                message=warning_message,
                page_number=page.page_number,
                **warning_details,
            )
        print(
            f"[{page_index}/{len(pages)}] {page.id}: "
            f"graph nodes {node_count_before}->{len(graph.nodes)}, "
            f"hyperedges {edge_count_before}->{len(graph.hyperedges)}",
            flush=True,
        )
        report.success(
            stage="hypergraph_extraction",
            item_id=page.id,
            message="Page extracted and merged.",
            page_number=page.page_number,
            elapsed_seconds=round(elapsed, 3),
            hyperedges_returned=extracted_count,
            nodes_added=len(graph.nodes) - node_count_before,
            hyperedges_added=len(graph.hyperedges) - edge_count_before,
            retrieved_candidate_nodes=len(candidate_node_ids),
            retrieved_candidate_hyperedges=len(
                (retrieval_context or {}).get("hyperedges", [])
            ),
            warnings=len(warnings),
        )

    # ── 최종 유효성 검사 ──────────────────────────────────────────────
    try:
        graph.validate()
    except Exception as error:
        report.error(
            stage="hypergraph_validation",
            item_id=document_id,
            error=error,
            handled=False,
            nodes=len(graph.nodes),
            hyperedges=len(graph.hyperedges),
        )
        report.write_summary()
        raise

    # ── 출력 파일 저장 ────────────────────────────────────────────────
    print(f"Writing outputs under: {output_root}", flush=True)

    # 핵심 출력: semantic_hypergraph.json
    graph_path = output_root / "semantic_hypergraph.json"
    graph.save(graph_path)

    # 이분 그래프 뷰 (retrieval용 인접 리스트)
    bipartite_path = output_root / "bipartite_hypergraph.json"
    _write_json(graph.to_bipartite_dict(), bipartite_path)

    # VDB 레코드 (노드/하이퍼엣지 벡터 검색용)
    entity_vector_records_path = output_root / "entity_vector_records.json"
    _write_json(graph.to_entity_vector_records_dict(), entity_vector_records_path)

    hyperedge_vector_records_path = output_root / "hyperedge_vector_records.json"
    _write_json(graph.to_hyperedge_vector_records_dict(), hyperedge_vector_records_path)

    # nano-vectordb 파일 저장
    vector_store.write_artifacts(graph.to_dict(), output_root / "vdb")

    # 사람이 읽을 수 있는 마크다운
    readable_path = output_root / "readable_hypergraph.md"
    _write_text(graph.to_readable_markdown(), readable_path)

    print(
        f"Done: nodes={len(graph.nodes)}, hyperedges={len(graph.hyperedges)}",
        flush=True,
    )
    report.write_summary()

    return graph_path


# ═══════════════════════════════════════════════════════════════════════════
# LLM 추출 결과 → 그래프 병합
# ═══════════════════════════════════════════════════════════════════════════


def _merge_extraction_into_graph(
    graph: SemanticHyperGraph,
    page: PageText,
    extraction: Dict[str, Any],
    candidate_node_ids: Set[str],
    vector_store: Any | None = None,
) -> List[Dict[str, Any]]:
    """LLM이 추출한 하이퍼그래프 fragment를 기존 그래프에 병합합니다.

    처리 흐름 (하이퍼엣지 하나당):
        1. LLM 응답의 각 hyperedge에서 nodes를 순회
        2. 각 node에 reuse_node_id가 있으면 기존 노드와 병합 (aliases, pages 합침)
        3. reuse_node_id가 없으면 새 노드 생성
        4. 유효한 노드가 2개 이상이면 하이퍼엣지 생성
        5. 새 노드/엣지를 VDB에 upsert

    Args:
        graph:              현재까지 구축된 그래프
        page:               현재 페이지 정보
        extraction:         LLM 응답 JSON {"hyperedges": [...]}
        candidate_node_ids: VDB에서 검색된 후보 노드 ID 집합
                            (LLM은 이 ID만 reuse할 수 있음)
        vector_store:       nano-vectordb 인스턴스

    Returns:
        List[dict] — 병합 중 발생한 경고 목록 (유효하지 않은 노드/엣지 건너뜀 등)
    """
    warnings: List[Dict[str, Any]] = []
    hyperedges = extraction.get("hyperedges", [])
    if not isinstance(hyperedges, list):
        raise ValueError(f"Extraction for {page.id} must contain a hyperedges list.")

    for edge_index, item in enumerate(hyperedges):
        # 유효성 검사: hyperedge가 dict인지, nodes가 list인지 확인
        if not isinstance(item, dict):
            warnings.append(
                {
                    "edge_index": edge_index,
                    "message": "Skipped non-object hyperedge item.",
                    "value_type": type(item).__name__,
                }
            )
            continue

        node_items = item.get("nodes", [])
        if not isinstance(node_items, list):
            warnings.append(
                {
                    "edge_index": edge_index,
                    "message": "Skipped hyperedge with non-list nodes.",
                    "value_type": type(node_items).__name__,
                }
            )
            continue

        # 각 노드를 그래프에 추가하거나 기존 노드와 병합
        edge_nodes = []       # 이 하이퍼엣지에 연결될 노드 ID 리스트
        seen_node_ids = set()  # 같은 엣지 내 노드 중복 방지

        for node_index_value, node_data in enumerate(node_items):
            # 유효하지 않은 노드 건너뜀
            if not isinstance(node_data, dict) or not _clean_text(node_data.get("name", "")):
                warnings.append(
                    {
                        "edge_index": edge_index,
                        "node_index": node_index_value,
                        "message": "Skipped invalid node item.",
                    }
                )
                continue

            # reuse_node_id 검증: retrieval 후보에 없는 ID는 무시
            reuse_node_id = _clean_text(node_data.get("reuse_node_id", ""))
            if reuse_node_id and reuse_node_id not in candidate_node_ids:
                warnings.append(
                    {
                        "edge_index": edge_index,
                        "node_index": node_index_value,
                        "message": "Ignored reuse_node_id outside retrieved candidates.",
                        "reuse_node_id": reuse_node_id,
                    }
                )

            # 노드 생성 또는 기존 노드와 병합
            node = _node_from_extracted_data(
                graph,
                node_data,
                page,
                candidate_node_ids,
                vector_store,
            )
            # 같은 엣지 내에서 중복 노드 참조 방지
            if node.id not in seen_node_ids:
                edge_nodes.append(node.id)
                seen_node_ids.add(node.id)

        # 하이퍼엣지는 최소 2개 노드가 필요
        if len(edge_nodes) < 2:
            warnings.append(
                {
                    "edge_index": edge_index,
                    "message": "Skipped hyperedge with fewer than two valid nodes.",
                }
            )
            continue

        # 하이퍼엣지 생성 및 그래프에 추가
        try:
            edge = _edge_from_extracted_data(
                graph=graph,
                data=item,
                page=page,
                node_ids=edge_nodes,
            )
        except Exception as error:
            warnings.append(
                {
                    "edge_index": edge_index,
                    "message": "Skipped invalid hyperedge.",
                    "error": str(error),
                }
            )
            continue
        graph.add_hyperedge(edge)
        # 새 하이퍼엣지를 VDB에 추가
        if vector_store is not None:
            vector_store.upsert_hyperedge(_edge_dict(edge))
    return warnings


# ═══════════════════════════════════════════════════════════════════════════
# 노드 생성 / 병합
# ═══════════════════════════════════════════════════════════════════════════


def _node_from_extracted_data(
    graph: SemanticHyperGraph,
    data: Dict[str, Any],
    page: PageText,
    candidate_node_ids: Set[str],
    vector_store: Any | None = None,
) -> HyperGraphNode:
    """LLM이 추출한 노드 데이터를 그래프에 추가하거나 기존 노드와 병합합니다.

    reuse_node_id가 유효하면 기존 노드와 병합:
        - aliases 합침
        - pages 합침
        - 더 높은 score의 description 사용
    reuse_node_id가 없으면 새 노드 생성.

    Args:
        graph:              현재 그래프
        data:               LLM 응답의 노드 데이터
                            {"name": ..., "aliases": [...], "reuse_node_id": ..., "score": ...}
        page:               현재 페이지
        candidate_node_ids: VDB 검색 후보 노드 ID 집합
        vector_store:       VDB 인스턴스

    Returns:
        HyperGraphNode — 새로 생성되었거나 병합된 노드
    """
    name = _clean_text(data["name"])
    aliases = _clean_aliases(data.get("aliases", []), name)
    score = _normalize_score(data.get("score", 0.0))

    # reuse_node_id 확인: 후보에 있고 그래프에 존재하면 기존 노드 사용
    reuse_node_id = _clean_text(data.get("reuse_node_id", ""))
    existing = None
    if reuse_node_id and reuse_node_id in candidate_node_ids:
        existing = graph.get_node(reuse_node_id)

    # LLM이 추출한 노드 데이터로 임시 노드 객체 생성
    incoming = HyperGraphNode(
        id=existing.id if existing else _next_node_id(graph),
        name=name,
        aliases=aliases,
        description=_clean_text(data.get("description", "")),
        pages=[page.page_number],
        source=[page.source_key],
        source_pages=[_source_location(page)],
        score=score,
    )

    if existing is None:
        # 새 노드 → 그래프 + VDB에 추가
        graph.add_node(incoming)
        if vector_store is not None:
            vector_store.upsert_node(_node_dict(incoming))
        return incoming

    # 기존 노드와 병합 (aliases, pages, description, score 업데이트)
    _merge_node(existing, incoming)
    if vector_store is not None:
        vector_store.upsert_node(_node_dict(existing))
    return existing


# ═══════════════════════════════════════════════════════════════════════════
# VDB retrieval — 기존 그래프 검색
# ═══════════════════════════════════════════════════════════════════════════


def _retrieve_existing_context(
    *,
    graph: SemanticHyperGraph,
    vector_store: Any,
    page: PageText,
) -> Dict[str, Any] | None:
    """현재 페이지 텍스트로 기존 그래프에서 관련 노드/엣지를 VDB 검색합니다.

    첫 페이지(그래프가 비어있을 때)에는 None을 반환합니다.

    검색 결과는 LLM 프롬프트에 "candidate nodes for reuse"로 전달되어,
    LLM이 동일한 entity를 다시 추출하지 않고 기존 노드를 재사용하도록 유도합니다.

    Args:
        graph:        현재까지 구축된 그래프
        vector_store: nano-vectordb 인스턴스
        page:         현재 페이지

    Returns:
        dict — retrieve()의 반환값 (nodes, hyperedges) 또는 None
    """
    clean_sentences = _split_sentences(page.text)
    if not graph.nodes:
        return None

    # 문장별로 retrieve → 결과를 하나의 dict로 병합 (중복 제거)
    all_nodes: Dict[str, Dict[str, Any]] = {}   # node_id → node (highest score wins)
    all_edges: Dict[str, Dict[str, Any]] = {}   # edge_id → edge (highest score wins)

    graph_dict = graph.to_dict()
    for sentence in clean_sentences:
        result = retrieve(
            query=sentence,
            graph=graph_dict,
            vector_store=vector_store,
            top_nodes_per_entity=8,
            node_score_threshold=0.3,
            top_hyperedges=6,
            max_expanded_hyperedges=16,
            max_expanded_nodes=24,
        )
        for node in result.get("nodes", []):
            nid = node.get("node_id") or node.get("id", "")
            existing = all_nodes.get(nid)
            if existing is None or node.get("retrieval_score", 0) > existing.get("retrieval_score", 0):
                all_nodes[nid] = node
        for edge in result.get("hyperedges", []):
            eid = edge.get("hyperedge_id") or edge.get("id", "")
            existing = all_edges.get(eid)
            if existing is None or edge.get("retrieval_score", 0) > existing.get("retrieval_score", 0):
                all_edges[eid] = edge

    if not all_nodes and not all_edges:
        return None

    return {
        "nodes": sorted(all_nodes.values(), key=lambda n: n.get("retrieval_score", 0), reverse=True),
        "hyperedges": sorted(all_edges.values(), key=lambda e: e.get("retrieval_score", 0), reverse=True),
    }


def _split_sentences(text: str) -> List[str]:
    """페이지 텍스트를 문장 단위로 분리합니다.

    문장 단위 retrieval을 통해 더 specific한 entity로
    기존 그래프 노드를 검색할 수 있도록 합니다.
    """
    normalized_text = _clean_text(text)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", normalized_text)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]



def _make_vector_store(
    *,
    document_id: str,
    output_root: Path,
    embedding_model: str,
) -> Any:
    """nano-vectordb 벡터 저장소를 초기화합니다.

    새 문서 구축 시 기존 VDB를 리셋(초기화)합니다.

    Returns:
        NanoVectorStore — 초기화된 벡터 저장소 인스턴스
    """
    store = NanoVectorStore.create_for_document(
        document_id=document_id,
        artifact_dir=output_root / "vdb",
        embedding_model=embedding_model,
    )
    store.reset_document()
    return store


# ═══════════════════════════════════════════════════════════════════════════
# dict 변환 (VDB upsert용)
# ═══════════════════════════════════════════════════════════════════════════


def _node_dict(node: HyperGraphNode) -> Dict[str, Any]:
    """노드를 VDB upsert용 dict로 변환합니다."""
    return {
        "id": node.id,
        "name": node.name,
        "aliases": node.aliases,
        "description": node.description,
        "pages": node.pages,
        "source": node.source,
        "source_pages": node.source_pages,
        "score": node.score,
    }


def _edge_dict(edge: HyperEdge) -> Dict[str, Any]:
    """하이퍼엣지를 VDB upsert용 dict로 변환합니다."""
    return {
        "id": edge.id,
        "type": edge.type,
        "description": edge.description,
        "nodes": edge.nodes,
        "pages": edge.pages,
        "source": edge.source,
        "source_pages": edge.source_pages,
        "score": edge.score,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 하이퍼엣지 / 노드 생성 헬퍼
# ═══════════════════════════════════════════════════════════════════════════


def _edge_from_extracted_data(
    graph: SemanticHyperGraph,
    data: Dict[str, Any],
    page: PageText,
    node_ids: List[str],
) -> HyperEdge:
    """LLM 응답에서 하이퍼엣지 객체를 생성합니다.

    Args:
        graph:    현재 그래프 (다음 ID 계산용)
        data:     LLM 응답의 하이퍼엣지 데이터
        page:     현재 페이지
        node_ids: 연결할 노드 ID 리스트 (최소 2개)

    Returns:
        HyperEdge — 새로 생성된 하이퍼엣지
    """
    edge_type = data["type"]
    if edge_type not in HYPEREDGE_TYPES:
        raise ValueError(f"Unsupported hyperedge type from LLM: {edge_type}")

    return HyperEdge(
        id=_next_hyperedge_id(graph),
        type=edge_type,
        description=_clean_text(data.get("description", "")),
        nodes=node_ids,
        pages=[page.page_number],
        source=[page.source_key],
        source_pages=[_source_location(page)],
        score=_normalize_score(data.get("score", 0.0)),
    )


def _merge_node(existing: HyperGraphNode, incoming: HyperGraphNode) -> None:
    """기존 노드에 새 페이지에서 추출된 정보를 병합합니다.

    병합 규칙:
        - aliases: 기존 + 신규 합침 (이름이 다르면 incoming.name도 추가)
        - pages: 합집합 (정렬)
        - description: 더 높은 score의 description 사용
        - score: 둘 중 큰 값

    Args:
        existing: 그래프에 이미 있는 노드 (이 객체가 직접 수정됨)
        incoming: 새로 추출된 노드 데이터
    """
    # aliases 합치기 (incoming의 이름이 다르면 별칭으로 추가)
    alias_candidates = [*existing.aliases, *incoming.aliases]
    if incoming.name.lower() != existing.name.lower():
        alias_candidates.append(incoming.name)

    existing.aliases = _clean_aliases(alias_candidates, existing.name)
    # pages 합집합
    existing.pages = sorted(set(existing.pages) | set(incoming.pages))
    existing.source = sorted(set(existing.source) | set(incoming.source))
    existing.source_pages = _merge_source_pages(existing.source_pages, incoming.source_pages)

    # 더 높은 score의 description 사용
    if incoming.description and (
        not existing.description or incoming.score > existing.score
    ):
        existing.description = incoming.description
    existing.score = max(existing.score, incoming.score)


# ═══════════════════════════════════════════════════════════════════════════
# 텍스트 정규화 유틸리티
# ═══════════════════════════════════════════════════════════════════════════


def _clean_text(value: Any) -> str:
    """공백을 정규화합니다 (연속 공백 → 단일 공백, 양쪽 공백 제거)."""
    return re.sub(r"\s+", " ", str(value)).strip()


def _clean_aliases(values: Any, name: str) -> List[str]:
    """별칭 리스트를 정리합니다.

    - 대표 이름과 동일한 별칭 제거
    - 빈 문자열 제거
    - 대소문자 무시 중복 제거

    Args:
        values: 원본 별칭 리스트
        name:   대표 이름 (이것과 동일한 별칭은 제거)

    Returns:
        List[str] — 정리된 별칭 리스트
    """
    if not isinstance(values, list):
        return []

    aliases = []
    seen = set()
    normalized_name = name.lower()
    for value in values:
        alias = _clean_text(value)
        if not alias:
            continue
        if alias.lower() == normalized_name:
            continue
        key = alias.lower()
        if key not in seen:
            aliases.append(alias)
            seen.add(key)
    return aliases


# ═══════════════════════════════════════════════════════════════════════════
# ID 생성
# ═══════════════════════════════════════════════════════════════════════════


def _next_node_id(graph: SemanticHyperGraph) -> str:
    """다음 노드 ID를 생성합니다 (예: "n_000042")."""
    return f"n_{len(graph.nodes) + 1:06d}"


def _next_hyperedge_id(graph: SemanticHyperGraph) -> str:
    """다음 하이퍼엣지 ID를 생성합니다 (예: "h_000042")."""
    return f"h_{len(graph.hyperedges) + 1:06d}"


def _source_location(page: PageText) -> Dict[str, Any]:
    """PageText에서 source 추적 메타데이터를 추출합니다."""
    return page.source_location


def _merge_source_pages(
    existing: List[Dict[str, Any]],
    incoming: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """source_pages를 중복 없이 병합합니다."""
    merged: List[Dict[str, Any]] = []
    seen = set()
    for item in [*existing, *incoming]:
        key = (
            item.get("source_document_id", ""),
            item.get("source_page", item.get("page", 0)),
            item.get("page", 0),
        )
        if key in seen:
            continue
        merged.append(dict(item))
        seen.add(key)
    return merged


# ═══════════════════════════════════════════════════════════════════════════
# 파일 I/O
# ═══════════════════════════════════════════════════════════════════════════


def _write_raw_extraction(
    output_dir: Path,
    page: PageText,
    extraction: Dict[str, Any],
) -> Path:
    """LLM 원본 응답을 JSON 파일로 저장합니다 (디버깅/검증용).

    저장 경로: raw_extractions/page_0001.json
    """
    path = output_dir / f"{page.id}.json"
    _write_json(
        {
            "page_id": page.id,
            "page_number": page.page_number,
            "source": page.source_location,
            "source_text_path": str(page.text_path),
            "extraction": extraction,
        },
        path,
    )
    return path


def _write_raw_extraction_error(
    output_dir: Path,
    page: PageText,
    error: Exception,
) -> Path:
    """LLM 호출 에러를 JSON 파일로 저장합니다 (디버깅용).

    저장 경로: raw_extractions/page_0001.error.json
    """
    path = output_dir / f"{page.id}.error.json"
    payload = {
        "page_id": page.id,
        "page_number": page.page_number,
        "source": page.source_location,
        "source_text_path": str(page.text_path),
        "status": "error",
        "error_type": type(error).__name__,
        "error": str(error),
    }
    if hasattr(error, "to_dict"):
        payload["llm_error"] = error.to_dict()  # type: ignore[attr-defined]
    _write_json(payload, path)
    return path


def _write_json(payload: Dict[str, Any], path: Path) -> None:
    """dict를 JSON 파일로 저장합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_text(text: str, path: Path) -> None:
    """텍스트를 파일로 저장합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)


def _prepare_raw_output_dir(output_root: Path) -> Path:
    """raw_extractions/ 디렉토리를 초기화합니다.

    기존 JSON 파일이 있으면 모두 삭제합니다 (재실행 시 깨끗한 상태 보장).
    """
    raw_output_dir = output_root / "raw_extractions"
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    for stale_path in raw_output_dir.glob("*.json"):
        stale_path.unlink()
    return raw_output_dir


def _normalize_score(value: Any) -> float:
    """LLM이 반환한 score를 0.0~1.0 범위로 정규화합니다.

    LLM이 가끔 0~10 또는 0~100 범위의 점수를 반환하는 경우에 대비합니다:
        - 1.0 초과 + 10.0 이하 → 10으로 나눔
        - 10.0 초과 → 100으로 나눔
    """
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score > 1.0:
        score = score / 10.0 if score <= 10.0 else score / 100.0
    return max(0.0, min(score, 1.0))
