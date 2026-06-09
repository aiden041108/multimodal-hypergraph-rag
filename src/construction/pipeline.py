"""End-to-end pipeline: PDF directory → Parsing → HyperGraph → Evidence Blocks → Enrichment.

이 모듈은 PDF 디렉토리를 입력받아 4단계 파이프라인을 corpus 단위로 실행합니다.
디렉토리 입력의 모든 PDF를 하나의 corpus로 묶어 graph/EB/enrichment를 하나만 만듭니다.

Pipeline 4 Stages:
    [1/4] Parsing       — PDF에서 페이지별 텍스트 + DLA layout crop 추출
    [2/4] HyperGraph    — 텍스트에서 semantic hypergraph 구축 (LLM 사용)
    [3/4] Evidence       — layout crop에서 evidence block 생성 (OCR + VLM)
    [4/4] Enrichment    — hypergraph + evidence를 연결해 enriched graph 생성

각 단계의 출력이 이미 존재하면 자동으로 건너뜁니다.

Usage:
    python -m src.run <pdf_directory>                     # 디렉토리 내 모든 PDF를 하나의 corpus로 처리
    python -m src.run <pdf_directory> --model openai/gpt-5.4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

# PROJECT_ROOT: 프로젝트 최상위 디렉토리 경로.
# 이 파일 위치: src/construction/pipeline.py → parents[2] = 프로젝트 루트
# 모든 data/ 경로 계산의 기준점입니다.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelineRun:
    """한 번의 파이프라인 실행 단위.

    input_dir 아래 PDF들이 하나의 corpus로 묶입니다.
    """
    input_dir: Path
    corpus_id: str
    pdf_files: List[Path]


# ═══════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════


def main() -> None:
    """CLI 진입점. argparse로 인자를 파싱하고 파이프라인을 시작합니다.

    Args (CLI):
        input_dir: PDF가 들어있는 디렉토리 경로
        --model:    LLM 모델명 (예: "openai/gpt-5.4"). 생략 시 .env의 LLM_MODEL 사용
    """
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end corpus pipeline: PDF directory → Parsed Pages → one HyperGraph "
            "→ one Evidence Block set → one Enrichment."
        )
    )
    parser.add_argument(
        "input_dir",
        help="Directory whose PDFs should be treated as one corpus.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="LLM model override. If omitted, uses LLM_MODEL from .env.",
    )
    args = parser.parse_args()

    # .env 파일에서 API 키, 모델명 등 환경변수를 로드합니다.
    # 이미 시스템 환경변수에 설정된 값은 덮어쓰지 않습니다.
    _load_dotenv(PROJECT_ROOT / ".env")

    input_dir = _resolve_input_dir(args.input_dir)
    if not input_dir.exists():
        print(f"ERROR: Directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)
    if not input_dir.is_dir():
        print(f"ERROR: Expected a directory containing PDFs: {input_dir}", file=sys.stderr)
        sys.exit(1)

    # 디렉토리 하위의 모든 .pdf 파일을 재귀적으로 찾습니다.
    pdf_files = _collect_pdfs(input_dir)
    if not pdf_files:
        print(f"ERROR: No PDF files found in {input_dir}", file=sys.stderr)
        sys.exit(1)
    pipeline_run = _make_pipeline_run(input_dir, pdf_files)

    # LLM 모델명 결정 우선순위: CLI --model > .env LLM_MODEL > 기본값 "gpt-4o"
    model = args.model or os.environ.get("LLM_MODEL", "gpt-4o")
    # 임베딩 모델명: .env EMBEDDING_MODEL 또는 기본값 "BAAI/bge-m3"
    embedding_model = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")

    # ── 파이프라인 시작 배너 출력 ──
    print("=" * 70)
    print("  Dual-Structure Multimodal HyperGraph RAG Pipeline")
    print("=" * 70)
    print(f"  Input dir:      {input_dir}")
    print(f"  PDFs found:     {len(pdf_files)}")
    print(f"  Corpus ID:      {pipeline_run.corpus_id}")
    print(f"  LLM Model:      {model}")
    print(f"  Embedding:      {embedding_model}")
    print("=" * 70)

    all_start = time.time()

    result = _process_corpus_pipeline(
        pipeline_run=pipeline_run,
        model=model,
        embedding_model=embedding_model,
    )

    # ── 최종 요약 출력 ──
    total_time = time.time() - all_start
    print("\n" + "=" * 70)
    status = "✓" if result["success"] else "✗"
    print(
        f"  {status} Corpus {pipeline_run.corpus_id}: "
        f"{len(pdf_files)} PDF(s) processed in {total_time:.1f}s ({total_time / 60:.1f}min)"
    )
    if result.get("error"):
        print(f"  Error: {result['error']}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════
# PDF 수집
# ═══════════════════════════════════════════════════════════════════════════


def _collect_pdfs(input_path: Path) -> List[Path]:
    """디렉토리에서 PDF 파일 목록을 수집합니다."""
    from src.construction.parsing.io import collect_pdfs

    return collect_pdfs(input_path)


def _resolve_input_dir(value: str | Path) -> Path:
    """CLI 입력을 디렉토리 경로로 해석합니다."""
    from src.construction.parsing.io import resolve_input_path

    return resolve_input_path(value, PROJECT_ROOT)


# ═══════════════════════════════════════════════════════════════════════════
# Corpus 단위 처리
# ═══════════════════════════════════════════════════════════════════════════


def _make_pipeline_run(input_dir: Path, pdf_files: List[Path]) -> PipelineRun:
    """입력 경로와 PDF 목록으로 corpus 실행 단위를 만듭니다."""
    return PipelineRun(
        input_dir=input_dir,
        corpus_id=_stable_corpus_id(input_dir, pdf_files),
        pdf_files=pdf_files,
    )


def _process_corpus_pipeline(
    *,
    pipeline_run: PipelineRun,
    model: str,
    embedding_model: str,
) -> dict:
    """하나의 corpus를 4단계 파이프라인에 통과시킵니다."""
    started_at = time.time()
    try:
        _stage_parse_corpus(pipeline_run)
        _stage_build_hypergraph(pipeline_run.corpus_id, model, embedding_model)
        _stage_build_evidence(pipeline_run.corpus_id, model)
        _stage_enrich_corpus(pipeline_run.corpus_id, model, embedding_model)
    except Exception as error:
        elapsed = time.time() - started_at
        print(f"  ✗ Corpus {pipeline_run.corpus_id} FAILED: {error}")
        return {
            "corpus_id": pipeline_run.corpus_id,
            "time": elapsed,
            "success": False,
            "error": str(error),
        }

    elapsed = time.time() - started_at
    print(f"  ✓ Corpus {pipeline_run.corpus_id} complete in {elapsed:.1f}s")
    return {
        "corpus_id": pipeline_run.corpus_id,
        "time": elapsed,
        "success": True,
        "error": "",
    }


def _stage_parse_corpus(pipeline_run: PipelineRun) -> None:
    """Stage 1: 입력 디렉토리를 하나의 corpus parsed directory로 파싱합니다."""
    parsed_root = _parsed_pages_dir(pipeline_run.corpus_id)
    manifest_path = _parsed_manifest_path(pipeline_run.corpus_id)

    print(f"\n{'─' * 70}")
    print(f"  [1/4] Parsing PDFs into corpus pages")
    print(f"{'─' * 70}")

    if _has_complete_parsed_pages(parsed_root) and manifest_path.exists():
        print(f"  SKIPPED (exists): {parsed_root}")
        return

    stage_start = time.time()
    _run_parsing_directory(pipeline_run)
    print(f"  → Completed in {time.time() - stage_start:.1f}s")
    if not _has_complete_parsed_pages(parsed_root):
        raise FileNotFoundError(f"Incomplete parsed corpus pages found: {parsed_root}")


def _stage_build_hypergraph(corpus_id: str, model: str, embedding_model: str) -> None:
    """Stage 2: corpus 전체 parsed pages에서 그래프 하나를 구축합니다."""
    parsed_pages_dir = _parsed_pages_dir(corpus_id)
    hypergraph_path = _hypergraph_path(corpus_id)

    print(f"\n{'─' * 70}")
    print(f"  [2/4] HyperGraph Construction — one graph for corpus")
    print(f"{'─' * 70}")

    if not parsed_pages_dir.exists():
        raise FileNotFoundError(f"Parsed pages not found: {parsed_pages_dir}")
    if hypergraph_path.exists():
        print(f"  SKIPPED (exists): {hypergraph_path}")
        return

    stage_start = time.time()
    _run_hypergraph(corpus_id, model, embedding_model)
    print(f"  → Completed in {time.time() - stage_start:.1f}s")
    if not hypergraph_path.exists():
        raise FileNotFoundError(f"HyperGraph not found: {hypergraph_path}")


def _stage_build_evidence(corpus_id: str, model: str) -> None:
    """Stage 3: corpus 전체 parsed pages에서 evidence block 하나를 구축합니다."""
    parsed_pages_dir = _parsed_pages_dir(corpus_id)
    evidence_path = _evidence_path(corpus_id)

    print(f"\n{'─' * 70}")
    print(f"  [3/4] Evidence Block Construction — one EB set for corpus")
    print(f"{'─' * 70}")

    if not parsed_pages_dir.exists():
        raise FileNotFoundError(f"Parsed pages not found: {parsed_pages_dir}")
    if evidence_path.exists():
        print(f"  SKIPPED (exists): {evidence_path}")
        return

    stage_start = time.time()
    _run_evidence(corpus_id, model)
    print(f"  → Completed in {time.time() - stage_start:.1f}s")
    if not evidence_path.exists():
        raise FileNotFoundError(f"Evidence Blocks not found: {evidence_path}")


def _stage_enrich_corpus(corpus_id: str, model: str, embedding_model: str) -> None:
    """Stage 4: corpus graph와 corpus evidence를 연결합니다."""
    hypergraph_path = _hypergraph_path(corpus_id)
    evidence_path = _evidence_path(corpus_id)
    enriched_path = _enriched_path(corpus_id)

    print(f"\n{'─' * 70}")
    print(f"  [4/4] Enrichment — one enriched graph for corpus")
    print(f"{'─' * 70}")

    if not hypergraph_path.exists():
        raise FileNotFoundError(f"HyperGraph not found: {hypergraph_path}")
    if not evidence_path.exists():
        raise FileNotFoundError(f"Evidence Blocks not found: {evidence_path}")
    if enriched_path.exists():
        print(f"  SKIPPED (exists): {enriched_path}")
        return

    stage_start = time.time()
    _run_enrichment(corpus_id, model, embedding_model)
    print(f"  → Completed in {time.time() - stage_start:.1f}s")
    if not enriched_path.exists():
        raise FileNotFoundError(f"Enriched graph not found: {enriched_path}")


def _stable_corpus_id(input_path: Path, pdf_files: List[Path]) -> str:
    """PDF 디렉토리에 대한 안정적인 corpus ID를 만듭니다."""
    from src.construction.parsing.io import stable_corpus_id

    return stable_corpus_id(input_path, pdf_files)


def _has_complete_parsed_pages(parsed_root: Path) -> bool:
    """corpus page_NNNN 출력이 실제로 읽을 수 있는지 확인합니다."""
    from src.construction.parsing.page_processor import is_complete_parsed_corpus

    return is_complete_parsed_corpus(parsed_root)


def _parsed_pages_dir(corpus_id: str) -> Path:
    """corpus parsed pages 출력 디렉토리."""
    return PROJECT_ROOT / "data" / "parsed_pages" / corpus_id


def _parsed_manifest_path(corpus_id: str) -> Path:
    """corpus parsed pages manifest 경로."""
    return _parsed_pages_dir(corpus_id) / "manifest.json"


def _hypergraph_path(corpus_id: str) -> Path:
    """corpus semantic_hypergraph.json 경로."""
    return PROJECT_ROOT / "data" / "hypergraphs" / corpus_id / "semantic_hypergraph.json"


def _evidence_path(corpus_id: str) -> Path:
    """corpus evidence_blocks.json 경로."""
    return PROJECT_ROOT / "data" / "evidence_blocks" / corpus_id / "evidence_blocks.json"


def _enriched_path(corpus_id: str) -> Path:
    """corpus enriched_hypergraph.json 경로."""
    return PROJECT_ROOT / "data" / "enrichment" / corpus_id / "enriched_hypergraph.json"


# ═══════════════════════════════════════════════════════════════════════════
# Stage runners — 각 단계의 실제 실행 함수
# ═══════════════════════════════════════════════════════════════════════════


def _run_parsing_directory(pipeline_run: PipelineRun) -> Path:
    """Stage 1: PDF 디렉토리를 corpus parsed pages로 분해합니다.

    source PDF별 파싱과 corpus page materialization은 parsing 모듈이 담당합니다.

    Returns:
        Path — corpus parsed pages root
    """
    from src.construction.parsing.page_processor import process_manual_directory

    result = process_manual_directory(
        input_dir=pipeline_run.input_dir,
        output_dir=PROJECT_ROOT / "data" / "parsed_pages",
        page_numbers=None,
        png_dpi=150,
        corpus_id=pipeline_run.corpus_id,
    )
    print(
        f"  → {len(result.source_results)} PDF(s), "
        f"{len(result.pages)} corpus pages parsed to {result.output_root}"
    )
    return result.output_root


def _run_hypergraph(corpus_id: str, model: str, embedding_model: str) -> None:
    """Stage 2: corpus 페이지 텍스트에서 semantic hypergraph를 하나 구축합니다.

    각 페이지의 text.txt를 순차적으로 LLM에 보내 entity/relation을 추출합니다.
    이전 페이지에서 추출된 노드는 VDB로 검색해 중복을 방지합니다.

    Args:
        corpus_id:       corpus 고유 ID
        model:           LLM 모델명
        embedding_model: 임베딩 모델명 (VDB용)
    """
    from src.construction.hypergraph.builder import build_hypergraph_from_parsed_pages

    parsed_pages_dir = PROJECT_ROOT / "data" / "parsed_pages" / corpus_id
    output_dir = PROJECT_ROOT / "data" / "hypergraphs"

    build_hypergraph_from_parsed_pages(
        parsed_dir=str(parsed_pages_dir),
        output_dir=str(output_dir),
        model=model,
        embedding_model=embedding_model,
    )


def _run_evidence(corpus_id: str, model: str) -> None:
    """Stage 3: corpus layout crop에서 evidence block set 하나를 생성합니다.

    각 crop에 대해 OCR(text류) 또는 VLM(figure류)을 적용해
    텍스트 설명을 추출하고, evidence block으로 구조화합니다.

    Args:
        corpus_id: corpus 고유 ID
        model:       VLM 모델명 (figure 설명 생성용)
    """
    from src.construction.evidence.builder import build_evidence_blocks_from_parsed_pages

    parsed_pages_dir = PROJECT_ROOT / "data" / "parsed_pages" / corpus_id
    output_dir = PROJECT_ROOT / "data" / "evidence_blocks"

    build_evidence_blocks_from_parsed_pages(
        parsed_dir=str(parsed_pages_dir),
        output_dir=str(output_dir),
        use_ocr=True,       # Tesseract OCR 항상 사용
        use_vlm=True,       # VLM(figure 설명) 항상 사용
        vlm_model=model,
    )


def _run_enrichment(corpus_id: str, model: str, embedding_model: str) -> None:
    """Stage 4: corpus hypergraph + evidence를 연결해 enriched graph를 생성합니다.

    각 evidence block을 VDB로 관련 노드/엣지와 매칭한 뒤,
    LLM이 SUPPORT/REINFORCE/DISCOVER 역할을 판단합니다.
    결과로 evidence_claims가 각 하이퍼엣지에 추가됩니다.

    Args:
        corpus_id:       corpus 고유 ID
        model:           LLM 모델명
        embedding_model: 임베딩 모델명 (evidence-graph 매칭용)
    """
    from src.construction.enrichment.builder import enrich_hypergraph_with_evidence

    hypergraph_path = (
        PROJECT_ROOT / "data" / "hypergraphs" / corpus_id / "semantic_hypergraph.json"
    )
    evidence_path = (
        PROJECT_ROOT / "data" / "evidence_blocks" / corpus_id / "evidence_blocks.json"
    )
    output_dir = PROJECT_ROOT / "data" / "enrichment"

    enrich_hypergraph_with_evidence(
        hypergraph_path=hypergraph_path,
        evidence_blocks_path=evidence_path,
        output_dir=output_dir,
        model=model,
        embedding_model=embedding_model,
    )


# ═══════════════════════════════════════════════════════════════════════════
# .env 로더
# ═══════════════════════════════════════════════════════════════════════════


def _load_dotenv(env_path: Path) -> None:
    """프로젝트 루트의 .env 파일에서 환경변수를 로드합니다.

    이미 시스템 환경변수에 설정된 키는 덮어쓰지 않습니다.
    빈 줄, 주석(#으로 시작), '='가 없는 줄은 무시합니다.

    .env 예시:
        LLM_MODEL=openai/gpt-5.4
        EMBEDDING_MODEL=BAAI/bge-m3
        LITELLM_API_KEY=sk-xxx
        LITELLM_BASE_URL=http://10.253.9.117:4000/

    Args:
        env_path: .env 파일의 절대 경로
    """
    if not env_path.exists():
        return
    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            # 빈 줄, 주석, '='가 없는 줄은 건너뜀
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")  # 따옴표 제거
            # 이미 설정된 환경변수는 덮어쓰지 않음
            if key not in os.environ:
                os.environ[key] = value


if __name__ == "__main__":
    main()
