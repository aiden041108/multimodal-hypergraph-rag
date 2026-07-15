"""End-to-end pipeline: PDF directory → Parsing → HyperGraph → Evidence Blocks + Linking.

이 모듈은 PDF 디렉토리를 입력받아 4단계 파이프라인을 corpus 단위로 실행합니다.
디렉토리 입력의 모든 PDF를 하나의 corpus로 묶어 graph/EB/linked graph를 하나만 만듭니다.

Pipeline 4 Stages:
    [1/4] Parsing       — PDF에서 페이지별 텍스트 + DLA layout crop 추출
    [2/4] HyperGraph    — 텍스트에서 relational hypergraph 구축 (LLM 사용)
    [3/4] Evidence       — visual/structural crop에서 EB 생성 + graph linking
    [4/4] VDB            — linked graph 기준 VDB 생성 (OpenAI embedding)

각 단계의 출력이 이미 존재하면 자동으로 건너뜁니다.

Usage:
    python construct.py                                      # data/raw 아래의 모든 corpus 처리
    python -m src.construction <pdf_directory>            # 디렉토리 내 모든 PDF를 하나의 corpus로 처리
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.construction._dotenv import load_dotenv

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
    """
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end corpus pipeline: PDF directory → Parsed Pages → one HyperGraph "
            "→ one Evidence Block set + linked Relational HyperGraph."
        )
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        help=(
            "Directory whose PDFs should be treated as one corpus. "
            "If omitted, process every PDF-containing directory under data/raw."
        ),
    )
    args = parser.parse_args()

    # .env 파일에서 API 키, 모델명 등 환경변수를 로드합니다.
    # 이미 시스템 환경변수에 설정된 값은 덮어쓰지 않습니다.
    load_dotenv(PROJECT_ROOT / ".env")

    if args.input_dir is None:
        input_dirs = _discover_input_dirs(PROJECT_ROOT / "data" / "raw")
        if not input_dirs:
            print("ERROR: No PDF files found under data/raw", file=sys.stderr)
            sys.exit(1)
    else:
        input_dir = _resolve_input_dir(args.input_dir)
        if not input_dir.exists():
            print(f"ERROR: Directory not found: {input_dir}", file=sys.stderr)
            sys.exit(1)
        if not input_dir.is_dir():
            print(
                f"ERROR: Expected a directory containing PDFs: {input_dir}",
                file=sys.stderr,
            )
            sys.exit(1)
        if not _collect_pdfs(input_dir):
            print(f"ERROR: No PDF files found in {input_dir}", file=sys.stderr)
            sys.exit(1)
        input_dirs = [input_dir]

    pipeline_runs = [
        _make_pipeline_run(input_dir, _collect_pdfs(input_dir))
        for input_dir in input_dirs
    ]

    from src.construction.vdb import EMBEDDING_MODEL
    from src.tools.config import evidence_vlm_model, hypergraph_llm_model

    hypergraph_model = hypergraph_llm_model()
    evidence_model = evidence_vlm_model()

    # ── 파이프라인 시작 배너 출력 ──
    print("=" * 70)
    print("  Dual-Structure Multimodal HyperGraph RAG Pipeline")
    print("=" * 70)
    print(f"  Corpora found:  {len(pipeline_runs)}")
    print(f"  PDFs found:     {sum(len(run.pdf_files) for run in pipeline_runs)}")
    print(f"  HyperGraph LLM: {hypergraph_model}")
    print(f"  Evidence/VLM:   {evidence_model}")
    print(f"  Embedding:      {EMBEDDING_MODEL} (fixed)")
    print("=" * 70)

    all_start = time.time()

    results = []
    for index, pipeline_run in enumerate(pipeline_runs, start=1):
        print(f"\n[{index}/{len(pipeline_runs)}] Corpus {pipeline_run.corpus_id}")
        print(f"  Input dir: {pipeline_run.input_dir}")
        print(f"  PDFs:      {len(pipeline_run.pdf_files)}")
        results.append(_process_corpus_pipeline(pipeline_run=pipeline_run))

    # ── 최종 요약 출력 ──
    total_time = time.time() - all_start
    print("\n" + "=" * 70)
    succeeded = sum(result["success"] for result in results)
    failed = len(results) - succeeded
    print(
        f"  Completed {succeeded}/{len(results)} corpus/corpora in "
        f"{total_time:.1f}s ({total_time / 60:.1f}min); {failed} failed"
    )
    for result in results:
        status = "✓" if result["success"] else "✗"
        print(f"  {status} {result['corpus_id']}: {result['time']:.1f}s")
        if result.get("error"):
            print(f"    Error: {result['error']}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════
# PDF 수집
# ═══════════════════════════════════════════════════════════════════════════


def _collect_pdfs(input_path: Path) -> List[Path]:
    """디렉토리 바로 아래의 PDF 파일 목록을 수집합니다."""
    from src.construction.parsing.io import collect_pdfs

    return collect_pdfs(input_path)


def _discover_input_dirs(raw_root: Path) -> List[Path]:
    """data/raw 아래에서 PDF가 직접 들어 있는 모든 디렉토리를 찾습니다."""
    if not raw_root.is_dir():
        return []
    return sorted(
        directory.resolve()
        for directory in (raw_root, *raw_root.rglob("*"))
        if directory.is_dir() and _collect_pdfs(directory)
    )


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
) -> dict:
    """하나의 corpus를 4단계 파이프라인에 통과시킵니다."""
    started_at = time.time()
    try:
        _stage_parse_corpus(pipeline_run)
        _stage_build_hypergraph(pipeline_run.corpus_id)
        _stage_build_evidence(pipeline_run.corpus_id)
        _stage_build_vdb(pipeline_run.corpus_id)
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
    print("  [1/4] Parsing PDFs into corpus pages")
    print(f"{'─' * 70}")

    if _has_complete_parsed_pages(parsed_root) and manifest_path.exists():
        print(f"  SKIPPED (exists): {parsed_root}")
        return

    stage_start = time.time()
    _run_parsing_directory(pipeline_run)
    print(f"  → Completed in {time.time() - stage_start:.1f}s")
    if not _has_complete_parsed_pages(parsed_root):
        raise FileNotFoundError(f"Incomplete parsed corpus pages found: {parsed_root}")


def _stage_build_hypergraph(corpus_id: str) -> None:
    """Stage 2: corpus 전체 parsed pages에서 그래프 하나를 구축합니다."""
    parsed_pages_dir = _parsed_pages_dir(corpus_id)
    hypergraph_path = _hypergraph_path(corpus_id)

    print(f"\n{'─' * 70}")
    print("  [2/4] Relational HyperGraph Construction — one graph for corpus")
    print(f"{'─' * 70}")

    if not parsed_pages_dir.exists():
        raise FileNotFoundError(f"Parsed pages not found: {parsed_pages_dir}")
    if hypergraph_path.exists():
        print(f"  SKIPPED (exists): {hypergraph_path}")
        return

    stage_start = time.time()
    _run_hypergraph(corpus_id)
    print(f"  → Completed in {time.time() - stage_start:.1f}s")
    if not hypergraph_path.exists():
        raise FileNotFoundError(f"HyperGraph not found: {hypergraph_path}")


def _stage_build_evidence(corpus_id: str) -> None:
    """Stage 3: corpus 전체 parsed pages에서 evidence block과 linked graph를 구축합니다."""
    parsed_pages_dir = _parsed_pages_dir(corpus_id)
    hypergraph_path = _hypergraph_path(corpus_id)
    evidence_path = _evidence_path(corpus_id)
    linked_graph_path = _linked_hypergraph_path(corpus_id)

    print(f"\n{'─' * 70}")
    print("  [3/4] Evidence Construction + Graph Linking")
    print(f"{'─' * 70}")

    if not parsed_pages_dir.exists():
        raise FileNotFoundError(f"Parsed pages not found: {parsed_pages_dir}")
    if not hypergraph_path.exists():
        raise FileNotFoundError(f"HyperGraph not found: {hypergraph_path}")
    if evidence_path.exists() and linked_graph_path.exists():
        print(f"  SKIPPED (exists): {evidence_path}")
        print(f"  SKIPPED (exists): {linked_graph_path}")
        return

    stage_start = time.time()
    _run_evidence(corpus_id)
    print(f"  → Completed in {time.time() - stage_start:.1f}s")
    if not evidence_path.exists():
        raise FileNotFoundError(f"Evidence Blocks not found: {evidence_path}")
    if not linked_graph_path.exists():
        raise FileNotFoundError(f"Linked Relational HyperGraph not found: {linked_graph_path}")


def _stage_build_vdb(corpus_id: str) -> None:
    """Stage 4: linked graph 기준으로 VDB를 생성합니다."""
    linked_graph_path = _linked_hypergraph_path(corpus_id)
    vdb_manifest = _vdb_manifest_path(corpus_id)

    print(f"\n{'─' * 70}")
    print("  [4/4] VDB Construction — embedding nodes and hyperedges")
    print(f"{'─' * 70}")

    if not linked_graph_path.exists():
        raise FileNotFoundError(f"Linked graph not found: {linked_graph_path}")
    if _has_usable_vdb_manifest(
        graph_path=linked_graph_path,
        manifest_path=vdb_manifest,
    ):
        print(f"  SKIPPED (exists): {vdb_manifest}")
        return
    if vdb_manifest.exists():
        print(f"  REBUILDING (stale or incomplete): {vdb_manifest}")

    stage_start = time.time()
    _run_vdb(corpus_id)
    print(f"  → Completed in {time.time() - stage_start:.1f}s")
    if not vdb_manifest.exists():
        raise FileNotFoundError(f"VDB manifest not found: {vdb_manifest}")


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
    """corpus relational_hypergraph.json 경로."""
    return PROJECT_ROOT / "data" / "hypergraphs" / corpus_id / "relational_hypergraph.json"


def _evidence_path(corpus_id: str) -> Path:
    """corpus evidence_blocks.json 경로."""
    return PROJECT_ROOT / "data" / "evidence_blocks" / corpus_id / "evidence_blocks.json"


def _linked_hypergraph_path(corpus_id: str) -> Path:
    """corpus linked_relational_hypergraph.json 경로."""
    return (
        PROJECT_ROOT
        / "data"
        / "evidence_blocks"
        / corpus_id
        / "linked_relational_hypergraph.json"
    )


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


def _run_hypergraph(corpus_id: str) -> None:
    """Stage 2: corpus 페이지 텍스트에서 relational hypergraph를 하나 구축합니다.

    각 페이지의 text.txt를 순차적으로 LLM에 보내 entity/relation을 추출합니다.
    이 단계는 text-derived 1차 그래프 구축만 수행하며, retrieval 기반 후보
    dedup은 사용하지 않습니다. 반복 entity는 로컬 병합 규칙으로 정리합니다.
    hypergraph builder는 환경변수 기반 OpenAI 모델을 사용합니다.

    Args:
        corpus_id:       corpus 고유 ID
    """
    from src.construction.hypergraph.builder import build_hypergraph_from_parsed_pages

    parsed_pages_dir = PROJECT_ROOT / "data" / "parsed_pages" / corpus_id
    output_dir = PROJECT_ROOT / "data" / "hypergraphs"

    build_hypergraph_from_parsed_pages(
        parsed_dir=str(parsed_pages_dir),
        output_dir=str(output_dir),
    )


def _run_evidence(corpus_id: str) -> None:
    """Stage 3: corpus layout crop에서 evidence block과 linked graph를 생성합니다.

    visual/structural crop에 대해 VLM relational projection을 적용하고,
    결과 hyperedge를 기존 Relational HyperGraph 노드에 연결합니다.

    Args:
        corpus_id: corpus 고유 ID
    """
    from src.construction.evidence.builder import build_evidence_blocks_from_parsed_pages

    parsed_pages_dir = PROJECT_ROOT / "data" / "parsed_pages" / corpus_id
    output_dir = PROJECT_ROOT / "data" / "evidence_blocks"
    hypergraph_path = _hypergraph_path(corpus_id)

    build_evidence_blocks_from_parsed_pages(
        parsed_dir=str(parsed_pages_dir),
        output_dir=str(output_dir),
        hypergraph_path=hypergraph_path,
    )


def _run_vdb(corpus_id: str) -> None:
    """Stage 4: linked graph 기준으로 VDB를 생성합니다.

    linked_relational_hypergraph.json을 입력으로 받아
    text-derived + evidence-linked 모든 hyperedge와 node를 벡터화합니다.
    OpenAI text-embedding-3-small 모델을 사용합니다 (고정).
    """
    from src.construction.vdb import build_nano_vdb_from_graph

    linked_graph_path = _linked_hypergraph_path(corpus_id)
    manifest_path = build_nano_vdb_from_graph(graph_path=linked_graph_path)
    print(f"  → VDB saved: {manifest_path}")


def _vdb_manifest_path(corpus_id: str) -> Path:
    """코퍼스 VDB manifest 경로."""
    from src.construction.vdb import default_manifest_path

    return default_manifest_path(_linked_hypergraph_path(corpus_id))


def _has_usable_vdb_manifest(*, graph_path: Path, manifest_path: Path) -> bool:
    """Return whether the existing VDB manifest is usable for this graph."""
    from src.construction.vdb import usable_vdb_manifest

    if not manifest_path.exists():
        return False
    with graph_path.open("r", encoding="utf-8") as handle:
        graph = json.load(handle)
    return usable_vdb_manifest(manifest_path, graph)


# ═══════════════════════════════════════════════════════════════════════════
# .env 로더
# ═══════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    main()
