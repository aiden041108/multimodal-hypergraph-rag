"""End-to-end pipeline: PDF → Parsing → HyperGraph → Evidence Blocks → Enrichment.

Usage:
    python -m src.run <pdf_path>              # single PDF
    python -m src.run <pdf_directory>          # all PDFs in directory
    python -m src.run <pdf_path> --no-vlm
    python -m src.run <pdf_path> --skip-parsing
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: PDF → Parsed Pages → HyperGraph → Evidence Blocks → Enrichment."
    )
    parser.add_argument("input_path", help="Path to a PDF file or a directory containing PDFs.")
    parser.add_argument(
        "--model",
        default=None,
        help="LLM model override. If omitted, uses LLM_MODEL from .env.",
    )
    args = parser.parse_args()

    # Load environment
    _load_dotenv(PROJECT_ROOT / ".env")

    input_path = Path(args.input_path).resolve()
    if not input_path.exists():
        print(f"ERROR: Path not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    # Collect PDFs: single file or directory
    pdf_files = _collect_pdfs(input_path)
    if not pdf_files:
        print(f"ERROR: No PDF files found in {input_path}", file=sys.stderr)
        sys.exit(1)

    model = args.model or os.environ.get("LLM_MODEL", "gpt-4o")
    embedding_model = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")

    print("=" * 70)
    print("  Dual-Structure Multimodal HyperGraph RAG Pipeline")
    print("=" * 70)
    print(f"  Input:          {input_path}")
    print(f"  PDFs found:     {len(pdf_files)}")
    print(f"  LLM Model:      {model}")
    print(f"  Embedding:      {embedding_model}")
    print("=" * 70)

    all_start = time.time()
    results = []

    for pdf_index, pdf_path in enumerate(pdf_files, start=1):
        result = _process_single_pdf(
            pdf_path=pdf_path,
            pdf_index=pdf_index,
            pdf_total=len(pdf_files),
            model=model,
            embedding_model=embedding_model,
        )
        results.append(result)

    # ── Final Summary ─────────────────────────────────────────────────────
    total_time = time.time() - all_start
    print("\n" + "=" * 70)
    print(f"  All Done! {len(pdf_files)} PDF(s) processed in {total_time:.1f}s ({total_time / 60:.1f}min)")
    print("=" * 70)
    for r in results:
        status = "✓" if r["success"] else "✗"
        print(f"  {status} {r['pdf_name']} → {r['document_id']} ({r['time']:.1f}s)")
    print("=" * 70)


def _collect_pdfs(input_path: Path) -> List[Path]:
    """Return a sorted list of PDF files from a file or directory."""
    if input_path.is_file() and input_path.suffix.lower() == ".pdf":
        return [input_path]
    if input_path.is_dir():
        pdfs = sorted(input_path.rglob("*.pdf"))
        return pdfs
    return []


def _process_single_pdf(
    *,
    pdf_path: Path,
    pdf_index: int,
    pdf_total: int,
    model: str,
    embedding_model: str,
) -> dict:
    """Process one PDF through the full pipeline. Auto-skips stages if output exists."""
    from src.construction.parsing.io import stable_document_id

    document_id = stable_document_id(pdf_path)
    pdf_start = time.time()

    print(f"\n{'─' * 70}")
    print(f"  [{pdf_index}/{pdf_total}] {pdf_path.name}")
    print(f"  Document ID: {document_id}")
    print(f"{'─' * 70}")

    try:
        # ── Stage 1: Parsing ──────────────────────────────────────────
        parsed_pages_dir = PROJECT_ROOT / "data" / "parsed_pages" / document_id
        if parsed_pages_dir.exists():
            print(f"  [1/4] Parsing: SKIPPED (exists)")
        else:
            print(f"  [1/4] Parsing...")
            stage_start = time.time()
            _run_parsing(pdf_path)
            print(f"    → Completed in {time.time() - stage_start:.1f}s")

        if not parsed_pages_dir.exists():
            raise FileNotFoundError(f"Parsed pages not found: {parsed_pages_dir}")

        # ── Stage 2-1: HyperGraph ─────────────────────────────────────
        hypergraph_path = (
            PROJECT_ROOT / "data" / "hypergraphs" / document_id / "semantic_hypergraph.json"
        )
        if hypergraph_path.exists():
            print(f"  [2/4] HyperGraph: SKIPPED (exists)")
        else:
            print(f"  [2/4] HyperGraph Construction (LLM: {model})...")
            stage_start = time.time()
            _run_hypergraph(document_id, model, embedding_model)
            print(f"    → Completed in {time.time() - stage_start:.1f}s")

        if not hypergraph_path.exists():
            raise FileNotFoundError(f"HyperGraph not found: {hypergraph_path}")

        # ── Stage 2-2: Evidence Blocks ────────────────────────────────
        evidence_path = (
            PROJECT_ROOT / "data" / "evidence_blocks" / document_id / "evidence_blocks.json"
        )
        if evidence_path.exists():
            print(f"  [3/4] Evidence Blocks: SKIPPED (exists)")
        else:
            print(f"  [3/4] Evidence Block Construction...")
            stage_start = time.time()
            _run_evidence(document_id, model)
            print(f"    → Completed in {time.time() - stage_start:.1f}s")

        if not evidence_path.exists():
            raise FileNotFoundError(f"Evidence Blocks not found: {evidence_path}")

        # ── Stage 3: Enrichment ───────────────────────────────────────
        enriched_path = (
            PROJECT_ROOT / "data" / "enrichment" / document_id / "enriched_hypergraph.json"
        )
        if enriched_path.exists():
            print(f"  [4/4] Enrichment: SKIPPED (exists)")
        else:
            print(f"  [4/4] Enrichment (LLM: {model})...")
            stage_start = time.time()
            _run_enrichment(document_id, model, embedding_model)
            print(f"    → Completed in {time.time() - stage_start:.1f}s")

        elapsed = time.time() - pdf_start
        print(f"  ✓ {pdf_path.name} complete in {elapsed:.1f}s")
        return {"pdf_name": pdf_path.name, "document_id": document_id, "time": elapsed, "success": True}

    except Exception as error:
        elapsed = time.time() - pdf_start
        print(f"  ✗ {pdf_path.name} FAILED: {error}")
        return {"pdf_name": pdf_path.name, "document_id": document_id, "time": elapsed, "success": False}


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------


def _run_parsing(pdf_path: Path) -> None:
    from src.construction.parsing.page_processor import process_manual_pages

    result = process_manual_pages(
        pdf_path=str(pdf_path),
        output_dir="data/parsed_pages",
        page_numbers=None,
        png_dpi=150,
    )
    print(f"  → {len(result.pages)} pages parsed to {result.output_root}")


def _run_hypergraph(document_id: str, model: str, embedding_model: str) -> None:
    from src.construction.hypergraph.builder import build_hypergraph_from_parsed_pages

    parsed_pages_dir = PROJECT_ROOT / "data" / "parsed_pages" / document_id
    output_dir = PROJECT_ROOT / "data" / "hypergraphs"

    build_hypergraph_from_parsed_pages(
        parsed_dir=str(parsed_pages_dir),
        output_dir=str(output_dir),
        model=model,
        embedding_model=embedding_model,
    )


def _run_evidence(document_id: str, model: str) -> None:
    from src.construction.evidence.builder import build_evidence_blocks_from_parsed_pages

    parsed_pages_dir = PROJECT_ROOT / "data" / "parsed_pages" / document_id
    output_dir = PROJECT_ROOT / "data" / "evidence_blocks"

    build_evidence_blocks_from_parsed_pages(
        parsed_dir=str(parsed_pages_dir),
        output_dir=str(output_dir),
        use_ocr=True,
        use_vlm=True,
        vlm_model=model,
    )


def _run_enrichment(document_id: str, model: str, embedding_model: str) -> None:
    from src.construction.enrichment.builder import enrich_hypergraph_with_evidence

    hypergraph_path = (
        PROJECT_ROOT / "data" / "hypergraphs" / document_id / "semantic_hypergraph.json"
    )
    evidence_path = (
        PROJECT_ROOT / "data" / "evidence_blocks" / document_id / "evidence_blocks.json"
    )
    output_dir = PROJECT_ROOT / "data" / "enrichment"

    enrich_hypergraph_with_evidence(
        hypergraph_path=hypergraph_path,
        evidence_blocks_path=evidence_path,
        output_dir=output_dir,
        model=model,
        embedding_model=embedding_model,
    )


# ---------------------------------------------------------------------------
# Env loader
# ---------------------------------------------------------------------------


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key not in os.environ:
                os.environ[key] = value


if __name__ == "__main__":
    main()
