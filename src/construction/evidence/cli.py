"""Command line entry point for Evidence Block construction + graph linking."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.construction._dotenv import load_dotenv

from .builder import build_evidence_blocks_from_parsed_pages

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PARSED_PAGES_ROOT = PROJECT_ROOT / "data" / "parsed_pages"
EVIDENCE_BLOCKS_ROOT = PROJECT_ROOT / "data" / "evidence_blocks"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build visual Evidence Blocks and linked Relational HyperGraph."
    )
    parser.add_argument(
        "document_dir",
        help="Directory name under data/parsed_pages, for example: 19810010135_979f998ca78b.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="OpenAI model for VLM descriptions. If omitted, LLM_MODEL from .env is used.",
    )
    parser.add_argument(
        "--hypergraph-path",
        default=None,
        help="Path to relational_hypergraph.json. If omitted, uses data/hypergraphs/<document_dir>/relational_hypergraph.json.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")

    model = args.model or os.environ.get("LLM_MODEL")
    if not model:
        parser.error("Set --model or LLM_MODEL.")

    parsed_dir = PARSED_PAGES_ROOT / args.document_dir
    if not parsed_dir.exists():
        parser.error(f"Parsed document directory not found: {parsed_dir}")

    output_path = build_evidence_blocks_from_parsed_pages(
        parsed_dir=parsed_dir,
        output_dir=EVIDENCE_BLOCKS_ROOT,
        hypergraph_path=args.hypergraph_path,
        vlm_model=model,
    )
    print(f"Wrote Evidence Blocks: {output_path}")


if __name__ == "__main__":
    main()
