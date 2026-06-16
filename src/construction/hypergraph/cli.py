"""Command line entry point for Relational HyperGraph construction."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.construction._dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PARSED_PAGES_ROOT = PROJECT_ROOT / "data" / "parsed_pages"
HYPERGRAPHS_ROOT = PROJECT_ROOT / "data" / "hypergraphs"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a Relational HyperGraph for one parsed document directory."
    )
    parser.add_argument(
        "document_dir",
        help="Directory name under data/parsed_pages, for example: 19810010135_979f998ca78b.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")

    parsed_dir = PARSED_PAGES_ROOT / args.document_dir
    if not parsed_dir.exists():
        parser.error(f"Parsed document directory not found: {parsed_dir}")

    from .builder import build_hypergraph_from_parsed_pages

    graph_path = build_hypergraph_from_parsed_pages(
        parsed_dir=parsed_dir,
        output_dir=HYPERGRAPHS_ROOT,
    )
    print(f"Wrote Relational HyperGraph: {graph_path}")


if __name__ == "__main__":
    main()
