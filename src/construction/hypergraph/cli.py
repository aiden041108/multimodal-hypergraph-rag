"""Command line entry point for Relational HyperGraph construction."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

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
    parser.add_argument(
        "--model",
        default=None,
        help="OpenAI model name. If omitted, LLM_MODEL from .env is used.",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model for retrieval-guided node reuse. If omitted, EMBEDDING_MODEL is used.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")

    model = args.model or os.environ.get("LLM_MODEL")
    if model is None:
        parser.error("Set --model or LLM_MODEL.")

    parsed_dir = PARSED_PAGES_ROOT / args.document_dir
    if not parsed_dir.exists():
        parser.error(f"Parsed document directory not found: {parsed_dir}")

    from .builder import build_hypergraph_from_parsed_pages

    graph_path = build_hypergraph_from_parsed_pages(
        parsed_dir=parsed_dir,
        output_dir=HYPERGRAPHS_ROOT,
        model=model,
        embedding_model=args.embedding_model or os.environ.get("EMBEDDING_MODEL"),
    )
    print(f"Wrote Relational HyperGraph: {graph_path}")


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return

    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            key, value = parse_env_line(raw_line)
            if key is not None and key not in os.environ:
                os.environ[key] = value


def parse_env_line(raw_line: str) -> tuple[Optional[str], str]:
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None, ""
    key, value = line.split("=", 1)
    return key.strip(), value.strip().strip("\"'")


if __name__ == "__main__":
    main()
