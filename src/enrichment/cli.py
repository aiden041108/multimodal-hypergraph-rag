"""Command line entry point for HyperGraph-Evidence enrichment."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HYPERGRAPHS_ROOT = PROJECT_ROOT / "data" / "hypergraphs"
EVIDENCE_BLOCKS_ROOT = PROJECT_ROOT / "data" / "evidence_blocks"
ENRICHMENT_ROOT = PROJECT_ROOT / "data" / "enrichment"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Link Evidence Blocks to a Semantic HyperGraph."
    )
    parser.add_argument(
        "document_dir",
        help="Directory name shared by data/hypergraphs and data/evidence_blocks.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="LiteLLM model for evidence-to-graph patching. If omitted, LITELLM_MODEL is used.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    model = args.model or os.environ.get("LITELLM_MODEL")
    if not model:
        parser.error("Set --model or LITELLM_MODEL.")
    embedding_model = os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    hypergraph_path = (
        HYPERGRAPHS_ROOT / args.document_dir / "semantic_hypergraph.json"
    )
    evidence_blocks_path = (
        EVIDENCE_BLOCKS_ROOT / args.document_dir / "evidence_blocks.json"
    )
    if not hypergraph_path.exists():
        parser.error(f"Semantic HyperGraph not found: {hypergraph_path}")
    if not evidence_blocks_path.exists():
        parser.error(f"Evidence Blocks not found: {evidence_blocks_path}")

    from .builder import enrich_hypergraph_with_evidence

    enriched_path = enrich_hypergraph_with_evidence(
        hypergraph_path=hypergraph_path,
        evidence_blocks_path=evidence_blocks_path,
        output_dir=ENRICHMENT_ROOT,
        model=model,
        embedding_model=embedding_model,
    )
    print(f"Wrote enriched HyperGraph: {enriched_path}")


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
