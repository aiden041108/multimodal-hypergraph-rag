"""Command line entry point for VDB construction.

Usage:
    python -m src.construction.vdb.cli <document_dir>
    python -m src.construction.vdb.cli gnn

Builds a NanoVectorStore from a linked Relational HyperGraph.
If no linked graph exists, falls back to the base relational_hypergraph.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.construction._dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_BLOCKS_ROOT = PROJECT_ROOT / "data" / "evidence_blocks"
HYPERGRAPHS_ROOT = PROJECT_ROOT / "data" / "hypergraphs"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a NanoVectorStore from a linked Relational HyperGraph.",
    )
    parser.add_argument(
        "document_dir",
        help="Directory name (corpus ID), for example: gnn.",
    )
    parser.add_argument(
        "--graph-path",
        default=None,
        help=(
            "Path to the graph JSON to vectorize. "
            "If omitted, uses linked_relational_hypergraph.json "
            "or falls back to relational_hypergraph.json."
        ),
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")

    graph_path = _resolve_graph_path(args.document_dir, args.graph_path)

    from src.tools.embedding import build_nano_vdb_from_graph

    manifest_path = build_nano_vdb_from_graph(graph_path=graph_path)
    print(f"VDB manifest: {manifest_path}")


def _resolve_graph_path(document_dir: str, explicit_path: str | None) -> Path:
    """Resolve which graph JSON to vectorize."""
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"Graph not found: {path}")
        return path

    # Prefer linked graph (includes evidence hyperedges)
    linked = EVIDENCE_BLOCKS_ROOT / document_dir / "linked_relational_hypergraph.json"
    if linked.exists():
        print(f"Using linked graph: {linked}")
        return linked

    # Fall back to base graph
    base = HYPERGRAPHS_ROOT / document_dir / "relational_hypergraph.json"
    if base.exists():
        print(f"Using base graph (no linked graph found): {base}")
        return base

    raise FileNotFoundError(
        f"No graph found for '{document_dir}'. "
        f"Checked: {linked}, {base}"
    )


if __name__ == "__main__":
    main()
