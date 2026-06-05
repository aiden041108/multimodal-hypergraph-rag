"""Build the nano-vectordb artifact for an existing Semantic HyperGraph JSON."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from .vector_store import build_nano_vdb_from_graph


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build local nano-vectordb node and hyperedge records for one graph JSON."
    )
    parser.add_argument("graph_path")
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model. If omitted, EMBEDDING_MODEL is used.",
    )
    parser.add_argument("--env-path", default=".env")
    args = parser.parse_args()

    _load_dotenv(Path(args.env_path))
    embedding_model = args.embedding_model or os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
    manifest_path = build_nano_vdb_from_graph(
        graph_path=args.graph_path,
        embedding_model=embedding_model,
    )
    print(f"Wrote VDB manifest: {manifest_path}")


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        key, value = _parse_env_line(raw_line)
        if key is not None and key not in os.environ:
            os.environ[key] = value


def _parse_env_line(raw_line: str) -> tuple[Optional[str], str]:
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None, ""
    key, value = line.split("=", 1)
    return key.strip(), value.strip().strip("\"'")


if __name__ == "__main__":
    main()
