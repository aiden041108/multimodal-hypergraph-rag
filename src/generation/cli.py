"""CLI for evidence-grounded answer generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Optional

from src.construction._dotenv import load_dotenv
from src.tools.config import generation_llm_model

from .answer import answer_question

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer a question from a linked Relational HyperGraph and Evidence Blocks."
    )
    parser.add_argument("question", help="Question to answer.")
    parser.add_argument(
        "--corpus-id",
        default=None,
        help="Corpus ID under data/evidence_blocks and data/hypergraphs.",
    )
    parser.add_argument(
        "--graph-path",
        default=None,
        help="Path to linked_relational_hypergraph.json.",
    )
    parser.add_argument(
        "--evidence-blocks-path",
        default=None,
        help="Path to evidence_blocks.json.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Generation model. If omitted, requires GENERATION_LLM_MODEL.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full result JSON instead of only the answer.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Do not print generation progress messages.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    graph_path, evidence_path = _resolve_paths(
        corpus_id=args.corpus_id,
        graph_path=args.graph_path,
        evidence_blocks_path=args.evidence_blocks_path,
    )
    result = answer_question(
        question=args.question,
        graph_path=graph_path,
        evidence_blocks_path=evidence_path,
        model=args.model or generation_llm_model(),
        progress_callback=None if args.no_progress else _print_progress,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["answer"])
        if result.get("shown_crops"):
            print("\nShown crops:")
            for crop in result["shown_crops"]:
                print(
                    f"- {crop['marker']} [EB:{crop['id']} p.{crop['page']}] "
                    f"{crop['type']} {crop['crop_path']}"
                )
        if result.get("missing_crops"):
            print("\nMissing crops:")
            for crop in result["missing_crops"]:
                print(
                    f"- {crop['marker']} [EB:{crop['id']} p.{crop['page']}] "
                    f"{crop['type']} {crop['crop_path']}"
                )


def _resolve_paths(
    *,
    corpus_id: Optional[str],
    graph_path: Optional[str],
    evidence_blocks_path: Optional[str],
) -> tuple[Path, Path]:
    if graph_path and evidence_blocks_path:
        return Path(graph_path), Path(evidence_blocks_path)
    if not corpus_id:
        raise SystemExit("Set --corpus-id or both --graph-path and --evidence-blocks-path.")

    evidence_root = PROJECT_ROOT / "data" / "evidence_blocks" / corpus_id
    return (
        evidence_root / "linked_relational_hypergraph.json",
        evidence_root / "evidence_blocks.json",
    )


def _print_progress(event: Mapping[str, str]) -> None:
    print(f"[generation] {event['message']}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
