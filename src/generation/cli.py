"""CLI for evidence-grounded answer generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping

from src.construction._dotenv import load_dotenv
from src.tools.config import generation_llm_model

from .answer import answer_question

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Answer a question from a linked Relational HyperGraph and "
            "Evidence Blocks."
        )
    )
    parser.add_argument("corpus", help="Corpus ID, for example circuit or nasa_ntrs.")
    parser.add_argument("question", help="Question to answer.")
    parser.add_argument(
        "--answer-mode",
        choices=["default", "rq1"],
        default="default",
        help=(
            "Answer style. rq1 uses normal orchestration and only changes "
            "final output formatting."
        ),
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
    graph_path, evidence_path = _resolve_corpus_paths(args.corpus)
    result = answer_question(
        question=args.question,
        graph_path=graph_path,
        evidence_blocks_path=evidence_path,
        model=generation_llm_model(),
        answer_mode=args.answer_mode,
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


def _resolve_corpus_paths(corpus: str) -> tuple[Path, Path]:
    corpus_id = corpus.strip()
    if not corpus_id:
        raise SystemExit("Set a corpus ID, for example: circuit")

    evidence_root = PROJECT_ROOT / "data" / "evidence_blocks" / corpus_id
    graph_path = evidence_root / "linked_relational_hypergraph.json"
    evidence_path = evidence_root / "evidence_blocks.json"
    missing = [path for path in (graph_path, evidence_path) if not path.exists()]
    if missing:
        missing_list = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(
            f"Construct corpus '{corpus_id}' first:\n"
            f"  python -m src.construction {corpus_id}\n"
            f"Missing:\n{missing_list}"
        )
    return graph_path, evidence_path


def _print_progress(event: Mapping[str, str]) -> None:
    print(f"[generation] {event['message']}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
