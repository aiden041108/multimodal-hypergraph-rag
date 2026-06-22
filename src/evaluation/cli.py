"""CLI for retrieval and generation evaluation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.construction._dotenv import load_dotenv

from .baselines import SUPPORTED_BASELINES
from .metrics import DEFAULT_K_VALUES
from .paths import default_evaluation_output_path, resolve_dataset_paths
from .runner import evaluate_ablation_matrix, evaluate_qa_file, write_evaluation_report

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate QA retrieval baselines for HyperGraph-Evidence RAG."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        help="Dataset id under data/, e.g. prestolabs. Alias supported: presolabs.",
    )
    parser.add_argument("--qa", default=None, help="QA JSONL file.")
    parser.add_argument("--graph-path", default=None, help="HyperGraph JSON path.")
    parser.add_argument("--evidence-blocks-path", default=None, help="Evidence blocks JSON.")
    parser.add_argument("--parsed-dir", default=None, help="Parsed pages directory.")
    parser.add_argument("--vdb-manifest-path", default=None, help="NanoVectorStore manifest.")
    parser.add_argument(
        "--baselines",
        default="regex,node_only,hyperedge_only",
        help=f"Comma-separated baselines. Supported: {', '.join(SUPPORTED_BASELINES)}",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "LLM model for LLM query extraction baselines. Also used for generation "
            "when provided; otherwise generation requires GENERATION_LLM_MODEL."
        ),
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--top-k-values",
        default=None,
        help="Comma-separated top-k values for an ablation matrix. Overrides --top-k.",
    )
    parser.add_argument("--node-score-threshold", type=float, default=None)
    parser.add_argument(
        "--node-score-threshold-values",
        default=None,
        help="Comma-separated thresholds for an ablation matrix. Use 'none' for default 0.0.",
    )
    parser.add_argument(
        "--k-values",
        default=",".join(str(k) for k in DEFAULT_K_VALUES),
        help="Comma-separated k values for Recall@k and Precision@k.",
    )
    parser.add_argument(
        "--run-generation",
        action="store_true",
        help="Also run answer generation for each QA item.",
    )
    parser.add_argument(
        "--run-judge",
        action="store_true",
        help="Run an LLM judge for generated answers. Requires --run-generation.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="LLM judge model. If omitted with --run-judge, requires EVALUATION_JUDGE_MODEL.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path. If omitted, prints JSON to stdout.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Python logging level: DEBUG, INFO, WARNING, ERROR.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    load_dotenv(PROJECT_ROOT / ".env")
    dataset_paths = (
        resolve_dataset_paths(args.dataset, project_root=PROJECT_ROOT)
        if args.dataset
        else None
    )
    qa_path = args.qa or (str(dataset_paths.qa_path) if dataset_paths else None)
    graph_path = args.graph_path or (str(dataset_paths.graph_path) if dataset_paths else None)
    evidence_blocks_path = args.evidence_blocks_path or (
        str(dataset_paths.evidence_blocks_path) if dataset_paths else None
    )
    parsed_dir = args.parsed_dir or (str(dataset_paths.parsed_dir) if dataset_paths else None)
    vdb_manifest_path = args.vdb_manifest_path or (
        str(dataset_paths.vdb_manifest_path) if dataset_paths else None
    )
    output_path = args.output
    if output_path is None and dataset_paths is not None:
        output_path = str(
            default_evaluation_output_path(
                dataset_paths,
                run_generation=args.run_generation,
            )
        )
    if not qa_path:
        parser.error("Provide a dataset argument or --qa.")
    if not graph_path:
        parser.error("Provide a dataset argument or --graph-path.")
    if dataset_paths is not None:
        logging.info("Resolved dataset=%s", dataset_paths.dataset_id)
        logging.info("QA path: %s", qa_path)
        logging.info("Graph path: %s", graph_path)
        logging.info("Evidence blocks path: %s", evidence_blocks_path)
        logging.info("Parsed dir: %s", parsed_dir)
        logging.info("VDB manifest path: %s", vdb_manifest_path)
        logging.info("Output path: %s", output_path or "<stdout>")
    baselines = _split_csv(args.baselines)
    k_values = [int(value) for value in _split_csv(args.k_values)]
    if args.run_judge and not args.run_generation:
        parser.error("--run-judge requires --run-generation.")
    if args.run_generation and (args.top_k_values or args.node_score_threshold_values):
        parser.error("--run-generation is not supported with ablation matrix options.")
    if args.top_k_values or args.node_score_threshold_values:
        payload = evaluate_ablation_matrix(
            qa_path=qa_path,
            graph_path=graph_path,
            evidence_blocks_path=evidence_blocks_path,
            parsed_dir=parsed_dir,
            vdb_manifest_path=vdb_manifest_path,
            baselines=baselines,
            model=args.model,
            top_k_values=_split_ints(args.top_k_values) if args.top_k_values else [args.top_k],
            node_score_threshold_values=(
                _split_thresholds(args.node_score_threshold_values)
                if args.node_score_threshold_values
                else [args.node_score_threshold]
            ),
            k_values=k_values,
        )
    else:
        payload = evaluate_qa_file(
            qa_path=qa_path,
            graph_path=graph_path,
            evidence_blocks_path=evidence_blocks_path,
            parsed_dir=parsed_dir,
            vdb_manifest_path=vdb_manifest_path,
            baselines=baselines,
            model=args.model,
            top_k=args.top_k,
            node_score_threshold=args.node_score_threshold,
            k_values=k_values,
            run_generation=args.run_generation,
            run_judge=args.run_judge,
            judge_model=args.judge_model,
        )

    if output_path:
        path = write_evaluation_report(payload, output_path)
        print(f"Wrote evaluation report: {path}")
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _split_ints(value: str) -> list[int]:
    return [int(item) for item in _split_csv(value)]


def _split_thresholds(value: str) -> list[float | None]:
    result: list[float | None] = []
    for item in _split_csv(value):
        if item.casefold() in {"none", "default", "null"}:
            result.append(None)
        else:
            result.append(float(item))
    return result


if __name__ == "__main__":
    main()
