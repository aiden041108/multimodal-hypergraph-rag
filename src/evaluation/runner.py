"""Evaluation runner for QA files and retrieval baselines."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.generation.answer import answer_question
from src.tools.config import evaluation_judge_model, generation_llm_model

from .baselines import run_baseline
from .judge import judge_generation_item, judge_metrics
from .metrics import (
    DEFAULT_K_VALUES,
    aggregate_metrics,
    evaluate_generation_item,
    evaluate_retrieval_item,
)
from .qa import QAItem, load_qa_jsonl, validate_gold_targets

LOGGER = logging.getLogger(__name__)


def evaluate_qa_file(
    *,
    qa_path: str | Path,
    graph_path: str | Path,
    evidence_blocks_path: str | Path | None = None,
    parsed_dir: str | Path | None = None,
    vdb_manifest_path: str | Path | None = None,
    baselines: Sequence[str],
    model: str | None = None,
    top_k: int = 20,
    node_score_threshold: float | None = None,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    run_generation: bool = False,
    run_judge: bool = False,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Evaluate a QA JSONL file and return per-item plus aggregate metrics."""
    items = load_qa_jsonl(qa_path)
    validate_gold_targets(
        items,
        graph_path=graph_path,
        evidence_blocks_path=evidence_blocks_path,
    )
    rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    active_generation_model = (model or generation_llm_model()) if run_generation else None
    active_judge_model = (judge_model or evaluation_judge_model()) if run_judge else None

    LOGGER.info(
        "Evaluating %d QA items with baselines=%s run_generation=%s run_judge=%s",
        len(items),
        ",".join(baselines),
        run_generation,
        run_judge,
    )
    for item_index, item in enumerate(items, start=1):
        for baseline_index, baseline in enumerate(baselines, start=1):
            LOGGER.info(
                "[%d/%d] Retrieval baseline %d/%d qa_id=%s baseline=%s",
                item_index,
                len(items),
                baseline_index,
                len(baselines),
                item.id,
                baseline,
            )
            result = run_baseline(
                name=baseline,
                question=item.question,
                graph_path=graph_path,
                evidence_blocks_path=evidence_blocks_path,
                parsed_dir=parsed_dir,
                vdb_manifest_path=vdb_manifest_path,
                model=model,
                top_k=top_k,
                node_score_threshold=node_score_threshold,
            )
            rows.append(
                {
                    "qa_id": item.id,
                    "question": item.question,
                    "baseline": baseline,
                    "gold": _gold_payload(item),
                    "retrieved": _retrieved_payload(result),
                    "metrics": evaluate_retrieval_item(item, result, k_values=k_values),
                }
            )
            LOGGER.info(
                "[%d/%d] Retrieval done qa_id=%s baseline=%s hyperedges=%d evidence_blocks=%d pages=%d",
                item_index,
                len(items),
                item.id,
                baseline,
                len(rows[-1]["retrieved"].get("hyperedge_ids", [])),
                len(rows[-1]["retrieved"].get("evidence_block_ids", [])),
                len(rows[-1]["retrieved"].get("pages", [])),
            )

        if run_generation:
            if evidence_blocks_path is None:
                raise ValueError("run_generation requires evidence_blocks_path.")
            LOGGER.info(
                "[%d/%d] Generation start qa_id=%s model=%s",
                item_index,
                len(items),
                item.id,
                active_generation_model,
            )
            generated = answer_question(
                question=item.question,
                graph_path=graph_path,
                evidence_blocks_path=evidence_blocks_path,
                model=active_generation_model,
                vdb_manifest_path=vdb_manifest_path,
            )
            generation_rows.append(
                {
                    "qa_id": item.id,
                    "question": item.question,
                    "answer": generated.get("answer", ""),
                    "reference_answer": item.reference_answer,
                    "generation_route": generated.get("generation_route", ""),
                    "used_multimodal": generated.get("used_multimodal", False),
                    "native_evidence_required": generated.get("native_evidence_required", False),
                    "shown_crop_ids": [crop.get("id") for crop in generated.get("shown_crops", [])],
                    "missing_crop_ids": [crop.get("id") for crop in generated.get("missing_crops", [])],
                }
            )
            generation_rows[-1]["metrics"] = evaluate_generation_item(
                item,
                generation_rows[-1],
            )
            LOGGER.info(
                "[%d/%d] Generation done qa_id=%s route=%s used_multimodal=%s shown_crops=%d",
                item_index,
                len(items),
                item.id,
                generation_rows[-1].get("generation_route", ""),
                generation_rows[-1].get("used_multimodal", False),
                len(generation_rows[-1].get("shown_crop_ids", [])),
            )
            if run_judge:
                LOGGER.info(
                    "[%d/%d] Judge start qa_id=%s model=%s",
                    item_index,
                    len(items),
                    item.id,
                    active_judge_model,
                )
                generation_rows[-1]["context_data"] = generated.get("context_data", "")
                generation_rows[-1]["judge"] = judge_generation_item(
                    item,
                    generation_rows[-1],
                    model=active_judge_model,
                )
                generation_rows[-1]["metrics"].update(
                    judge_metrics(generation_rows[-1]["judge"])
                )
                LOGGER.info("[%d/%d] Judge done qa_id=%s", item_index, len(items), item.id)
        elif run_judge:
            raise ValueError("run_judge requires run_generation=True.")

    return {
        "qa_path": str(qa_path),
        "graph_path": str(graph_path),
        "evidence_blocks_path": str(evidence_blocks_path) if evidence_blocks_path else "",
        "parsed_dir": str(parsed_dir) if parsed_dir else "",
        "baselines": list(baselines),
        "top_k": top_k,
        "node_score_threshold": node_score_threshold,
        "k_values": list(k_values),
        "item_count": len(items),
        "aggregate": {
            baseline: aggregate_metrics(
                [row for row in rows if row.get("baseline") == baseline]
            )
            for baseline in baselines
        },
        "items": rows,
        "generation": generation_rows,
        "generation_aggregate": aggregate_metrics(generation_rows),
        "judge_model": active_judge_model if run_judge else "",
    }


def evaluate_ablation_matrix(
    *,
    qa_path: str | Path,
    graph_path: str | Path,
    evidence_blocks_path: str | Path | None = None,
    parsed_dir: str | Path | None = None,
    vdb_manifest_path: str | Path | None = None,
    baselines: Sequence[str],
    model: str | None = None,
    top_k_values: Sequence[int],
    node_score_threshold_values: Sequence[float | None],
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> dict[str, Any]:
    """Run a retrieval ablation matrix over top-k and node threshold settings."""
    runs: list[dict[str, Any]] = []
    for top_k in top_k_values:
        for threshold in node_score_threshold_values:
            payload = evaluate_qa_file(
                qa_path=qa_path,
                graph_path=graph_path,
                evidence_blocks_path=evidence_blocks_path,
                parsed_dir=parsed_dir,
                vdb_manifest_path=vdb_manifest_path,
                baselines=baselines,
                model=model,
                top_k=top_k,
                node_score_threshold=threshold,
                k_values=k_values,
                run_generation=False,
            )
            runs.append(
                {
                    "top_k": top_k,
                    "node_score_threshold": threshold,
                    "aggregate": payload["aggregate"],
                }
            )
    return {
        "qa_path": str(qa_path),
        "graph_path": str(graph_path),
        "evidence_blocks_path": str(evidence_blocks_path) if evidence_blocks_path else "",
        "parsed_dir": str(parsed_dir) if parsed_dir else "",
        "baselines": list(baselines),
        "k_values": list(k_values),
        "ablation_axes": {
            "top_k_values": list(top_k_values),
            "node_score_threshold_values": list(node_score_threshold_values),
        },
        "runs": runs,
    }


def write_evaluation_report(payload: Mapping[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def _gold_payload(item: QAItem) -> dict[str, Any]:
    return {
        "hyperedge_ids": item.gold_hyperedge_ids,
        "evidence_block_ids": item.gold_evidence_block_ids,
        "node_ids": item.gold_node_ids,
        "pages": item.gold_pages,
        "tags": item.tags,
        "requires_visual": item.requires_visual,
    }


def _retrieved_payload(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "hyperedge_ids": result.get("hyperedge_ids", []),
        "evidence_block_ids": result.get("evidence_block_ids", []),
        "node_ids": result.get("node_ids", []),
        "pages": result.get("pages", []),
        "retrieval_policy": result.get("retrieval_policy", ""),
        "query_extraction": result.get("query_extraction", {}),
    }
