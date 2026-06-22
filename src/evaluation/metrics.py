"""Retrieval metrics for manually annotated QA items."""

from __future__ import annotations

import re
from statistics import mean
from typing import Any, Mapping, Sequence

from .qa import QAItem

DEFAULT_K_VALUES = (1, 5, 10, 20)


def evaluate_retrieval_item(
    qa: QAItem,
    result: Mapping[str, Any],
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> dict[str, Any]:
    """Compute target-specific retrieval metrics for one QA item."""
    ranked = {
        "hyperedges": _strings(result.get("hyperedge_ids", [])),
        "evidence_blocks": _strings(result.get("evidence_block_ids", [])),
        "nodes": _strings(result.get("node_ids", [])),
        "pages": [str(page) for page in _positive_ints(result.get("pages", []))],
    }
    gold = {
        "hyperedges": qa.gold_hyperedge_ids,
        "evidence_blocks": qa.gold_evidence_block_ids,
        "nodes": qa.gold_node_ids,
        "pages": [str(page) for page in qa.gold_pages],
    }

    metrics: dict[str, Any] = {}
    for target, gold_ids in gold.items():
        if not gold_ids:
            continue
        target_ranked = ranked[target]
        for k in k_values:
            metrics[f"{target}_recall@{k}"] = recall_at_k(target_ranked, gold_ids, k)
            metrics[f"{target}_precision@{k}"] = precision_at_k(target_ranked, gold_ids, k)
        metrics[f"{target}_mrr"] = reciprocal_rank(target_ranked, gold_ids)
        metrics[f"{target}_first_rank"] = first_rank(target_ranked, gold_ids)
    return metrics


def aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean metrics over rows, ignoring missing metric keys."""
    values: dict[str, list[float]] = {}
    for row in rows:
        for key, value in row.get("metrics", {}).items():
            if isinstance(value, (int, float)):
                values.setdefault(key, []).append(float(value))
    return {
        key: round(mean(items), 6)
        for key, items in sorted(values.items())
        if items
    }


def evaluate_generation_item(
    qa: QAItem,
    generated: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute deterministic generation checks without an LLM judge."""
    answer = str(generated.get("answer", "")).strip()
    shown_crop_ids = _strings(generated.get("shown_crop_ids", []))
    missing_crop_ids = _strings(generated.get("missing_crop_ids", []))
    citation_count = len(re.findall(r"\[(?:H:h_\d+|S\d+|EB:eb_\d+)", answer))
    crop_marker_count = len(re.findall(r"\[SHOW_CROP:eb_\d+\]", answer))
    expected_crops = qa.gold_evidence_block_ids if qa.requires_visual else []
    return {
        "answer_nonempty": 1.0 if answer else 0.0,
        "reference_token_recall": reference_token_recall(
            answer,
            qa.reference_answer,
        ),
        "citation_count": float(citation_count),
        "crop_marker_count": float(crop_marker_count),
        "expected_crop_recall": recall_at_k(
            shown_crop_ids,
            expected_crops,
            len(shown_crop_ids),
        )
        if expected_crops
        else 0.0,
        "missing_crop_count": float(len(missing_crop_ids)),
        "used_multimodal_expected": 1.0
        if qa.requires_visual and generated.get("used_multimodal")
        else 0.0,
    }


def reference_token_recall(answer: str, reference_answer: str) -> float:
    """Fraction of reference content tokens present in the generated answer."""
    reference_tokens = set(_content_tokens(reference_answer))
    if not reference_tokens:
        return 0.0
    answer_tokens = set(_content_tokens(answer))
    return len(reference_tokens.intersection(answer_tokens)) / len(reference_tokens)


def recall_at_k(ranked_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    hits = gold.intersection(ranked_ids[:k])
    return len(hits) / len(gold)


def precision_at_k(ranked_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    if k <= 0:
        return 0.0
    retrieved = ranked_ids[:k]
    if not retrieved:
        return 0.0
    return len(set(gold_ids).intersection(retrieved)) / len(retrieved)


def reciprocal_rank(ranked_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    rank = first_rank(ranked_ids, gold_ids)
    if rank is None:
        return 0.0
    return 1.0 / rank


def first_rank(ranked_ids: Sequence[str], gold_ids: Sequence[str]) -> int | None:
    gold = set(gold_ids)
    for index, item_id in enumerate(ranked_ids, start=1):
        if item_id in gold:
            return index
    return None


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        if text and text not in seen:
            result.append(text)
            seen.add(text)
    return result


def _positive_ints(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    result: list[int] = []
    seen: set[int] = set()
    for item in value:
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in seen:
            result.append(number)
            seen.add(number)
    return result


def _content_tokens(text: str) -> list[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    }
    return [
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.casefold())
        if len(token) >= 2 and token not in stopwords
    ]
