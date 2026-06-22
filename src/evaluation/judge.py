"""LLM judge for generated-answer evaluation."""

from __future__ import annotations

import json
from typing import Any, Mapping

from src.tools.config import evaluation_judge_model
from src.tools.llm import call_llm_json, supports_temperature_zero

from .qa import QAItem

MAX_CONTEXT_CHARS = 6000

JUDGE_SYSTEM_PROMPT = """\
You are an evaluation judge for a technical-document RAG system.
Score only what is supported by the provided reference, retrieved context, and
expected evidence identifiers. Do not reward unsupported plausible knowledge.
Return strict JSON.
"""


def judge_generation_item(
    qa: QAItem,
    generated: Mapping[str, Any],
    *,
    model: str | None = None,
) -> dict[str, Any]:
    """Run an LLM judge over one generated answer."""
    model = model or evaluation_judge_model()
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": _judge_prompt(qa, generated)},
        ],
        "response_format": _judge_response_format(),
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0
    raw = call_llm_json(
        request,
        stage="evaluation_generation_judge",
        context={"item_id": qa.id, "model": model},
    )
    return normalize_judge_result(raw)


def normalize_judge_result(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize judge JSON to stable numeric scores and text fields."""
    scores = raw.get("scores", {})
    if not isinstance(scores, Mapping):
        scores = {}
    return {
        "scores": {
            "faithfulness": _score(scores.get("faithfulness")),
            "answer_relevancy": _score(scores.get("answer_relevancy")),
            "citation_accuracy": _score(scores.get("citation_accuracy")),
            "visual_grounding": _score(scores.get("visual_grounding")),
        },
        "unsupported_claims": _strings(raw.get("unsupported_claims", []))[:10],
        "missing_evidence": _strings(raw.get("missing_evidence", []))[:10],
        "rationale": str(raw.get("rationale", "")).strip(),
    }


def judge_metrics(judge_result: Mapping[str, Any]) -> dict[str, float]:
    """Flatten judge scores for aggregation."""
    scores = judge_result.get("scores", {})
    if not isinstance(scores, Mapping):
        return {}
    return {
        f"judge_{key}": float(value)
        for key, value in scores.items()
        if isinstance(value, (int, float))
    }


def _judge_prompt(qa: QAItem, generated: Mapping[str, Any]) -> str:
    context = str(generated.get("context_data", "")).strip()
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[: MAX_CONTEXT_CHARS - 3].rstrip() + "..."
    payload = {
        "question": qa.question,
        "reference_answer": qa.reference_answer,
        "expected": {
            "hyperedge_ids": qa.gold_hyperedge_ids,
            "evidence_block_ids": qa.gold_evidence_block_ids,
            "node_ids": qa.gold_node_ids,
            "pages": qa.gold_pages,
            "requires_visual": qa.requires_visual,
        },
        "generated": {
            "answer": generated.get("answer", ""),
            "generation_route": generated.get("generation_route", ""),
            "used_multimodal": generated.get("used_multimodal", False),
            "shown_crop_ids": generated.get("shown_crop_ids", []),
            "missing_crop_ids": generated.get("missing_crop_ids", []),
        },
        "retrieved_context_excerpt": context,
    }
    return f"""\
Evaluate the generated answer.

Scoring rubric:
- faithfulness: 1.0 means all answer claims are supported by reference or retrieved context; 0.0 means mostly unsupported.
- answer_relevancy: 1.0 means the answer directly addresses the question; 0.0 means irrelevant.
- citation_accuracy: 1.0 means citations/evidence markers match support; 0.0 means missing or incorrect citations.
- visual_grounding: 1.0 means visual/crop requirements are satisfied when required; 0.0 means required visual evidence was not used or is wrong. If visual evidence is not required, score 1.0 unless the answer makes unsupported visual claims.

Input:
{compact_json(payload, max_chars=MAX_CONTEXT_CHARS + 3000)}
"""


def _judge_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "hypergraph_generation_judge",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "scores": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "faithfulness": {"type": "number"},
                            "answer_relevancy": {"type": "number"},
                            "citation_accuracy": {"type": "number"},
                            "visual_grounding": {"type": "number"},
                        },
                        "required": [
                            "faithfulness",
                            "answer_relevancy",
                            "citation_accuracy",
                            "visual_grounding",
                        ],
                    },
                    "unsupported_claims": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "missing_evidence": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "rationale": {"type": "string"},
                },
                "required": [
                    "scores",
                    "unsupported_claims",
                    "missing_evidence",
                    "rationale",
                ],
            },
        },
    }


def compact_json(payload: Mapping[str, Any], *, max_chars: int) -> str:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(score, 1.0))


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            result.append(text)
    return result
