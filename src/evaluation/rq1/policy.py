"""Shared RQ1 visual-dependence policy metadata."""

from __future__ import annotations

import re
from typing import Any

RQ1_QA_POLICY_VERSION = "rq1-visual-dependence-v2"
MAX_SHORT_ANSWER_WORDS = 20
MIN_TEXT_BASELINE_ANSWER_CHARS = 4
MIN_CATEGORY_DIVERSITY_ROWS = 5
MIN_DISTINCT_CATEGORIES = 3
MIN_REASONING_DIVERSITY_ROWS = 5
MIN_DISTINCT_REASONING_TYPES = 3
VISUAL_REASONING_TYPES = (
    "visual_extraction",
    "visual_comparison",
    "ranking",
    "trend",
    "relative_magnitude",
    "visual_correlation",
    "structural_relationship",
    "layout_reasoning",
    "table_lookup",
    "counting",
    "evidence_conclusion",
)
TRIVIAL_TEXT_BASELINE_ANSWERS = {
    "a",
    "b",
    "c",
    "d",
    "yes",
    "no",
    "true",
    "false",
    "none",
    "n/a",
    "na",
}

TEXT_ONLY_QUESTION_PATTERNS = (
    r"\bwhat platform led\b",
    r"\bhow many benchmarks (were )?submitted\b",
    r"\bwhat system was used\b",
    r"\bwhat does .+ do\b",
    r"\bwhat trend is described\b",
    r"\bwhat (is|are|was|were) described\b",
    r"\baccording to (the )?(paragraph|caption|text|article|document|source)\b",
    r"\bwhat (does|do) (the )?(paragraph|caption|text|article|document) (say|state|mention)\b",
    r"\bin the (paragraph|caption|text|article|document)\b",
    r"\bfrom the (paragraph|caption|text|article|document)\b",
)

TEXT_ONLY_ARTIFACT_TYPE_PATTERNS = (
    r"\btext\b",
    r"\bparagraph\b",
    r"\bcaption\b",
    r"\btitle\b",
    r"\bprose\b",
    r"\bsummary\b",
    r"\bdocument\b",
    r"\barticle\b",
    r"\bpage text\b",
    r"\bocr\b",
)

RQ1_QA_POLICY = {
    "goal": "representational_richness_preservation",
    "visual_sources_only": True,
    "reject_text_only_answerable": True,
    "reject_answer_verbatim_in_text_baseline": True,
    "minimum_text_baseline_answer_chars": MIN_TEXT_BASELINE_ANSWER_CHARS,
    "requires_text_only_filter": True,
    "allowed_visual_dependencies": ("high", "medium"),
    "minimum_grade_score": 4,
    "maximum_short_answer_words": MAX_SHORT_ANSWER_WORDS,
    "requires_visual_artifact_type": True,
    "reject_text_only_artifact_types": True,
    "allowed_visual_reasoning_types": VISUAL_REASONING_TYPES,
    "minimum_category_diversity_rows": MIN_CATEGORY_DIVERSITY_ROWS,
    "minimum_distinct_categories": MIN_DISTINCT_CATEGORIES,
    "minimum_reasoning_diversity_rows": MIN_REASONING_DIVERSITY_ROWS,
    "minimum_distinct_reasoning_types": MIN_DISTINCT_REASONING_TYPES,
}


def normalize_policy_text(value: Any) -> str:
    text = str(value or "").casefold().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    text = re.sub(r"[.,;:!?]+$", "", text)
    return text


def word_count(value: Any) -> int:
    return len(re.findall(r"\S+", str(value or "").strip()))


def matches_text_only_question_pattern(question: Any) -> bool:
    normalized = normalize_policy_text(question)
    return any(re.search(pattern, normalized) for pattern in TEXT_ONLY_QUESTION_PATTERNS)


def matches_text_only_artifact_type(value: Any) -> bool:
    normalized = normalize_policy_text(value)
    return any(
        re.search(pattern, normalized) for pattern in TEXT_ONLY_ARTIFACT_TYPE_PATTERNS
    )


def answer_verbatim_in_text_baseline(answer: Any, text: Any) -> bool:
    normalized_answer = normalize_policy_text(answer)
    if (
        len(normalized_answer) < MIN_TEXT_BASELINE_ANSWER_CHARS
        or normalized_answer in TRIVIAL_TEXT_BASELINE_ANSWERS
    ):
        return False
    normalized_text = normalize_policy_text(text)
    if not normalized_text:
        return False
    return bool(
        re.search(
            rf"(?<!\w){re.escape(normalized_answer)}(?!\w)",
            normalized_text,
        )
    )
