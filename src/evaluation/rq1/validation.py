"""Validation for RQ1 visual-dependence QA sets."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation.rq1.policy import (
    MAX_SHORT_ANSWER_WORDS,
    MIN_CATEGORY_DIVERSITY_ROWS,
    MIN_DISTINCT_CATEGORIES,
    MIN_DISTINCT_REASONING_TYPES,
    MIN_REASONING_DIVERSITY_ROWS,
    RQ1_QA_POLICY_VERSION,
    VISUAL_REASONING_TYPES,
    matches_text_only_artifact_type,
    matches_text_only_question_pattern,
    normalize_policy_text,
    word_count,
)

CATEGORIES = {"FACT", "TREND", "COMPARISON", "RELATIONSHIP", "INTERPRETATION"}
VISUAL_DEPENDENCIES = {"high", "medium"}


def validate_qa_rows(rows: Sequence[Mapping[str, Any]], *, qa_path: Path) -> None:
    if not rows:
        raise SystemExit(f"No QA rows selected for RQ1 validation: {qa_path}")

    errors: list[str] = []
    for index, row in enumerate(rows, start=1):
        row_errors = validate_qa_row(row)
        if row_errors:
            qa_id = str(row.get("id", f"row_{index}"))
            for error in row_errors:
                errors.append(f"{qa_path}:{index} {qa_id}: {error}")
    errors.extend(validate_qa_dataset(rows, qa_path=qa_path))
    if errors:
        preview = "\n".join(errors[:12])
        suffix = f"\n... {len(errors) - 12} more error(s)" if len(errors) > 12 else ""
        raise SystemExit(
            "RQ1 QA set failed visual-dependence validation. "
            "Regenerate it with `python -m src.evaluation.rq1.generate_qa_set <corpus>`.\n"
            f"{preview}{suffix}"
        )


def validate_qa_dataset(rows: Sequence[Mapping[str, Any]], *, qa_path: Path) -> list[str]:
    errors: list[str] = []
    question_rows: dict[str, int] = {}
    categories: set[str] = set()
    reasoning_types: set[str] = set()
    for index, row in enumerate(rows, start=1):
        question_key = normalize_policy_text(row.get("question", ""))
        if question_key:
            first_index = question_rows.get(question_key)
            if first_index is None:
                question_rows[question_key] = index
            else:
                errors.append(
                    f"{qa_path}:{index} duplicates question from row {first_index}"
                )
        category = str(row.get("category", "")).strip().upper()
        if category:
            categories.add(category)
        grade = row.get("grade", {})
        if isinstance(grade, Mapping):
            reasoning_type = str(grade.get("visual_reasoning_type", "")).strip()
            if reasoning_type:
                reasoning_types.add(reasoning_type)

    if (
        len(rows) >= MIN_CATEGORY_DIVERSITY_ROWS
        and len(categories) < MIN_DISTINCT_CATEGORIES
    ):
        errors.append(
            f"{qa_path}: selected QA set has {len(categories)} distinct categories; "
            f"expected at least {MIN_DISTINCT_CATEGORIES} for {len(rows)} rows"
        )
    if (
        len(rows) >= MIN_REASONING_DIVERSITY_ROWS
        and len(reasoning_types) < MIN_DISTINCT_REASONING_TYPES
    ):
        errors.append(
            f"{qa_path}: selected QA set has "
            f"{len(reasoning_types)} distinct visual reasoning types; "
            f"expected at least {MIN_DISTINCT_REASONING_TYPES} for {len(rows)} rows"
        )
    return errors


def validate_qa_row(row: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in ("id", "source_id", "source_path", "question", "answer", "category"):
        if not str(row.get(field, "")).strip():
            errors.append(f"missing required field: {field}")

    answer = str(row.get("answer", "")).strip()
    if word_count(answer) > MAX_SHORT_ANSWER_WORDS:
        errors.append(f"answer must be short ({MAX_SHORT_ANSWER_WORDS} words or fewer)")

    quality_checks = row.get("rq1_quality_checks")
    if not isinstance(quality_checks, Mapping):
        errors.append("rq1_quality_checks is required")
    else:
        if bool(quality_checks.get("question_text_only_pattern", False)):
            errors.append("rq1_quality_checks.question_text_only_pattern must be false")
        if bool(quality_checks.get("answer_verbatim_in_text_context", True)):
            errors.append("rq1_quality_checks.answer_verbatim_in_text_context must be false")
        answer_word_count = coerce_count(quality_checks.get("answer_word_count"))
        if answer_word_count != word_count(answer):
            errors.append("rq1_quality_checks.answer_word_count must match answer")
        if answer_word_count > MAX_SHORT_ANSWER_WORDS:
            errors.append(
                f"rq1_quality_checks.answer_word_count must be {MAX_SHORT_ANSWER_WORDS} or fewer"
            )

    policy_version = str(row.get("rq1_policy_version", "")).strip()
    if policy_version != RQ1_QA_POLICY_VERSION:
        errors.append(f"rq1_policy_version must be {RQ1_QA_POLICY_VERSION}")

    visual_metadata = row.get("source_visual_metadata")
    if not isinstance(visual_metadata, Mapping):
        errors.append("source_visual_metadata is required")
    elif not bool(visual_metadata.get("visual_source", False)):
        errors.append("source_visual_metadata.visual_source must be true")
    elif not has_visual_signal(visual_metadata):
        errors.append("source_visual_metadata must include an image, table, or drawing signal")

    visual_context = row.get("source_visual_context")
    if not isinstance(visual_context, Mapping):
        errors.append("source_visual_context provenance is required")
    else:
        byte_count = coerce_count(visual_context.get("byte_count"))
        digest = str(visual_context.get("sha256", "")).strip().lower()
        mime_type = str(visual_context.get("mime_type", "")).strip()
        if byte_count <= 0:
            errors.append("source_visual_context.byte_count must be greater than 0")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            errors.append("source_visual_context.sha256 must be a SHA-256 hex digest")
        if not mime_type:
            errors.append("source_visual_context.mime_type is required")
        elif not mime_type.startswith("image/"):
            errors.append("source_visual_context.mime_type must be image/*")

    text_context = row.get("source_text_context")
    if not isinstance(text_context, Mapping):
        errors.append("source_text_context provenance is required")
    else:
        char_count = coerce_count(text_context.get("char_count"))
        digest = str(text_context.get("sha256", "")).strip().lower()
        if char_count < 0:
            errors.append("source_text_context.char_count must be 0 or greater")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            errors.append("source_text_context.sha256 must be a SHA-256 hex digest")

    category = str(row.get("category", "")).strip().upper()
    if category and category not in CATEGORIES:
        errors.append(f"unsupported category: {category}")

    grade = row.get("grade")
    if not isinstance(grade, Mapping):
        errors.append("missing grade object from visual-dependence generator")
        return errors

    if not bool(grade.get("keep", False)):
        errors.append("grade.keep must be true for kept QA rows")
    if bool(grade.get("text_only_answerable", True)):
        errors.append("grade.text_only_answerable must be false")

    grade_category = str(grade.get("category", "")).strip().upper()
    if grade_category and category and grade_category != category:
        errors.append("grade.category must match row category")

    visual_dependency = str(grade.get("visual_dependency", "")).strip().lower()
    if visual_dependency not in VISUAL_DEPENDENCIES:
        errors.append("grade.visual_dependency must be high or medium")

    if coerce_grade_score(grade.get("score")) < 4:
        errors.append("grade.score must be at least 4")

    text_only_filter = grade.get("text_only_filter")
    if not isinstance(text_only_filter, Mapping):
        errors.append("grade.text_only_filter is required")
    elif bool(text_only_filter.get("text_only_answerable", True)):
        errors.append("grade.text_only_filter.text_only_answerable must be false")

    visual_artifact_type = str(grade.get("visual_artifact_type", "")).strip().lower()
    if not visual_artifact_type or visual_artifact_type == "none":
        errors.append("grade.visual_artifact_type must name a visual artifact")
    elif matches_text_only_artifact_type(visual_artifact_type):
        errors.append("grade.visual_artifact_type must be a visual artifact, not text/prose")

    visual_reasoning_type = str(grade.get("visual_reasoning_type", "")).strip()
    if visual_reasoning_type not in VISUAL_REASONING_TYPES:
        errors.append("grade.visual_reasoning_type must be a supported visual reasoning type")

    if matches_text_only_question_pattern(str(row.get("question", ""))):
        errors.append("question matches known text-only/general-QA pattern")

    return errors


def build_qa_validation_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, int] = {}
    by_visual_dependency: dict[str, int] = {}
    by_visual_reasoning_type: dict[str, int] = {}
    for row in rows:
        category = str(row.get("category", "") or "UNKNOWN").strip().upper()
        by_category[category] = by_category.get(category, 0) + 1
        grade = row.get("grade", {})
        visual_dependency = (
            str(grade.get("visual_dependency", "") if isinstance(grade, Mapping) else "")
            .strip()
            .lower()
            or "unknown"
        )
        by_visual_dependency[visual_dependency] = (
            by_visual_dependency.get(visual_dependency, 0) + 1
        )
        visual_reasoning_type = (
            str(grade.get("visual_reasoning_type", "") if isinstance(grade, Mapping) else "")
            .strip()
            or "unknown"
        )
        by_visual_reasoning_type[visual_reasoning_type] = (
            by_visual_reasoning_type.get(visual_reasoning_type, 0) + 1
        )
    return {
        "by_category": by_category,
        "by_visual_dependency": by_visual_dependency,
        "by_visual_reasoning_type": by_visual_reasoning_type,
    }


def has_visual_signal(metadata: Mapping[str, Any]) -> bool:
    for field in ("image_count", "drawing_count", "table_count"):
        try:
            if int(metadata.get(field, 0) or 0) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return str(metadata.get("source_kind", "")).strip().lower() == "image"


def coerce_grade_score(value: Any) -> int:
    try:
        score = int(value)
    except (TypeError, ValueError):
        return 0
    return min(5, max(0, score))


def coerce_count(value: Any) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        return -1
    return max(-1, count)
