"""RQ1 evaluation runner over existing QA sets.

This module reads or creates an RQ1 QA set, asks the project generation
pipeline to produce short RQ1 answers, asks a reference model for a direct
answer, and runs an LLM judge unless disabled.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import string
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.construction._dotenv import load_dotenv  # noqa: E402
from src.evaluation.rq1.policy import RQ1_QA_POLICY_VERSION  # noqa: E402
from src.evaluation.rq1.validation import (  # noqa: E402
    build_qa_validation_summary,
    validate_qa_row,
    validate_qa_rows,
)
from src.generation.generate import generate_answer  # noqa: E402
from src.tools.config import generation_llm_model  # noqa: E402
from src.tools.llm import call_llm_json, supports_temperature_zero  # noqa: E402

EVALUATION_MODE = "rq1_existing_qa_evaluation"
EVALUATION_RUNNER_VERSION = "rq1-eval-v2"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

HGRAG_GENERATION_METRICS = (
    "comprehensiveness",
    "knowledgeability",
    "correctness",
    "relevance",
    "diversity",
    "logical_coherence",
    "factuality",
)

JUDGE_SYSTEM_PROMPT = """\
You are grading RQ1 short-answer predictions.

Judge whether the generated answer correctly answers the question. The gold
answer and reference model answer are helpful references, not exact strings to
match. Some gold answers may contain extra context, process details, or wording
that is not required by the question.

Rules:
- Grade the generated answer against the question first.
- Use the reference model answer as the direct-answer baseline when it clearly
  answers the question. Use the gold answer as secondary context.
- Accept equivalent aliases, casing differences, singular/plural differences,
  and harmless wording differences.
- Accept numeric answers if they are equivalent or clearly within rounding
  tolerance implied by the question or reference answer.
- If the generated answer gives the exact answer requested by the question,
  mark correct even if it is shorter than the gold answer or omits extra gold
  context.
- If the generated answer includes the correct answer plus extra explanation,
  mark correct unless the extra content changes or contradicts the answer.
- Mark partial when the answer is relevant and partly correct but incomplete,
  underspecified, or ambiguous for the question.
- Mark incorrect when the answer does not answer the question, contradicts the
  correct answer, gives the wrong entity/value/relation, or says "unknown" when
  the question is answerable from the reference.
- Do not require explanations in the generated answer; RQ1 expects short final
  answers.

Return JSON only.
"""

GENERATION_QUALITY_SYSTEM_PROMPT = """\
You are evaluating a generated RQ1 answer using the HyperGraphRAG generation
quality rubric.

RQ1 measures representational richness preservation: whether multimodal
evidence such as charts, tables, diagrams, formulas, and layout regions remains
answerable after HyperGraphRAG retrieval and native evidence inspection.

Score each metric on a 0-10 integer scale:
- comprehensiveness: whether all important answer-relevant aspects are covered.
- knowledgeability: whether the answer reflects domain-relevant understanding.
- correctness: whether the answer is logically and factually correct.
- relevance: whether the answer directly addresses the question.
- diversity: whether the retrieved reasoning path preserves distinct visual or
  structural information instead of collapsing to generic text.
- logical_coherence: whether the answer follows from the retrieved/inspected
  evidence without contradiction.
- factuality: whether the answer is grounded in verifiable retrieved or
  inspected evidence.

Use the gold answer and reference model answer as references, not exact strings.
Do not reward long explanations; RQ1 expects short direct answers.

Return JSON only.
"""

REFERENCE_ANSWER_SYSTEM_PROMPT = """\
You are the reference answer model for RQ1 evaluation.

Answer the question directly. Use the attached visual source when provided.
The gold answer is only a fallback/reference; it may include extra explanation
or process detail. Return the shortest answer that directly answers the
question. Do not include explanation, citations, markdown, prefixes, or source
IDs. If the source and reference do not support an answer, return exactly:
unknown

Return JSON only.
"""


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    load_dotenv(PROJECT_ROOT / ".env")

    qa_dir = default_qa_dir(args.corpus)
    if args.judge_only:
        run_judge_only(args=args, qa_dir=qa_dir)
        return

    graph_path, evidence_path = resolve_paths(corpus_id=args.corpus)
    qa_path = resolve_optional_project_path(args.qa_set, qa_dir / "qa_set.jsonl")
    ensure_qa_set_exists(corpus_id=args.corpus, qa_path=qa_path, args=args)
    items = load_jsonl(qa_path)
    selected = slice_items(items, offset=args.offset, limit=effective_limit(args))
    validate_qa_rows(selected, qa_path=qa_path)
    if args.validate_only:
        summary = build_qa_validation_summary(selected)
        log(
            f"Validated {len(selected)} RQ1 QA row(s): {qa_path} | "
            f"categories={summary['by_category']} | "
            f"visual_dependencies={summary['by_visual_dependency']} | "
            f"visual_reasoning_types={summary['by_visual_reasoning_type']}"
        )
        return

    output_path = resolve_optional_project_path(args.output, qa_dir / "rq1_answers.jsonl")
    model = generation_llm_model()
    judge_model = args.judge_model or os.environ.get("EVALUATION_MODEL") or model
    reference_model = (
        args.reference_model
        or os.environ.get("REFERENCE_MODEL")
        or judge_model
    )

    log(f"QA set: {qa_path}")
    log(f"Output: {output_path}")
    log(f"Graph: {graph_path}")
    log(f"Evidence blocks: {evidence_path}")
    log("Mode: evaluation only; reads existing QA set and does not generate QA pairs")
    log(f"Model: {model}")
    log(
        "Answer mode: rq1; normal retrieve/invest static generation; "
        "answer-only finalization; crop display disabled"
    )
    if args.skip_judge:
        log("Judge: disabled")
    else:
        log(f"Reference model: {reference_model}")
        log(f"Judge model: {judge_model}")

    judged_rows: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(selected, start=1):
            question = str(item.get("question", "")).strip()
            if not question:
                continue
            log(f"[{index}/{len(selected)}] answering {item.get('id', '')}")
            result = generate_answer(
                question=question,
                graph_path=graph_path,
                evidence_blocks_path=evidence_path,
                model=model,
                answer_mode="rq1",
                progress_callback=None if args.no_progress else progress_log,
            )
            grade = item.get("grade", {})
            if not isinstance(grade, Mapping):
                grade = {}
            row = {
                "id": item.get("id", ""),
                "source_id": item.get("source_id", ""),
                "source_path": item.get("source_path", ""),
                "source_page_number": item.get("source_page_number"),
                "source_visual_metadata": item.get("source_visual_metadata", {}),
                "source_visual_context": item.get("source_visual_context", {}),
                "source_text_context": item.get("source_text_context", {}),
                "rq1_policy_version": item.get("rq1_policy_version", ""),
                "rq1_quality_checks": item.get("rq1_quality_checks", {}),
                "qa_grade": dict(grade),
                "visual_dependency": grade.get("visual_dependency", ""),
                "visual_artifact_type": grade.get("visual_artifact_type", ""),
                "visual_reasoning_type": grade.get("visual_reasoning_type", ""),
                "category": item.get("category", ""),
                "question": question,
                "gold_answer": item.get("answer", ""),
                "generated_answer": result.get("answer", ""),
                "reference_answer": "",
                "reference_model": "",
                "reference_answer_source": "",
                "evaluation_mode": EVALUATION_MODE,
                "evaluation_runner_version": EVALUATION_RUNNER_VERSION,
                "answer_mode": result.get("answer_mode", "rq1"),
                "route": result.get("route", ""),
                "answer_source_selection": result.get("answer_source_selection", {}),
                "tool_trace": build_tool_trace(result),
                "tool_calls": result.get("tool_calls", []),
                "observations": result.get("observations", []),
            }
            row["multimodal_evaluation"] = build_multimodal_evaluation(
                row=row,
                result=result,
            )
            if args.skip_judge:
                row["hypergraphrag_scores"] = build_hypergraphrag_scores(
                    row=row,
                    model=None,
                )
                row["judge"] = {
                    "enabled": False,
                    "model": "",
                    "verdict": "",
                    "score": None,
                    "correct": None,
                    "partial": None,
                    "rationale": "judge skipped",
                    "normalized_exact_match": normalized_exact_match(
                        row["generated_answer"], row["gold_answer"]
                    ),
                }
            else:
                log(f"[{index}/{len(selected)}] generating reference answer...")
                reference = generate_reference_answer(
                    row=row,
                    model=reference_model,
                    corpus_id=args.corpus,
                )
                row.update(reference)
                log(
                    f"[{index}/{len(selected)}] reference="
                    f"{row.get('reference_answer', '')}"
                )
                log(f"[{index}/{len(selected)}] judging answer...")
                row["judge"] = judge_answer(row=row, model=judge_model)
                row["hypergraphrag_scores"] = build_hypergraphrag_scores(
                    row=row,
                    model=judge_model,
                )
                log(
                    f"[{index}/{len(selected)}] judge={row['judge']['verdict']} "
                    f"score={row['judge']['score']}"
                )
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
            handle.flush()
            judged_rows.append(row)
            log(f"[{index}/{len(selected)}] answer={row['generated_answer']}")

    summary_path = resolve_optional_project_path(
        args.summary_output,
        qa_dir / "rq1_scores.json",
    )
    if summary_path and not args.skip_judge:
        write_json(summary_path, build_score_summary(judged_rows, judge_model=judge_model))
        log(f"Wrote judge summary: {summary_path}")
    print_answer_table(judged_rows)
    log(f"Wrote {len(selected)} prediction row(s): {output_path}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RQ1 evaluation over an existing QA set."
    )
    parser.add_argument(
        "corpus",
        help="Corpus ID under data/evidence_blocks, for example nvidia.",
    )
    parser.add_argument(
        "--qa-set",
        default=None,
        help="QA JSONL. Defaults to data/qa/<corpus>/qa_set.jsonl.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL path. Defaults to data/qa/<corpus>/rq1_answers.jsonl.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge model. Defaults to EVALUATION_MODEL, then the generation model.",
    )
    parser.add_argument(
        "--reference-model",
        default=None,
        help="Reference answer model. Defaults to REFERENCE_MODEL, then the judge model.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Only produce system answers; do not run the LLM judge.",
    )
    parser.add_argument(
        "--judge-only",
        action="store_true",
        help="Only judge an existing answer JSONL; do not produce new system answers.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the QA set against RQ1 visual-dependence rules and exit.",
    )
    parser.add_argument(
        "--answers",
        default=None,
        help=(
            "Existing answers JSONL for --judge-only. Defaults to "
            "data/qa/<corpus>/rq1_answers.jsonl."
        ),
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Judge summary JSON path. Defaults to data/qa/<corpus>/rq1_scores.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum rows to process. Required unless --all or --validate-only is set.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all rows explicitly.",
    )
    parser.add_argument("--offset", type=int, default=0, help="Number of rows to skip.")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Hide inner generation progress logs.",
    )
    args = parser.parse_args(argv)
    if args.judge_only and args.skip_judge:
        raise SystemExit("--judge-only cannot be used with --skip-judge.")
    if args.judge_only and args.validate_only:
        raise SystemExit("--judge-only cannot be used with --validate-only.")
    if args.all and args.limit is not None:
        raise SystemExit("Use either --all or --limit, not both.")
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be 0 or greater.")
    if args.offset < 0:
        raise SystemExit("--offset must be 0 or greater.")
    if not args.validate_only and not args.all and args.limit is None:
        raise SystemExit(
            "Specify how many rows to process: use --limit N, or use --all "
            "to process every QA row."
        )
    return args


def effective_limit(args: argparse.Namespace) -> int:
    if args.limit is None:
        return 0
    return int(args.limit)


def run_judge_only(*, args: argparse.Namespace, qa_dir: Path) -> None:
    answers_path = resolve_optional_project_path(args.answers, qa_dir / "rq1_answers.jsonl")
    output_path = resolve_optional_project_path(args.output, answers_path)
    summary_path = resolve_optional_project_path(
        args.summary_output,
        qa_dir / "rq1_scores.json",
    )
    judge_model = (
        args.judge_model
        or os.environ.get("EVALUATION_MODEL")
        or generation_llm_model()
    )
    reference_model = (
        args.reference_model
        or os.environ.get("REFERENCE_MODEL")
        or judge_model
    )
    rows = load_jsonl(answers_path)
    selected = indexed_slice_items(rows, offset=args.offset, limit=effective_limit(args))
    validate_answer_rows(
        [row for _, row in selected],
        answers_path=answers_path,
    )

    log("Mode: judge only; reads existing answers and does not produce new answers")
    log(f"Answers: {answers_path}")
    log(f"Output: {output_path}")
    log(f"Reference model: {reference_model}")
    log(f"Judge model: {judge_model}")

    judged_rows: list[dict[str, Any]] = []
    output_rows = [dict(row) for row in rows]
    for display_index, (row_index, row) in enumerate(selected, start=1):
        judged_row = dict(row)
        judged_row["evaluation_mode"] = EVALUATION_MODE
        judged_row["evaluation_runner_version"] = EVALUATION_RUNNER_VERSION
        log(f"[{display_index}/{len(selected)}] generating reference answer...")
        reference = generate_reference_answer(
            row=judged_row,
            model=reference_model,
            corpus_id=args.corpus,
        )
        judged_row.update(reference)
        log(
            f"[{display_index}/{len(selected)}] reference="
            f"{judged_row.get('reference_answer', '')}"
        )
        if not isinstance(judged_row.get("multimodal_evaluation"), Mapping):
            judged_row["multimodal_evaluation"] = build_multimodal_evaluation(
                row=judged_row,
                result=judged_row,
            )
        log(f"[{display_index}/{len(selected)}] judging {judged_row.get('id', '')}")
        judged_row["judge"] = judge_answer(row=judged_row, model=judge_model)
        judged_row["hypergraphrag_scores"] = build_hypergraphrag_scores(
            row=judged_row,
            model=judge_model,
        )
        log(
            f"[{display_index}/{len(selected)}] judge={judged_row['judge']['verdict']} "
            f"score={judged_row['judge']['score']}"
        )
        judged_rows.append(judged_row)
        output_rows[row_index] = judged_row

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.resolve() == answers_path.resolve():
        write_jsonl(output_path, output_rows)
        log(f"Updated {len(judged_rows)} judged row(s) in: {output_path}")
    else:
        write_jsonl(output_path, judged_rows)
        log(f"Wrote {len(judged_rows)} judged row(s): {output_path}")

    if summary_path:
        write_json(summary_path, build_score_summary(judged_rows, judge_model=judge_model))
        log(f"Wrote judge summary: {summary_path}")
    print_answer_table(judged_rows)


def resolve_paths(
    *,
    corpus_id: str,
) -> tuple[Path, Path]:
    corpus = corpus_id.strip()
    if not corpus:
        raise SystemExit("Set a corpus ID, for example: circuit")

    root = PROJECT_ROOT / "data" / "evidence_blocks" / corpus
    graph_path = root / "linked_relational_hypergraph.json"
    evidence_path = root / "evidence_blocks.json"
    missing = [path for path in (graph_path, evidence_path) if not path.exists()]
    if missing:
        missing_list = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(
            f"Construct corpus '{corpus}' first:\n"
            f"  python -m src.construction {corpus}\n"
            f"Missing:\n{missing_list}"
        )
    return graph_path, evidence_path


def ensure_qa_set_exists(
    *,
    corpus_id: str,
    qa_path: Path,
    args: argparse.Namespace,
) -> None:
    if qa_path.exists():
        return

    raw_input = PROJECT_ROOT / "data" / "raw" / slugify(corpus_id)
    if not raw_input.exists():
        raise SystemExit(
            f"QA set is missing and raw source directory was not found:\n"
            f"  qa_set: {qa_path}\n"
            f"  raw:    {raw_input}\n"
            f"Add sources under data/raw/{slugify(corpus_id)} or pass --qa-set."
        )

    command = qa_generation_command(raw_input=raw_input, qa_path=qa_path, args=args)
    log(f"QA set missing: {qa_path}")
    log(f"Generating QA set from raw source: {raw_input}")
    log("QA generation command: " + " ".join(str(part) for part in command))
    completed = subprocess.run(command, cwd=PROJECT_ROOT)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    if not qa_path.exists():
        raise SystemExit(f"QA generation finished but did not create: {qa_path}")


def qa_generation_command(
    *,
    raw_input: Path,
    qa_path: Path,
    args: argparse.Namespace,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "src.evaluation.rq1.generate_qa_set",
        str(raw_input),
        "--output",
        str(qa_path),
    ]
    target_count = requested_qa_generation_count(args)
    if target_count > 0:
        command.extend(["--qa-count", str(target_count), "--allow-fewer"])
    return command


def requested_qa_generation_count(args: argparse.Namespace) -> int:
    if args.limit is None or int(args.limit) <= 0:
        return 0
    return int(args.offset) + int(args.limit)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if isinstance(item, Mapping):
                rows.append(dict(item))
    return rows


def slice_items(
    items: Sequence[Mapping[str, Any]],
    *,
    offset: int,
    limit: int,
) -> list[Mapping[str, Any]]:
    if offset < 0:
        raise SystemExit("--offset must be 0 or greater.")
    if limit < 0:
        raise SystemExit("--limit must be 0 or greater.")
    sliced = list(items[offset:])
    if limit > 0:
        return sliced[:limit]
    return sliced


def indexed_slice_items(
    items: Sequence[Mapping[str, Any]],
    *,
    offset: int,
    limit: int,
) -> list[tuple[int, Mapping[str, Any]]]:
    if offset < 0:
        raise SystemExit("--offset must be 0 or greater.")
    if limit < 0:
        raise SystemExit("--limit must be 0 or greater.")
    indexed = list(enumerate(items))[offset:]
    if limit > 0:
        return indexed[:limit]
    return indexed


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def resolve_optional_project_path(value: str | Path | None, default_path: Path) -> Path:
    if value is None:
        return default_path
    return resolve_project_path(value)


def default_qa_dir(corpus_id: str | None) -> Path:
    name = str(corpus_id or "rq1").strip() or "rq1"
    return PROJECT_ROOT / "data" / "qa" / slugify(name)


def slugify(value: str) -> str:
    import re

    slug = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()
    return slug or "rq1"


def progress_log(event: Mapping[str, Any]) -> None:
    message = str(event.get("message", "")).strip()
    details = [
        str(detail).strip()
        for detail in event.get("details", []) or []
        if str(detail).strip()
    ]
    if message and details:
        log(f"  {message} | {'; '.join(details)}")
    elif message:
        log(f"  {message}")


def build_tool_trace(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    calls = [
        call for call in result.get("tool_calls", []) or [] if isinstance(call, Mapping)
    ]
    observations = [
        observation
        for observation in result.get("observations", []) or []
        if isinstance(observation, Mapping)
    ]
    observation_by_call_id = {
        str(observation.get("call_id", "")): observation for observation in observations
    }
    return [
        {
            "call_id": call.get("id", ""),
            "tool": call.get("tool", ""),
            "arguments": call.get("arguments", {}),
            "reason": call.get("reason", ""),
            "repair_notes": call.get("repair_notes", []),
            "result": summarize_observation(observation_by_call_id.get(str(call.get("id", "")))),
        }
        for call in calls
    ]


def summarize_observation(observation: Mapping[str, Any] | None) -> dict[str, Any]:
    if not observation:
        return {}
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        data = {}
    tool = str(observation.get("tool", "")).strip()
    summary: dict[str, Any] = {
        "summary": observation.get("summary", ""),
        "error": observation.get("error", ""),
    }
    if tool in {"retrieve", "retrieve_hyperedge"}:
        hyperedges = [
            edge for edge in data.get("hyperedges", []) or [] if isinstance(edge, Mapping)
        ]
        nodes = [node for node in data.get("nodes", []) or [] if isinstance(node, Mapping)]
        summary.update(
            {
                "query": data.get("query", ""),
                "request": data.get("request", {}),
                "hyperedge_count": len(hyperedges),
                "node_count": len(nodes),
                "hyperedge_ids": [edge.get("hyperedge_id", "") for edge in hyperedges],
                "node_ids": [node.get("node_id", "") for node in nodes],
            }
        )
    elif tool == "expand":
        hyperedges = [
            edge for edge in data.get("hyperedges", []) or [] if isinstance(edge, Mapping)
        ]
        nodes = [node for node in data.get("nodes", []) or [] if isinstance(node, Mapping)]
        evidence_blocks = [
            block for block in data.get("evidence_blocks", []) or [] if isinstance(block, Mapping)
        ]
        summary.update(
            {
                "request": data.get("request", {}),
                "hyperedge_count": len(hyperedges),
                "node_count": len(nodes),
                "evidence_block_count": len(evidence_blocks),
                "hyperedge_ids": [edge.get("hyperedge_id", "") for edge in hyperedges],
                "node_ids": [node.get("node_id", "") for node in nodes],
                "evidence_block_ids": [
                    block.get("evidence_block_id", "") for block in evidence_blocks
                ],
            }
        )
    elif tool in {"crops", "invest_evidence_block"}:
        inspected = [
            block
            for block in data.get("inspected_crops", []) or []
            if isinstance(block, Mapping)
        ]
        summary.update(
            {
                "request": data.get("request", {}),
                "inspected_crop_count": len(inspected),
                "crop_ids": [block.get("evidence_block_id", "") for block in inspected],
            }
        )
    elif tool == "select_evidence":
        candidates = [
            block for block in data.get("candidates", []) or [] if isinstance(block, Mapping)
        ]
        summary.update(
            {
                "request": data.get("request", {}),
                "candidate_count": len(candidates),
                "selected_crop_ids": data.get("inspect_evidence_block_ids", []),
                "selection_notes": data.get("selection_notes", {}),
            }
        )
    return summary


def build_multimodal_evaluation(
    *,
    row: Mapping[str, Any],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    expected_page = coerce_page_number(row.get("source_page_number"))
    expected_source = str(row.get("source_path", "") or "").strip()
    observations = [
        observation
        for observation in result.get("observations", row.get("observations", [])) or []
        if isinstance(observation, Mapping)
    ]
    retrieved_pages: list[int] = []
    retrieved_hyperedge_ids: list[str] = []
    selected_crop_ids: list[str] = []
    inspected_crop_ids: list[str] = []
    inspected_pages: list[int] = []
    inspected_sources: list[str] = []
    relevant_crop_ids: list[str] = []

    selection = result.get("answer_source_selection", row.get("answer_source_selection", {}))
    if isinstance(selection, Mapping):
        selected_crop_ids.extend(_string_list(selection.get("crop_ids", [])))

    for observation in observations:
        data = observation.get("data", {})
        if not isinstance(data, Mapping):
            continue
        tool = str(observation.get("tool", "")).strip()
        if tool in {"retrieve", "retrieve_hyperedge"}:
            for edge in data.get("hyperedges", []) or []:
                if not isinstance(edge, Mapping):
                    continue
                edge_id = str(edge.get("hyperedge_id") or edge.get("id") or "").strip()
                if edge_id:
                    retrieved_hyperedge_ids.append(edge_id)
                for page in edge.get("pages", []) or []:
                    page_number = coerce_page_number(page)
                    if page_number is not None:
                        retrieved_pages.append(page_number)
        elif tool == "select_evidence":
            selected_crop_ids.extend(_string_list(data.get("inspect_evidence_block_ids", [])))
        elif tool in {"crops", "invest_evidence_block"}:
            for block in data.get("inspected_crops", []) or []:
                if not isinstance(block, Mapping):
                    continue
                crop_id = str(block.get("evidence_block_id") or "").strip()
                if crop_id:
                    inspected_crop_ids.append(crop_id)
                page_number = coerce_page_number(block.get("page"))
                if page_number is not None:
                    inspected_pages.append(page_number)
                source = str(block.get("source", "") or "").strip()
                if source:
                    inspected_sources.append(source)
            interpretation = data.get("crop_interpretation", {})
            if isinstance(interpretation, Mapping):
                for item in interpretation.get("items", []) or []:
                    if isinstance(item, Mapping) and item.get("relevant"):
                        crop_id = str(item.get("evidence_block_id") or "").strip()
                        if crop_id:
                            relevant_crop_ids.append(crop_id)

    retrieved_pages = _unique_ints(retrieved_pages)
    inspected_pages = _unique_ints(inspected_pages)
    selected_crop_ids = _unique_strings(selected_crop_ids)
    inspected_crop_ids = _unique_strings(inspected_crop_ids)
    relevant_crop_ids = _unique_strings(relevant_crop_ids)
    source_page_retrieved = expected_page is not None and expected_page in retrieved_pages
    source_page_inspected = expected_page is not None and expected_page in inspected_pages
    used_multimodal = bool(result.get("used_multimodal", row.get("used_multimodal", False)))
    source_path_inspected = bool(
        expected_source
        and any(expected_source in source or Path(expected_source).name in source for source in inspected_sources)
    )
    if source_page_inspected or source_path_inspected:
        coverage = 1.0
    elif relevant_crop_ids:
        coverage = 0.85
    elif used_multimodal and inspected_crop_ids:
        coverage = 0.7
    elif selected_crop_ids:
        coverage = 0.55
    elif source_page_retrieved:
        coverage = 0.4
    else:
        coverage = 0.0
    return {
        "expected_source_path": expected_source,
        "expected_source_page_number": expected_page,
        "retrieved_hyperedge_ids": _unique_strings(retrieved_hyperedge_ids),
        "retrieved_pages": retrieved_pages,
        "selected_crop_ids": selected_crop_ids,
        "inspected_crop_ids": inspected_crop_ids,
        "inspected_pages": inspected_pages,
        "relevant_crop_ids": relevant_crop_ids,
        "used_multimodal": used_multimodal,
        "source_page_retrieved": source_page_retrieved,
        "source_page_inspected": source_page_inspected,
        "source_path_inspected": source_path_inspected,
        "visual_source_coverage": coverage,
        "rsim_method": "rq1_visual_source_coverage",
    }


def build_hypergraphrag_scores(
    *,
    row: Mapping[str, Any],
    model: str | None,
) -> dict[str, Any]:
    em = answer_exact_match(row.get("gold_answer", ""), row.get("generated_answer", ""))
    f1 = answer_f1(row.get("gold_answer", ""), row.get("generated_answer", ""))
    multimodal_eval = row.get("multimodal_evaluation", {})
    rsim = 0.0
    if isinstance(multimodal_eval, Mapping):
        rsim = float(multimodal_eval.get("visual_source_coverage", 0.0) or 0.0)
    gen_quality = (
        generation_quality_score(row=row, model=model, f1_score=f1)
        if model
        else {
            "score": None,
            "explanation": {},
            "enabled": False,
            "reason": "generation quality judge skipped",
        }
    )
    return {
        "em": em,
        "f1": f1,
        "rsim": rsim,
        "rsim_method": "rq1_visual_source_coverage",
        "gen": gen_quality.get("score"),
        "gen_exp": gen_quality.get("explanation", {}),
        "generation_quality": gen_quality,
        "source": "HyperGraphRAG evaluation metrics adapted for RQ1 multimodal richness",
    }


def generation_quality_score(
    *,
    row: Mapping[str, Any],
    model: str,
    f1_score: float,
) -> dict[str, Any]:
    prompt = "\n".join(
        [
            "---Question---",
            str(row.get("question", "")).strip(),
            "",
            "---Gold answer---",
            str(row.get("gold_answer", "")).strip(),
            "",
            "---Reference model answer---",
            str(row.get("reference_answer", "")).strip(),
            "",
            "---Generated answer---",
            str(row.get("generated_answer", "")).strip(),
            "",
            "---Retrieved / inspected knowledge summary---",
            retrieved_knowledge_text(row),
            "",
            "---Multimodal evaluation trace---",
            json.dumps(row.get("multimodal_evaluation", {}), ensure_ascii=False, indent=2),
            "",
            "---Instructions---",
            "Score all seven HyperGraphRAG generation quality metrics.",
            "Use 0-10 integer scores. Return concise explanations.",
        ]
    )
    try:
        payload = call_llm_json(
            llm_request(
                model=model,
                system_prompt=GENERATION_QUALITY_SYSTEM_PROMPT,
                content=prompt,
                response_format=generation_quality_response_format(),
            ),
            stage="rq1_generation_quality_judge",
            context={"qa_id": row.get("id", "")},
        )
        raw_metrics = payload.get("metrics", {})
        if not isinstance(raw_metrics, Mapping):
            raw_metrics = {}
        explanation: dict[str, dict[str, Any]] = {}
        blended_scores: list[float] = []
        for metric in HGRAG_GENERATION_METRICS:
            item = raw_metrics.get(metric, {})
            if not isinstance(item, Mapping):
                item = {}
            raw_score = min(10, max(0, coerce_int(item.get("score"), default=5)))
            normalized_score = raw_score / 10
            blended = (normalized_score + f1_score) / 2
            blended_scores.append(blended)
            explanation[metric] = {
                "raw_score": raw_score,
                "score": blended,
                "explanation": str(item.get("explanation", "")).strip(),
            }
        return {
            "enabled": True,
            "model": model,
            "score": sum(blended_scores) / len(blended_scores) if blended_scores else 0.0,
            "explanation": explanation,
            "blend": "mean((metric_score/10 + f1) / 2), matching HyperGraphRAG eval_g.py",
        }
    except Exception as exc:
        explanation = {
            metric: {
                "raw_score": 5,
                "score": (0.5 + f1_score) / 2,
                "explanation": f"generation quality judge failed: {exc}",
            }
            for metric in HGRAG_GENERATION_METRICS
        }
        return {
            "enabled": True,
            "model": model,
            "score": sum(item["score"] for item in explanation.values()) / len(explanation),
            "explanation": explanation,
            "error": str(exc),
        }


def retrieved_knowledge_text(row: Mapping[str, Any]) -> str:
    chunks: list[str] = []
    for observation in row.get("observations", []) or []:
        if not isinstance(observation, Mapping):
            continue
        data = observation.get("data", {})
        if not isinstance(data, Mapping):
            continue
        for edge in data.get("hyperedges", []) or []:
            if isinstance(edge, Mapping):
                chunks.append(str(edge.get("description", "")))
                for block in edge.get("linked_evidence_blocks", []) or []:
                    if isinstance(block, Mapping):
                        chunks.append(str(block.get("projection_text", "")))
        interpretation = data.get("crop_interpretation", {})
        if isinstance(interpretation, Mapping):
            for item in interpretation.get("items", []) or []:
                if isinstance(item, Mapping):
                    chunks.append(str(item.get("answer", "")))
                    chunks.append(str(item.get("support", "")))
                    chunks.append(str(item.get("note", "")))
    return "\n".join(chunk for chunk in chunks if chunk.strip())[:12000]


def generate_reference_answer(
    *,
    row: Mapping[str, Any],
    model: str,
    corpus_id: str,
) -> dict[str, Any]:
    image_path = resolve_reference_image_path(row=row, corpus_id=corpus_id)
    user_text = "\n".join(
        [
            "---Question---",
            str(row.get("question", "")).strip(),
            "",
            "---Category---",
            str(row.get("category", "")).strip(),
            "",
            "---Gold answer reference---",
            str(row.get("gold_answer", "")).strip(),
            "",
            "---Instructions---",
            "Return only the direct answer to the question.",
            "Prefer the attached visual source when available.",
            "Use the gold answer only to resolve formatting or fallback uncertainty.",
        ]
    )
    try:
        payload = call_llm_json(
            llm_request(
                model=model,
                system_prompt=REFERENCE_ANSWER_SYSTEM_PROMPT,
                content=reference_content(user_text, image_path),
                response_format=reference_answer_response_format(),
            ),
            stage="rq1_reference_answer",
            context={"qa_id": row.get("id", "")},
        )
        answer = clean_reference_answer(payload.get("answer", ""))
        source = "visual_source" if image_path else "gold_reference"
        return {
            "reference_answer": answer,
            "reference_model": model,
            "reference_answer_source": source,
            "reference_image_path": safe_project_relative(image_path) if image_path else "",
        }
    except Exception as exc:
        return {
            "reference_answer": clean_reference_answer(row.get("gold_answer", "")),
            "reference_model": model,
            "reference_answer_source": f"gold_reference_after_error: {exc}",
            "reference_image_path": safe_project_relative(image_path) if image_path else "",
        }


def reference_content(text: str, image_path: Path | None) -> str | list[dict[str, Any]]:
    if image_path is None:
        return text
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return [
        {"type": "text", "text": text},
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
        },
    ]


def resolve_reference_image_path(
    *,
    row: Mapping[str, Any],
    corpus_id: str,
) -> Path | None:
    corpus = slugify(corpus_id)
    source_path = str(row.get("source_path", "") or "").strip()
    page_number = coerce_page_number(row.get("source_page_number"))
    source_id = str(row.get("source_id", "") or "").strip()

    if source_path:
        raw_path = resolve_raw_source_path(corpus=corpus, source_path=source_path)
        if raw_path and raw_path.suffix.lower() in IMAGE_EXTENSIONS:
            return raw_path

    if page_number is None:
        return None

    doc_slug = ""
    page_suffix = f"_page_{page_number:04d}"
    if source_id.endswith(page_suffix):
        doc_slug = source_id[: -len(page_suffix)]
    elif source_path:
        doc_slug = slugify(Path(source_path).with_suffix("").as_posix())
    if not doc_slug:
        return None

    page_dir = (
        PROJECT_ROOT
        / "data"
        / "parsed_pages"
        / corpus
        / doc_slug
        / f"page_{page_number:04d}"
    )
    page_image = page_dir / f"page_{page_number:04d}.png"
    if page_image.exists():
        return page_image
    return None


def resolve_raw_source_path(*, corpus: str, source_path: str) -> Path | None:
    path = Path(source_path).expanduser()
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend(
            [
                PROJECT_ROOT / source_path,
                PROJECT_ROOT / "data" / "raw" / corpus / source_path,
                PROJECT_ROOT / "data" / "raw" / source_path,
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def coerce_page_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    text = str(value or "").strip()
    if text.isdigit() and int(text) > 0:
        return int(text)
    return None


def clean_reference_answer(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(
        r"^(final answer|answer|reference answer)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if lines else "unknown"


def safe_project_relative(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def judge_answer(*, row: Mapping[str, Any], model: str) -> dict[str, Any]:
    exact = normalized_exact_match(
        row.get("generated_answer", ""),
        row.get("gold_answer", ""),
    )
    reference_exact = normalized_exact_match(
        row.get("generated_answer", ""),
        row.get("reference_answer", ""),
    )
    prompt = "\n".join(
        [
            "---Question---",
            str(row.get("question", "")).strip(),
            "",
            "---Category---",
            str(row.get("category", "")).strip(),
            "",
            "---Gold answer---",
            str(row.get("gold_answer", "")).strip(),
            "",
            "---Reference model answer---",
            str(row.get("reference_answer", "")).strip(),
            "",
            "---Reference answer source---",
            str(row.get("reference_answer_source", "")).strip(),
            "",
            "---Generated answer---",
            str(row.get("generated_answer", "")).strip(),
            "",
            "---Normalized exact match to gold---",
            str(exact),
            "",
            "---Normalized exact match to reference answer---",
            str(reference_exact),
            "",
            "---Instructions---",
            "Grade whether the generated answer correctly answers the question.",
            (
                "Use the reference model answer and gold answer as references, "
                "not as exact strings or required explanations."
            ),
            "Return a concise rationale.",
        ]
    )
    try:
        payload = call_llm_json(
            llm_request(
                model=model,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                content=prompt,
                response_format=judge_response_format(),
            ),
            stage="rq1_answer_judge",
            context={"qa_id": row.get("id", "")},
        )
        verdict = normalize_verdict(payload.get("verdict"))
        score = coerce_score(payload.get("score"))
        correct = bool(payload.get("correct", verdict == "correct"))
        partial = bool(payload.get("partial", verdict == "partial"))
        if verdict == "correct":
            correct = True
            partial = False
        elif verdict == "partial":
            correct = False
            partial = True
        else:
            correct = False
            partial = False
        return {
            "enabled": True,
            "model": model,
            "verdict": verdict,
            "score": score,
            "correct": correct,
            "partial": partial,
            "rationale": str(payload.get("rationale", "")).strip(),
            "normalized_exact_match": exact,
            "normalized_reference_exact_match": reference_exact,
        }
    except Exception as exc:
        return {
            "enabled": True,
            "model": model,
            "verdict": "error",
            "score": 0,
            "correct": False,
            "partial": False,
            "rationale": f"judge failed: {exc}",
            "normalized_exact_match": exact,
            "normalized_reference_exact_match": reference_exact,
        }


def llm_request(
    *,
    model: str,
    system_prompt: str,
    content: Any,
    response_format: Mapping[str, Any],
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "response_format": dict(response_format),
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0
    return request


def reference_answer_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "rq1_reference_answer",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["answer"],
                "properties": {
                    "answer": {"type": "string"},
                },
            },
        },
    }


def judge_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "rq1_answer_judge",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["verdict", "score", "correct", "partial", "rationale"],
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": ["correct", "partial", "incorrect"],
                    },
                    "score": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 5,
                    },
                    "correct": {"type": "boolean"},
                    "partial": {"type": "boolean"},
                    "rationale": {"type": "string"},
                },
            },
        },
    }


def generation_quality_response_format() -> dict[str, Any]:
    metric_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["score", "explanation"],
        "properties": {
            "score": {
                "type": "integer",
                "minimum": 0,
                "maximum": 10,
            },
            "explanation": {"type": "string"},
        },
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "rq1_generation_quality_judge",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["metrics"],
                "properties": {
                    "metrics": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": list(HGRAG_GENERATION_METRICS),
                        "properties": {
                            metric: metric_schema for metric in HGRAG_GENERATION_METRICS
                        },
                    }
                },
            },
        },
    }


def build_score_summary(rows: Sequence[Mapping[str, Any]], *, judge_model: str) -> dict[str, Any]:
    judged = [
        row for row in rows if isinstance(row.get("judge"), Mapping) and row["judge"].get("enabled")
    ]
    total = len(judged)
    correct = sum(1 for row in judged if bool(row["judge"].get("correct")))
    partial = sum(1 for row in judged if bool(row["judge"].get("partial")))
    incorrect = sum(
        1
        for row in judged
        if row["judge"].get("verdict") in {"incorrect", "error"}
    )
    scores = [
        int(row["judge"].get("score", 0))
        for row in judged
        if row["judge"].get("score") is not None
    ]
    hgrag_scores = [
        row.get("hypergraphrag_scores", {})
        for row in rows
        if isinstance(row.get("hypergraphrag_scores"), Mapping)
    ]
    multimodal_rows = [
        row.get("multimodal_evaluation", {})
        for row in rows
        if isinstance(row.get("multimodal_evaluation"), Mapping)
    ]
    return {
        "evaluation_mode": EVALUATION_MODE,
        "evaluation_runner_version": EVALUATION_RUNNER_VERSION,
        "rq1_qa_policy_version": RQ1_QA_POLICY_VERSION,
        "judge_model": judge_model,
        "total": total,
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect,
        "accuracy": correct / total if total else 0.0,
        "partial_credit_accuracy": (correct + 0.5 * partial) / total if total else 0.0,
        "mean_score": sum(scores) / len(scores) if scores else 0.0,
        "overall_em": mean_numeric(hgrag_scores, "em"),
        "overall_f1": mean_numeric(hgrag_scores, "f1"),
        "overall_rsim": mean_numeric(hgrag_scores, "rsim"),
        "overall_gen": mean_numeric(hgrag_scores, "gen"),
        "multimodal_richness": {
            "used_multimodal_rate": mean_bool(multimodal_rows, "used_multimodal"),
            "source_page_retrieved_rate": mean_bool(multimodal_rows, "source_page_retrieved"),
            "source_page_inspected_rate": mean_bool(multimodal_rows, "source_page_inspected"),
            "mean_visual_source_coverage": mean_numeric(
                multimodal_rows,
                "visual_source_coverage",
            ),
        },
        "by_category": build_group_summary(judged, field="category"),
        "by_visual_reasoning_type": build_group_summary(
            judged,
            field="visual_reasoning_type",
        ),
        "by_visual_dependency": build_group_summary(
            judged,
            field="visual_dependency",
        ),
    }


def build_group_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    field: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get(field, "") or "UNKNOWN")
        bucket = groups.setdefault(
            key,
            {"total": 0, "correct": 0, "partial": 0, "incorrect": 0, "score_sum": 0},
        )
        judge = row["judge"]
        bucket["total"] += 1
        bucket["score_sum"] += int(judge.get("score", 0) or 0)
        if judge.get("correct"):
            bucket["correct"] += 1
        elif judge.get("partial"):
            bucket["partial"] += 1
        else:
            bucket["incorrect"] += 1

    for bucket in groups.values():
        total_bucket = max(1, int(bucket["total"]))
        bucket["accuracy"] = bucket["correct"] / total_bucket
        bucket["partial_credit_accuracy"] = (
            bucket["correct"] + 0.5 * bucket["partial"]
        ) / total_bucket
        bucket["mean_score"] = bucket["score_sum"] / total_bucket
        del bucket["score_sum"]
    return groups


def mean_numeric(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    values: list[float] = []
    for row in rows:
        value = row.get(field)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return sum(values) / len(values) if values else 0.0


def mean_bool(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if bool(row.get(field))) / len(rows)


def print_answer_table(rows: Sequence[Mapping[str, Any]]) -> None:
    table = format_answer_table(rows)
    if not table:
        return
    log("Answer table:")
    print(table, file=sys.stderr, flush=True)


def format_answer_table(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    table_rows = [
        [
            "question id",
            "question",
            "generated answer",
            "golden answer",
            "score",
        ],
        ["---", "---", "---", "---", "---"],
    ]
    for row in rows:
        judge = row.get("judge", {})
        score = ""
        if isinstance(judge, Mapping) and judge.get("score") is not None:
            score = str(judge.get("score"))
        table_rows.append(
            [
                table_cell(row.get("id", ""), limit=80),
                table_cell(row.get("question", ""), limit=120),
                table_cell(row.get("generated_answer", ""), limit=100),
                table_cell(row.get("gold_answer", ""), limit=100),
                table_cell(score, limit=12),
            ]
        )
    return "\n".join("| " + " | ".join(cells) + " |" for cells in table_rows)


def table_cell(value: Any, *, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    text = text.replace("|", "\\|")
    if len(text) > limit:
        text = text[: max(0, limit - 3)].rstrip() + "..."
    return text


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def validate_answer_rows(rows: Sequence[Mapping[str, Any]], *, answers_path: Path) -> None:
    if not rows:
        raise SystemExit(f"No RQ1 answer rows selected for judging: {answers_path}")

    errors: list[str] = []
    for index, row in enumerate(rows, start=1):
        try:
            validate_answer_row(row, answers_path=answers_path)
        except ValueError as exc:
            errors.append(f"{answers_path}:{index} {exc}")
    if errors:
        preview = "\n".join(errors[:12])
        suffix = f"\n... {len(errors) - 12} more error(s)" if len(errors) > 12 else ""
        raise SystemExit(
            "RQ1 answer file failed validation. Regenerate answers with "
            "`python -m src.evaluation rq1 <corpus>` before judge-only scoring.\n"
            f"{preview}{suffix}"
        )


def validate_answer_row(row: Mapping[str, Any], *, answers_path: Path) -> None:
    missing = [
        field
        for field in (
            "question",
            "gold_answer",
            "generated_answer",
        )
        if not str(row.get(field, "")).strip()
    ]

    qa_grade = row.get("qa_grade")
    if not isinstance(qa_grade, Mapping):
        missing.append("qa_grade")
        qa_grade = {}

    for top_level_field, grade_field in (
        ("visual_dependency", "visual_dependency"),
        ("visual_artifact_type", "visual_artifact_type"),
        ("visual_reasoning_type", "visual_reasoning_type"),
    ):
        top_level_value = str(row.get(top_level_field, "")).strip()
        grade_value = str(qa_grade.get(grade_field, "")).strip()
        if not top_level_value:
            missing.append(top_level_field)
        elif grade_value and top_level_value != grade_value:
            missing.append(f"{top_level_field} must match qa_grade.{grade_field}")

    qa_like = dict(row)
    qa_like["answer"] = row.get("gold_answer", "")
    qa_like["grade"] = qa_grade
    for error in validate_qa_row(qa_like):
        missing.append(error)

    if missing:
        qa_id = str(row.get("id", "") or "<unknown>")
        raise ValueError(
            f"Cannot judge row {qa_id} in {answers_path}; invalid fields: {', '.join(missing)}"
        )


def normalized_exact_match(left: Any, right: Any) -> bool:
    return normalize_answer(left) == normalize_answer(right)


def normalize_answer(value: Any) -> str:
    text = str(value or "").casefold().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    text = re.sub(r"[.,;:!?]+$", "", text)
    return text


def answer_exact_match(gold_answer: Any, generated_answer: Any) -> float:
    return 1.0 if normalize_answer_for_metric(gold_answer) == normalize_answer_for_metric(generated_answer) else 0.0


def answer_f1(gold_answer: Any, generated_answer: Any) -> float:
    gold_tokens = normalize_answer_for_metric(gold_answer).split()
    predicted_tokens = normalize_answer_for_metric(generated_answer).split()
    if not gold_tokens or not predicted_tokens:
        return 0.0
    common = Counter(predicted_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(predicted_tokens)
    recall = same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def normalize_answer_for_metric(value: Any) -> str:
    text = str(value or "").lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def normalize_verdict(value: Any) -> str:
    verdict = str(value or "").strip().lower()
    if verdict in {"correct", "partial", "incorrect"}:
        return verdict
    return "incorrect"


def coerce_score(value: Any) -> int:
    try:
        score = int(value)
    except (TypeError, ValueError):
        return 0
    return min(5, max(0, score))


def coerce_int(value: Any, *, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Sequence):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _unique_strings(values: Sequence[Any]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            output.append(text)
    return output


def _unique_ints(values: Sequence[Any]) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number not in seen:
            seen.add(number)
            output.append(number)
    return output


def log(message: str) -> None:
    print(f"[rq1-eval] {message}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
