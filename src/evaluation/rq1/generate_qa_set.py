"""Generate and grade RQ1 QA sets from source directories.

Each image is treated as one multimodal source. PDFs are rendered page by page
and each rendered page becomes one visual source. Text files are used only as
sidecar context for rejecting text-only QA; they are not standalone RQ1 sources.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import io
import json
import mimetypes
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.construction._dotenv import load_dotenv  # noqa: E402
from src.evaluation.rq1.policy import (  # noqa: E402
    MAX_SHORT_ANSWER_WORDS,
    RQ1_QA_POLICY,
    RQ1_QA_POLICY_VERSION,
    VISUAL_REASONING_TYPES,
    answer_verbatim_in_text_baseline,
    matches_text_only_artifact_type,
    matches_text_only_question_pattern,
    normalize_policy_text,
    word_count,
)
from src.evaluation.rq1.validation import validate_qa_row, validate_qa_rows  # noqa: E402
from src.tools.llm import call_llm_json, supports_temperature_zero  # noqa: E402

CATEGORIES = ("FACT", "TREND", "COMPARISON", "RELATIONSHIP", "INTERPRETATION")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
TEXT_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".tsv"}
PDF_EXTENSIONS = {".pdf"}
SKIP_FILENAMES = {
    "qa_set.jsonl",
    "qa_set_generation_raw.json",
    "qa_set_generation_review.json",
}

QA_SYSTEM_PROMPT = """\
You are creating an evaluation dataset for representational richness
preservation in multimodal retrieval systems.

This is NOT a general document QA benchmark.

Generate QA pairs only when they require inspection of the visual artifact
itself: chart, plot, graph, table, diagram, workflow, schematic, layout, spatial
arrangement, visual comparison, or visual evidence pattern.

Each question must have a single, stable, short answer. Do not generate a
question if several different visual observations could all reasonably be
accepted as correct. Avoid broad subjective wording such as "what visual feature
suggests...", "how does the arrangement imply...", "what indicates...", or
"what visual evidence supports..." unless the question is anchored to one
specific visible value, label, component, relation, row/column, region, or
comparison.

Critical rejection test:
"Could a reader answer this correctly after reading only the surrounding text,
caption, OCR text, title, summary, or nearby prose while never seeing the visual
artifact?"

If YES, do not generate that question.
If NO, the question is eligible.

Second rejection test:
"Could two careful readers give different short answers that are both
reasonable from the same visual source?"

If YES, do not generate that question. RQ1 needs visual-dependent questions
that are also judgeable.

The text context supplied with the image is a text-only baseline. Use it only to
identify page/source context and to avoid text-only questions. Do not base QA on
information that appears directly in that text. If a page contains no meaningful
visual artifact, return an empty items array.

Preferred question types:
- visual comparison
- trend identification from a chart or plot
- ranking or relative magnitude
- visual correlation
- structural relationships in a diagram/workflow/schematic
- layout-based reasoning
- table lookup requiring row/column interpretation
- evidence-based visual conclusions

Bad questions:
- What platform led across every category?
- How many items are mentioned in the caption?
- What system was used?
- What does NVLink do?
- What trend is described in the paragraph?
- What visual feature suggests the system is large?
- How does the visual arrangement imply scalability?
- What visual evidence supports the author's claim?

Good questions:
- Which plotted category shows the largest visual improvement?
- Which curve reaches the highest value?
- Which category has no corresponding comparison item?
- How many entries satisfy a given visual condition?
- Which component appears most connected in the diagram?
- Which labeled component connects the two modules in the diagram?
- Which row has the highest value in the table?

Categories:
* FACT: direct visual extraction or table cell lookup that requires locating the
  right visual element.
* TREND: progression, slope, increase/decrease, or temporal behavior visible in
  a chart/plot.
* COMPARISON: comparing entities, bars, curves, table rows/columns, regions, or
  visual components.
* RELATIONSHIP: visual correlation, dependency, connectivity, hierarchy, or
  structural linkage.
* INTERPRETATION: concise conclusion or implication supported by a specific
  visible value, label, component, relationship, or comparison.

Avoid duplicate reasoning paths. Answers must be short: single word, entity
name, yes/no, short phrase, number, or one short sentence.

Return as many high-quality visual-dependent questions as possible while
maintaining diversity. Return no items if the source cannot support visual-
dependent QA.
"""

QA_GRADER_PROMPT = """\
You are grading generated QA pairs for representational richness preservation.

A QA pair should remain only if it depends on the visual artifact itself.

Apply this test before keeping any item:
"Could a reader answer this correctly after reading only the surrounding text,
caption, OCR text, title, summary, or nearby prose while never seeing the visual
artifact?"

If YES, set text_only_answerable=true and keep=false.
If NO, set text_only_answerable=false and then judge quality.

Reject questions that can be answered from prose alone, even if they are true.
Reject generic document QA. Reject caption/title/OCR lookup. Reject questions
whose answer appears directly in the supplied text context without visual
inspection.
Reject questions with broad or subjective answer spaces. If multiple different
short answers could reasonably be correct from the same visual source, set
keep=false even if the question requires looking at the image.

Keep a QA pair only when:
- It is answerable from the provided visual source.
- It has one clear expected answer, not a broad set of plausible answers.
- It would become significantly harder or impossible if the visual artifact were
  replaced by a short textual summary.
- It requires visual comparison, trend/ranking, row/column interpretation,
  spatial/layout reasoning, structural linkage, visual correlation, or visual
  evidence-based conclusion.
- The answer is short.
- The category is appropriate.
- Its reasoning path is not a near-duplicate of another kept QA pair.

Visual dependency:
- high: impossible or very difficult without seeing the visual artifact.
- medium: visual artifact materially helps, but some text clues exist.
- low: answerable from text/caption/OCR/prose alone.

Assign one visual_reasoning_type:
- visual_extraction: locating a visible item or value.
- visual_comparison: comparing visual entities.
- ranking: choosing highest/lowest/largest/smallest.
- trend: reading change or progression.
- relative_magnitude: judging size/amount differences.
- visual_correlation: relating visual patterns.
- structural_relationship: reading connectivity, hierarchy, or dependency.
- layout_reasoning: using spatial arrangement or placement.
- table_lookup: using row/column structure.
- counting: counting entries that satisfy a visual condition.
- evidence_conclusion: drawing a short conclusion from visual evidence.

Only keep items with visual_dependency=high or medium and
text_only_answerable=false. Prefer high.

Return a score from 0 to 5:
5 = strong visual dependence, diverse, answerable, short answer
4 = usable visual-dependent question with minor weakness
3 = borderline visual dependence
0-2 = remove, including ambiguous multi-answer questions
"""

TEXT_ONLY_FILTER_PROMPT = """\
You are the text-only rejection filter for an RQ1 visual-dependence benchmark.

You will receive only the text baseline extracted from or around a visual
source. You will not see the image.

For each QA pair, decide whether a reader could answer it correctly from this
text alone while never seeing the visual artifact.

If the text alone contains the answer, states the same fact, or makes the
answer directly inferable from prose/caption/OCR/title/summary, set
text_only_answerable=true.

If the text is not enough and the reader would need to inspect the chart, plot,
table, diagram, workflow, layout, spatial arrangement, or visual comparison,
set text_only_answerable=false.

This filter is intentionally conservative: if the question is generic document
QA, prose lookup, caption lookup, title lookup, or OCR lookup, mark it
text_only_answerable=true.

Return one result per QA pair in the same order.
"""


@dataclass(frozen=True)
class SourceItem:
    source_id: str
    path: Path
    image_path: Path | None
    text_context: str
    page_number: int | None = None
    visual_metadata: Mapping[str, Any] | None = None


def main() -> None:
    args = parse_args()
    validate_args(args)
    load_dotenv(PROJECT_ROOT / ".env")

    input_path = resolve_input_path(args.input)
    output_dir = default_qa_output_dir(input_path)
    output_name = "qa_set_ungraded_debug.jsonl" if args.skip_grading else "qa_set.jsonl"
    output_path = resolve_output_path(args.output, output_dir / output_name)
    if output_path is None:
        raise SystemExit("--output cannot be empty.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = args.model or os.environ.get("EVALUATION_MODEL") or os.environ.get(
        "GENERATION_LLM_MODEL", "gpt-4o"
    )

    log(f"Input: {input_path}")
    log(f"Output: {output_path}")
    log(f"Model: {model}")
    log(f"Questions per source: {args.max_questions_per_source}")
    if args.qa_count > 0:
        log(f"Target kept QA pairs: {args.qa_count}")
    if args.max_sources > 0:
        log(f"Max sources: {args.max_sources}")

    with TemporaryDirectory(prefix="rq1_qa_sources_") as temp_dir:
        log("Discovering sources...")
        sources = discover_sources(
            input_path=input_path,
            recursive=not args.no_recursive,
            max_sources=args.max_sources,
            max_text_chars=args.max_text_chars,
            render_dir=Path(temp_dir),
            max_pdf_pages=args.max_pdf_pages,
            pdf_dpi=args.pdf_dpi,
        )
        if not sources:
            raise SystemExit(f"No supported sources found under: {input_path}")
        log(f"Discovered {len(sources)} visual source(s).")

        raw_runs: list[dict[str, Any]] = []
        candidate_rows: list[dict[str, Any]] = []

        for source_index, source in enumerate(sources, start=1):
            log(f"[{source_index}/{len(sources)}] Generating QA: {source.source_id}")
            generated = generate_qa_pairs(
                source=source,
                model=model,
                max_questions=args.max_questions_per_source,
            )
            items = normalize_qa_items(generated.get("items", []))
            log(f"[{source_index}/{len(sources)}] Generated {len(items)} candidate(s).")
            if args.skip_grading:
                graded_items = [
                    {
                        **item,
                        "grade": {
                            "keep": True,
                            "score": 5,
                            "reason": "grading skipped; visual-dependence filter not applied",
                            "category": item["category"],
                            "visual_dependency": "unknown",
                            "text_only_answerable": False,
                            "visual_artifact_type": "",
                            "visual_reasoning_type": "unknown",
                        },
                    }
                    for item in items
                ]
            else:
                log(f"[{source_index}/{len(sources)}] Running text-only rejection filter...")
                text_only = filter_text_only_answerability(
                    source=source,
                    model=model,
                    items=items,
                )
                filtered_items = attach_text_only_filters(
                    items,
                    text_only.get("items", []),
                )
                text_only_count = sum(
                    1
                    for item in filtered_items
                    if item.get("text_only_filter", {}).get("text_only_answerable")
                )
                log(
                    f"[{source_index}/{len(sources)}] Text-only answerable candidates: "
                    f"{text_only_count}/{len(filtered_items)}"
                )
                log(f"[{source_index}/{len(sources)}] Grading candidates...")
                graded = grade_qa_pairs(source=source, model=model, items=filtered_items)
                graded_items = merge_grades(filtered_items, graded.get("items", []))

            source_candidate_rows = [
                build_output_row(
                    source=source,
                    item=item,
                    index=index,
                    input_root=input_path if input_path.is_dir() else input_path.parent,
                )
                for index, item in enumerate(graded_items, start=1)
                if args.skip_grading or should_keep_item(item, min_score=args.min_score)
            ]
            if args.skip_grading:
                source_rows = source_candidate_rows
            else:
                source_rows = [
                    row for row in source_candidate_rows if not validate_qa_row(row)
                ]
                rejected_after_row_validation = len(source_candidate_rows) - len(source_rows)
                if rejected_after_row_validation:
                    log(
                        f"[{source_index}/{len(sources)}] Rejected "
                        f"{rejected_after_row_validation} candidate(s) with deterministic "
                        "RQ1 row validation."
                    )
            candidate_rows.extend(source_rows)
            raw_runs.append(
                {
                    "source_id": source.source_id,
                    "source_path": str(source.path),
                    "page_number": source.page_number,
                    "visual_metadata": dict(source.visual_metadata or {}),
                    "text_context": text_context_provenance(source.text_context),
                    "generated_count": len(items),
                    "valid_candidate_count": len(source_rows),
                    "selected_count": 0,
                    "items": graded_items,
                }
            )
            log(
                f"[{source_index}/{len(sources)}] Valid RQ1 candidate(s): "
                f"{len(source_rows)}; total candidates={len(candidate_rows)}."
            )

        log("Selecting final QA set for category, reasoning, and source diversity...")
        rows = select_diverse_output_rows(
            candidate_rows,
            seen_questions=set(),
            category_counts={},
            reasoning_type_counts={},
            source_counts={},
            limit=args.qa_count,
        )
        selected_by_source: dict[str, int] = {}
        for row in rows:
            source_id = str(row.get("source_id", "") or "unknown")
            selected_by_source[source_id] = selected_by_source.get(source_id, 0) + 1
        for raw_run in raw_runs:
            source_id = str(raw_run.get("source_id", "") or "unknown")
            raw_run["selected_count"] = selected_by_source.get(source_id, 0)
        log(f"Selected {len(rows)} QA pair(s) from {len(candidate_rows)} valid candidate(s).")

        raw_path = resolve_output_path(
            args.raw_output,
            output_dir
            / (
                "qa_set_ungraded_debug_raw.json"
                if args.skip_grading
                else "qa_set_generation_raw.json"
            ),
        )
        if raw_path:
            write_json(
                raw_path,
                {
                    "model": model,
                    "rq1_policy_version": RQ1_QA_POLICY_VERSION,
                    "rq1_policy": RQ1_QA_POLICY,
                    "sources": raw_runs,
                },
            )

        ensure_target_count(
            rows,
            target_count=args.qa_count,
            allow_fewer=args.allow_fewer,
            output_path=output_path,
        )

        if args.skip_grading:
            log("Skipping final RQ1 validation because --skip-grading was set.")
        else:
            log("Validating final RQ1 QA set before writing benchmark JSONL...")
            validate_qa_rows(rows, qa_path=output_path)

        write_jsonl(output_path, rows)
        log(f"Wrote {len(rows)} QA pairs: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and grade RQ1 QA pairs from a source directory."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="data/raw",
        help="Directory or single source file. Defaults to data/raw.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output JSONL path for kept QA pairs. Defaults to "
            "data/qa/<input-name>/qa_set.jsonl, or qa_set_ungraded_debug.jsonl "
            "with --skip-grading."
        ),
    )
    parser.add_argument(
        "--raw-output",
        default=None,
        help=(
            "Optional JSON path for generated and graded details. Defaults to "
            "data/qa/<input-name>/qa_set_generation_raw.json, or "
            "qa_set_ungraded_debug_raw.json with --skip-grading."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Evaluation model. Defaults to EVALUATION_MODEL, then "
            "GENERATION_LLM_MODEL, then gpt-4o."
        ),
    )
    parser.add_argument(
        "--max-sources",
        type=int,
        default=0,
        help="Maximum number of sources to process. 0 means all.",
    )
    parser.add_argument(
        "--questions-per-source",
        "--max-questions-per-source",
        dest="max_questions_per_source",
        type=int,
        default=12,
        help="Upper bound requested from the generator per source.",
    )
    parser.add_argument(
        "--qa-count",
        "--num-questions",
        "--questions",
        dest="qa_count",
        type=int,
        default=0,
        help="Target number of kept QA pairs. 0 means no total cap.",
    )
    parser.add_argument(
        "--allow-fewer",
        action="store_true",
        help=(
            "Allow writing fewer kept QA pairs than --qa-count when "
            "visual-dependent QA is exhausted."
        ),
    )
    parser.add_argument(
        "--max-text-chars",
        type=int,
        default=10000,
        help="Maximum sidecar text characters included per source.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=4,
        help="Minimum grader score to keep a QA pair.",
    )
    parser.add_argument(
        "--skip-grading",
        action="store_true",
        help="Debug only: write generated QA pairs without the visual-dependence grading pass.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only inspect direct children of the input directory.",
    )
    parser.add_argument(
        "--max-pdf-pages",
        type=int,
        default=0,
        help="Maximum pages rendered per PDF. 0 means all pages.",
    )
    parser.add_argument(
        "--pdf-dpi",
        type=int,
        default=150,
        help="DPI used when rendering PDF pages as image sources.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_questions_per_source <= 0:
        raise SystemExit("--questions-per-source must be greater than 0.")
    if args.qa_count < 0:
        raise SystemExit("--qa-count must be 0 or greater.")
    if args.max_sources < 0:
        raise SystemExit("--max-sources must be 0 or greater.")
    if args.max_pdf_pages < 0:
        raise SystemExit("--max-pdf-pages must be 0 or greater.")
    if args.pdf_dpi <= 0:
        raise SystemExit("--pdf-dpi must be greater than 0.")
    if args.skip_grading and args.output:
        output_name = Path(args.output).expanduser().name
        if output_name == "qa_set.jsonl":
            raise SystemExit(
                "--skip-grading cannot write qa_set.jsonl; use a debug output path."
            )


def ensure_target_count(
    rows: Sequence[Mapping[str, Any]],
    *,
    target_count: int,
    allow_fewer: bool,
    output_path: Path,
) -> None:
    if target_count <= 0 or len(rows) >= target_count:
        return
    message = (
        f"Generated {len(rows)} kept QA pair(s), fewer than requested "
        f"--qa-count {target_count}: {output_path}"
    )
    if allow_fewer:
        log(f"{message}; continuing because --allow-fewer was set.")
        return
    raise SystemExit(f"{message}. Use --allow-fewer to write a smaller QA set.")


def resolve_input_path(value: str) -> Path:
    raw_path = Path(value).expanduser()
    candidates: list[Path]
    if raw_path.is_absolute():
        candidates = [raw_path]
    else:
        candidates = [
            PROJECT_ROOT / raw_path,
            PROJECT_ROOT / "data" / "raw" / raw_path,
        ]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    if raw_path.is_absolute() or raw_path.parts[:2] == ("data", "raw"):
        return candidates[0].resolve()
    return candidates[-1].resolve()


def default_qa_output_dir(input_path: Path) -> Path:
    raw_root = PROJECT_ROOT / "data" / "raw"
    try:
        relative = input_path.relative_to(raw_root)
    except ValueError:
        relative = None

    if relative is not None and relative.parts:
        name = (
            input_path.stem
            if input_path.is_file() and len(relative.parts) == 1
            else relative.parts[0]
        )
    else:
        name = input_path.stem if input_path.is_file() else input_path.name
    return PROJECT_ROOT / "data" / "qa" / slugify(name)


def resolve_output_path(value: str | None, default_path: Path) -> Path | None:
    if value is None:
        return default_path
    if not str(value).strip():
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def discover_sources(
    *,
    input_path: Path,
    recursive: bool,
    max_sources: int,
    max_text_chars: int,
    render_dir: Path,
    max_pdf_pages: int,
    pdf_dpi: int,
) -> list[SourceItem]:
    if input_path.is_file():
        if input_path.suffix.lower() in PDF_EXTENSIONS:
            return sources_from_pdf(
                input_path,
                input_path.parent,
                max_text_chars,
                render_dir,
                max_pdf_pages,
                pdf_dpi,
                max_sources,
            )
        if input_path.suffix.lower() in IMAGE_EXTENSIONS:
            return [source_from_file(input_path, input_path.parent, max_text_chars)]
        return []
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if not input_path.is_dir():
        raise NotADirectoryError(input_path)

    walker = input_path.rglob("*") if recursive else input_path.iterdir()
    source_paths = [
        path
        for path in sorted(walker)
        if path.is_file()
        and path.suffix.lower() in (IMAGE_EXTENSIONS | PDF_EXTENSIONS)
        and path.name not in SKIP_FILENAMES
    ]
    if source_paths:
        log(f"Found {len(source_paths)} source file(s) under {input_path}.")
        sources: list[SourceItem] = []
        for path in source_paths:
            remaining = max_sources - len(sources) if max_sources > 0 else 0
            if max_sources > 0 and remaining <= 0:
                break
            if path.suffix.lower() in PDF_EXTENSIONS:
                sources.extend(
                    sources_from_pdf(
                        path,
                        input_path,
                        max_text_chars,
                        render_dir,
                        max_pdf_pages,
                        pdf_dpi,
                        remaining,
                    )
                )
            else:
                sources.append(source_from_file(path, input_path, max_text_chars))
        return sources[:max_sources] if max_sources > 0 else sources

    return []


def source_from_file(path: Path, root: Path, max_text_chars: int) -> SourceItem:
    image_path = path if path.suffix.lower() in IMAGE_EXTENSIONS else None
    text_context = read_sidecar_context(path, root, max_text_chars)
    return SourceItem(
        source_id=slugify(path.relative_to(root).with_suffix("").as_posix()),
        path=path,
        image_path=image_path,
        text_context=text_context,
        visual_metadata={
            "source_kind": "image",
            "image_count": 1 if image_path else 0,
            "drawing_count": 0,
            "table_count": 0,
            "visual_source": bool(image_path),
        },
    )


def sources_from_pdf(
    path: Path,
    root: Path,
    max_text_chars: int,
    render_dir: Path,
    max_pdf_pages: int,
    pdf_dpi: int,
    max_sources: int,
) -> list[SourceItem]:
    import fitz

    render_dir.mkdir(parents=True, exist_ok=True)
    page_sources: list[SourceItem] = []
    pdf_stem = slugify(path.relative_to(root).with_suffix("").as_posix())
    with fitz.open(str(path)) as pdf:
        page_limit = len(pdf)
        if max_pdf_pages > 0:
            page_limit = min(page_limit, max_pdf_pages)
        if max_sources > 0:
            page_limit = min(page_limit, max_sources)
        log(
            f"Rendering PDF: {safe_relative(path, root)} "
            f"pages={page_limit}/{len(pdf)} dpi={pdf_dpi}"
        )

        for page_index in range(page_limit):
            page_number = page_index + 1
            page = pdf.load_page(page_index)
            visual_metadata = page_visual_metadata(page)
            if not has_visual_artifact(visual_metadata):
                log(
                    f"Skipping text-only page: {safe_relative(path, root)} "
                    f"page={page_number}"
                )
                continue
            source_id = f"{pdf_stem}_page_{page_number:04d}"
            image_path = render_dir / f"{source_id}.png"
            scale = pdf_dpi / 72
            pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            pixmap.save(str(image_path))
            page_text = (page.get_text("text") or "").strip()
            if len(page_text) > max_text_chars:
                page_text = page_text[:max_text_chars] + "\n...[truncated]"
            text_context = (
                f"PDF: {safe_relative(path, root)}\n"
                f"Page: {page_number} of {len(pdf)}\n\n"
                f"Visual artifact metadata:\n"
                f"{json.dumps(visual_metadata, ensure_ascii=False)}\n\n"
                f"Extracted page text:\n{page_text or '[none]'}"
            )
            page_sources.append(
                SourceItem(
                    source_id=source_id,
                    path=path,
                    image_path=image_path,
                    text_context=text_context,
                    page_number=page_number,
                    visual_metadata=visual_metadata,
                )
            )
    return page_sources


def page_visual_metadata(page: Any) -> dict[str, Any]:
    image_count = safe_count(lambda: page.get_images(full=True))
    drawing_count = safe_count(page.get_drawings)
    table_count = 0
    if hasattr(page, "find_tables"):
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                table_finder = page.find_tables()
            table_count = len(getattr(table_finder, "tables", []) or [])
        except Exception:
            table_count = 0
    return {
        "source_kind": "pdf_page",
        "image_count": image_count,
        "drawing_count": drawing_count,
        "table_count": table_count,
        "visual_source": bool(image_count or drawing_count or table_count),
    }


def has_visual_artifact(metadata: Mapping[str, Any]) -> bool:
    return bool(
        int(metadata.get("image_count", 0) or 0)
        or int(metadata.get("drawing_count", 0) or 0)
        or int(metadata.get("table_count", 0) or 0)
    )


def safe_count(func: Any) -> int:
    try:
        return len(func() or [])
    except Exception:
        return 0


def read_sidecar_context(path: Path, root: Path, max_chars: int) -> str:
    if path.suffix.lower() in TEXT_EXTENSIONS:
        return read_text_file(path, max_chars)
    if path.suffix.lower() in PDF_EXTENSIONS:
        return (
            "PDF source file. Use visible page content if the model can inspect "
            "the attached source; otherwise use only available sidecar text."
        )

    candidates: list[Path] = []
    candidates.extend(text_files(path.parent))
    if path.parent.name == "crops":
        candidates.extend(text_files(path.parent.parent))
    unique = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate not in seen and candidate.name not in SKIP_FILENAMES:
            seen.add(candidate)
            unique.append(candidate)
    return read_files_with_headers(unique, root, max_chars)


def text_files(path: Path) -> list[Path]:
    if not path.exists() or not path.is_dir():
        return []
    return [
        item
        for item in sorted(path.iterdir())
        if item.is_file() and item.suffix.lower() in TEXT_EXTENSIONS
    ]


def read_files_with_headers(files: Sequence[Path], root: Path, max_chars: int) -> str:
    chunks: list[str] = []
    remaining = max_chars
    for path in files:
        if remaining <= 0:
            break
        content = read_text_file(path, remaining)
        if not content:
            continue
        rel = safe_relative(path, root)
        chunk = f"\n--- {rel} ---\n{content}"
        chunks.append(chunk)
        remaining -= len(chunk)
    return "\n".join(chunks).strip()


def read_text_file(path: Path, max_chars: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    text = text.strip()
    if len(text) > max_chars:
        return text[:max_chars] + "\n...[truncated]"
    return text


def generate_qa_pairs(
    *,
    source: SourceItem,
    model: str,
    max_questions: int,
) -> dict[str, Any]:
    user_text = (
        f"Source ID: {source.source_id}\n"
        f"Source path: {source.path}\n\n"
        f"Visual artifact metadata:\n"
        f"{json.dumps(dict(source.visual_metadata or {}), ensure_ascii=False)}\n\n"
        f"Generate up to {max_questions} high-quality QA pairs. "
        "Use fewer if the source cannot support that many distinct reasoning paths.\n\n"
        "Text-only baseline context follows. Reject any candidate that can be "
        "answered from this text alone without seeing the image.\n\n"
        f"Text-only baseline context:\n{source.text_context or '[none]'}"
    )
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "user", "content": source_content(source, user_text)},
        ],
        "response_format": qa_response_format(),
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0.2
    return call_llm_json(
        request,
        stage="rq1_qa_generation",
        context={"source_id": source.source_id},
    )


def filter_text_only_answerability(
    *,
    source: SourceItem,
    model: str,
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not items:
        return {"items": []}
    user_text = (
        f"Source ID: {source.source_id}\n"
        f"Source path: {source.path}\n\n"
        "Text-only baseline context:\n"
        f"{source.text_context or '[none]'}\n\n"
        "QA pairs to test:\n"
        f"{json.dumps(list(items), ensure_ascii=False, indent=2)}"
    )
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": TEXT_ONLY_FILTER_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "response_format": text_only_filter_response_format(),
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0
    return call_llm_json(
        request,
        stage="rq1_text_only_filter",
        context={"source_id": source.source_id},
    )


def grade_qa_pairs(
    *,
    source: SourceItem,
    model: str,
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not items:
        return {"items": []}
    user_text = (
        f"Source ID: {source.source_id}\n"
        f"Source path: {source.path}\n\n"
        f"Visual artifact metadata:\n"
        f"{json.dumps(dict(source.visual_metadata or {}), ensure_ascii=False)}\n\n"
        "Text-only baseline context follows. If this text alone is enough to "
        "answer a QA pair, that pair must be rejected.\n\n"
        f"Text-only baseline context:\n{source.text_context or '[none]'}\n\n"
        "Generated QA pairs:\n"
        f"{json.dumps(list(items), ensure_ascii=False, indent=2)}"
    )
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": QA_GRADER_PROMPT},
            {"role": "user", "content": source_content(source, user_text)},
        ],
        "response_format": grader_response_format(),
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0
    return call_llm_json(
        request,
        stage="rq1_qa_grading",
        context={"source_id": source.source_id},
    )


def source_content(source: SourceItem, text: str) -> str | list[dict[str, Any]]:
    if source.image_path is None:
        return text
    mime_type = mimetypes.guess_type(source.image_path.name)[0] or "image/png"
    encoded = base64.b64encode(source.image_path.read_bytes()).decode("ascii")
    return [
        {"type": "text", "text": text},
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
        },
    ]


def normalize_qa_items(raw_items: Any) -> list[dict[str, str]]:
    if not isinstance(raw_items, list):
        return []
    items: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            continue
        question = str(raw.get("question", "")).strip()
        answer = str(raw.get("answer", "")).strip()
        category = str(raw.get("category", "")).strip().upper()
        if not question or not answer or category not in CATEGORIES:
            continue
        key = (normalize_text(question), normalize_text(answer))
        if key in seen:
            continue
        seen.add(key)
        items.append(
            {
                "question": question,
                "answer": answer,
                "category": category,
            }
        )
    return items


def attach_text_only_filters(
    items: Sequence[Mapping[str, Any]],
    raw_filters: Any,
) -> list[dict[str, Any]]:
    filters = raw_filters if isinstance(raw_filters, list) else []
    output: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        raw_filter = (
            filters[index] if index < len(filters) and isinstance(filters[index], Mapping) else {}
        )
        output.append(
            {
                **dict(item),
                "text_only_filter": normalize_text_only_filter(raw_filter),
            }
        )
    return output


def normalize_text_only_filter(raw_filter: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "text_only_answerable": bool(raw_filter.get("text_only_answerable", True)),
        "answer_from_text": str(raw_filter.get("answer_from_text", "")).strip(),
        "reason": str(raw_filter.get("reason", "")).strip(),
    }


def merge_grades(
    items: Sequence[Mapping[str, Any]],
    raw_grades: Any,
) -> list[dict[str, Any]]:
    grades = raw_grades if isinstance(raw_grades, list) else []
    merged: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        raw_grade = (
            grades[index]
            if index < len(grades) and isinstance(grades[index], Mapping)
            else {}
        )
        score = coerce_int(raw_grade.get("score"), default=0)
        visual_dependency = normalize_visual_dependency(
            raw_grade.get("visual_dependency", "")
        )
        text_only_filter = normalize_text_only_filter(
            item.get("text_only_filter", {})
            if isinstance(item.get("text_only_filter", {}), Mapping)
            else {}
        )
        text_only_answerable = (
            bool(raw_grade.get("text_only_answerable", True))
            or bool(text_only_filter.get("text_only_answerable", True))
        )
        keep = (
            bool(raw_grade.get("keep", False))
            and not text_only_answerable
            and visual_dependency in {"high", "medium"}
        )
        grade_category = str(raw_grade.get("category", item["category"])).strip().upper()
        if grade_category not in CATEGORIES:
            grade_category = str(item["category"])
        merged.append(
            {
                **dict(item),
                "category": grade_category,
                "grade": {
                    "keep": keep,
                    "score": score,
                    "reason": str(raw_grade.get("reason", "")).strip(),
                    "category": grade_category,
                    "visual_dependency": visual_dependency,
                    "text_only_answerable": text_only_answerable,
                    "text_only_filter": text_only_filter,
                    "visual_artifact_type": str(
                        raw_grade.get("visual_artifact_type", "")
                    ).strip(),
                    "visual_reasoning_type": str(
                        raw_grade.get("visual_reasoning_type", "")
                    ).strip(),
                },
            }
        )
    return merged


def should_keep_item(item: Mapping[str, Any], *, min_score: int) -> bool:
    grade = item.get("grade", {})
    if not isinstance(grade, Mapping):
        return False
    if matches_text_only_question_pattern(item.get("question", "")):
        return False
    if word_count(item.get("answer", "")) > MAX_SHORT_ANSWER_WORDS:
        return False
    visual_artifact_type = str(grade.get("visual_artifact_type", "")).strip()
    if not visual_artifact_type or visual_artifact_type.lower() == "none":
        return False
    if matches_text_only_artifact_type(visual_artifact_type):
        return False
    visual_reasoning_type = str(grade.get("visual_reasoning_type", "")).strip()
    if visual_reasoning_type not in VISUAL_REASONING_TYPES:
        return False
    return (
        bool(grade.get("keep", False))
        and coerce_int(grade.get("score"), default=0) >= min_score
        and not bool(grade.get("text_only_answerable", True))
        and str(grade.get("visual_dependency", "")).strip().lower()
        in {"high", "medium"}
    )


def normalize_visual_dependency(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"high", "medium", "low"}:
        return normalized
    return "low"


def build_output_row(
    *,
    source: SourceItem,
    item: Mapping[str, Any],
    index: int,
    input_root: Path,
) -> dict[str, Any]:
    return {
        "id": f"rq1_{source.source_id}_{index:03d}",
        "rq1_policy_version": RQ1_QA_POLICY_VERSION,
        "source_id": source.source_id,
        "source_path": safe_relative(source.path, input_root),
        "source_page_number": source.page_number,
        "source_visual_metadata": dict(source.visual_metadata or {}),
        "source_visual_context": visual_context_provenance(source.image_path),
        "source_text_context": text_context_provenance(source.text_context),
        "rq1_quality_checks": {
            "question_text_only_pattern": matches_text_only_question_pattern(
                item["question"]
            ),
            "answer_verbatim_in_text_context": answer_verbatim_in_text_baseline(
                item["answer"],
                source.text_context,
            ),
            "answer_word_count": word_count(item["answer"]),
        },
        "question": item["question"],
        "answer": item["answer"],
        "category": item["category"],
        "grade": item["grade"],
    }


def select_diverse_output_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    seen_questions: set[str],
    category_counts: dict[str, int],
    reasoning_type_counts: dict[str, int],
    source_counts: dict[str, int] | None = None,
    limit: int,
) -> list[dict[str, Any]]:
    if source_counts is None:
        source_counts = {}
    candidates: list[dict[str, Any]] = []
    local_seen: set[str] = set()
    for index, row in enumerate(rows):
        question_key = normalize_policy_text(row.get("question", ""))
        if not question_key or question_key in seen_questions or question_key in local_seen:
            continue
        local_seen.add(question_key)
        candidates.append(
            {
                "row": dict(row),
                "question_key": question_key,
                "category": normalize_category(row.get("category", "")),
                "reasoning_type": row_visual_reasoning_type(row),
                "source_id": str(row.get("source_id", "") or "unknown"),
                "score": row_grade_score(row),
                "dependency_rank": visual_dependency_rank(row),
                "index": index,
            }
        )

    output: list[dict[str, Any]] = []
    while candidates and (limit <= 0 or len(output) < limit):
        candidates.sort(
            key=lambda candidate: (
                source_counts.get(str(candidate["source_id"]), 0),
                category_counts.get(str(candidate["category"]), 0),
                reasoning_type_counts.get(str(candidate["reasoning_type"]), 0),
                -int(candidate["score"]),
                int(candidate["dependency_rank"]),
                int(candidate["index"]),
            )
        )
        selected = candidates.pop(0)
        row = dict(selected["row"])
        question_key = str(selected["question_key"])
        category = str(selected["category"])
        reasoning_type = str(selected["reasoning_type"])
        source_id = str(selected["source_id"])
        seen_questions.add(question_key)
        category_counts[category] = category_counts.get(category, 0) + 1
        reasoning_type_counts[reasoning_type] = reasoning_type_counts.get(reasoning_type, 0) + 1
        source_counts[source_id] = source_counts.get(source_id, 0) + 1
        output.append(row)
    return output


def normalize_category(value: Any) -> str:
    category = str(value or "").strip().upper()
    return category if category in CATEGORIES else "UNKNOWN"


def row_grade_score(row: Mapping[str, Any]) -> int:
    grade = row.get("grade", {})
    if not isinstance(grade, Mapping):
        return 0
    return coerce_int(grade.get("score"), default=0)


def row_visual_reasoning_type(row: Mapping[str, Any]) -> str:
    grade = row.get("grade", {})
    if not isinstance(grade, Mapping):
        return "unknown"
    reasoning_type = str(grade.get("visual_reasoning_type", "")).strip()
    return reasoning_type or "unknown"


def visual_dependency_rank(row: Mapping[str, Any]) -> int:
    grade = row.get("grade", {})
    dependency = (
        str(grade.get("visual_dependency", "") if isinstance(grade, Mapping) else "")
        .strip()
        .lower()
    )
    if dependency == "high":
        return 0
    if dependency == "medium":
        return 1
    return 2


def text_context_provenance(text: str) -> dict[str, Any]:
    raw = text or ""
    return {
        "char_count": len(raw),
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    }


def visual_context_provenance(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {
            "byte_count": 0,
            "sha256": "",
            "mime_type": "",
        }
    try:
        data = path.read_bytes()
    except OSError:
        data = b""
    return {
        "byte_count": len(data),
        "sha256": hashlib.sha256(data).hexdigest() if data else "",
        "mime_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
    }


def qa_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "rq1_qa_generation",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["items"],
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["question", "answer", "category"],
                            "properties": {
                                "question": {"type": "string"},
                                "answer": {"type": "string"},
                                "category": {
                                    "type": "string",
                                    "enum": list(CATEGORIES),
                                },
                            },
                        },
                    }
                },
            },
        },
    }


def text_only_filter_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "rq1_text_only_filter",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["items"],
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "text_only_answerable",
                                "answer_from_text",
                                "reason",
                            ],
                            "properties": {
                                "text_only_answerable": {"type": "boolean"},
                                "answer_from_text": {
                                    "type": "string",
                                    "description": (
                                        "Answer obtainable from text alone, "
                                        "or empty if not answerable."
                                    ),
                                },
                                "reason": {"type": "string"},
                            },
                        },
                    }
                },
            },
        },
    }


def grader_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "rq1_qa_grading",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["items"],
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "keep",
                                "score",
                                "category",
                                "reason",
                                "visual_dependency",
                                "text_only_answerable",
                                "visual_artifact_type",
                                "visual_reasoning_type",
                            ],
                            "properties": {
                                "keep": {"type": "boolean"},
                                "score": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 5,
                                },
                                "category": {
                                    "type": "string",
                                    "enum": list(CATEGORIES),
                                },
                                "reason": {"type": "string"},
                                "visual_dependency": {
                                    "type": "string",
                                    "enum": ["high", "medium", "low"],
                                },
                                "text_only_answerable": {"type": "boolean"},
                                "visual_artifact_type": {
                                    "type": "string",
                                    "description": (
                                        "chart, table, diagram, layout, "
                                        "workflow, schematic, plot, graph, "
                                        "or none"
                                    ),
                                },
                                "visual_reasoning_type": {
                                    "type": "string",
                                    "enum": [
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
                                    ],
                                },
                            },
                        },
                    }
                },
            },
        },
    }


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def safe_relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()
    return slug or "source"


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def coerce_int(value: Any, *, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def log(message: str) -> None:
    print(f"[rq1-qa] {message}", flush=True)


if __name__ == "__main__":
    main()
