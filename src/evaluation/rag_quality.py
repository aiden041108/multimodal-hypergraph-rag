"""Paper-style RAG answer-quality metrics: F1, R-S, and G-E."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import numpy as np

from src.construction._dotenv import load_dotenv
from src.construction.hypergraph.source import load_page_texts
from src.evaluation.paths import resolve_dataset_paths
from src.tools.config import evaluation_judge_model
from src.tools.embedding import EMBEDDING_MODEL
from src.tools.llm import LLMCallError, call_llm_json, supports_temperature_zero

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)

GE_DIMENSIONS: dict[str, tuple[str, str]] = {
    "comprehensiveness": (
        "whether the answer covers all important aspects and is thorough",
        "10: extremely thorough; 8-9: covers most key aspects; 6-7: partial but "
        "useful; 4-5: limited; 1-3: shallow; 0: no useful coverage.",
    ),
    "knowledgeability": (
        "whether the answer shows domain-relevant knowledge",
        "10: exceptional domain knowledge; 8-9: strong; 6-7: some gaps; "
        "4-5: basic or flawed; 1-3: poor; 0: no meaningful knowledge.",
    ),
    "correctness": (
        "whether the answer is logically and factually correct",
        "10: fully accurate; 8-9: minor issues; 6-7: partially correct; "
        "4-5: noticeable errors; 1-3: largely incorrect; 0: entirely wrong.",
    ),
    "relevance": (
        "whether the answer directly addresses the question",
        "10: fully focused and helpful; 8-9: mostly on point; 6-7: generally "
        "relevant; 4-5: limited relevance; 1-3: barely related; 0: irrelevant.",
    ),
    "diversity": (
        "whether the answer offers useful varied perspectives when appropriate",
        "10: rich and original; 8-9: some useful angles; 6-7: conventional but "
        "adequate; 4-5: narrow; 1-3: monotonous; 0: no useful perspective.",
    ),
    "logical_coherence": (
        "whether the answer is internally consistent, clear, and well structured",
        "10: highly coherent; 8-9: well structured; 6-7: some weak links; "
        "4-5: often unclear; 1-3: incoherent; 0: unreadable or illogical.",
    ),
    "factuality": (
        "whether the answer is based on accurate and verifiable facts",
        "10: all facts accurate; 8-9: minor factual issues; 6-7: some "
        "unverified/inaccurate claims; 4-5: significant errors; 1-3: mostly "
        "false; 0: fabricated or wrong.",
    ),
}


@dataclass(frozen=True)
class KnowledgeIndex:
    hyperedges: Mapping[str, Mapping[str, Any]]
    nodes: Mapping[str, Mapping[str, Any]]
    evidence_blocks: Mapping[str, Mapping[str, Any]]
    pages: Mapping[int, str]


def evaluate_quality_report(
    *,
    input_path: str | Path,
    output_path: str | Path,
    graph_path: str | Path,
    evidence_blocks_path: str | Path,
    parsed_dir: str | Path | None,
    baseline: str,
    embedding_model: str = EMBEDDING_MODEL,
    run_ge: bool = False,
    judge_model: str | None = None,
) -> Path:
    """Compute F1, retrieval similarity, and optional G-E for a report."""
    load_dotenv(PROJECT_ROOT / ".env")
    LOGGER.info("Loading generation report: %s", input_path)
    payload = _read_json(input_path)
    LOGGER.info("Loading graph/evidence knowledge index")
    index = _knowledge_index(
        graph_path=graph_path,
        evidence_blocks_path=evidence_blocks_path,
        parsed_dir=parsed_dir,
    )
    generation_rows = list(payload.get("generation", []) or [])
    item_by_id = _item_by_id(payload, baseline=baseline)
    LOGGER.info(
        "Preparing quality metrics for %d generated answers (baseline=%s)",
        len(generation_rows),
        baseline,
    )

    rows: list[dict[str, Any]] = []
    embedding_pairs: list[tuple[str, str]] = []
    for index_number, generated in enumerate(generation_rows, start=1):
        qa_id = str(generated.get("qa_id", "")).strip()
        item_row = item_by_id.get(qa_id, {})
        retrieved_knowledge = _retrieved_knowledge(item_row, index)
        gold_knowledge = _gold_knowledge(item_row, index)
        raw_answer = str(generated.get("answer", ""))
        answer_for_scoring = clean_answer_for_scoring(raw_answer)
        reference_answer = str(generated.get("reference_answer", ""))
        f1_0_1 = word_f1(answer_for_scoring, reference_answer)
        embedding_pairs.append((retrieved_knowledge, gold_knowledge))
        LOGGER.info(
            "[%d/%d] Prepared F1/R-S inputs qa_id=%s route=%s answer_tokens=%d reference_tokens=%d retrieved_chars=%d gold_chars=%d",
            index_number,
            len(generation_rows),
            qa_id,
            generated.get("generation_route", ""),
            len(_answer_tokens(answer_for_scoring)),
            len(_answer_tokens(reference_answer)),
            len(retrieved_knowledge),
            len(gold_knowledge),
        )
        rows.append(
            {
                "qa_id": qa_id,
                "question": generated.get("question", ""),
                "reference_answer": reference_answer,
                "answer": raw_answer,
                "answer_for_scoring": answer_for_scoring,
                "generation_route": generated.get("generation_route", ""),
                "used_multimodal": bool(generated.get("used_multimodal", False)),
                "f1": f1_0_1,
                "f1_0_1": f1_0_1,
                "f1_percent": f1_0_1 * 100.0,
                "f1_0_10": f1_0_1 * 10.0,
                "retrieved_knowledge_chars": len(retrieved_knowledge),
                "gold_knowledge_chars": len(gold_knowledge),
            }
        )

    LOGGER.info("Embedding %d retrieved/gold knowledge pairs for R-S", len(embedding_pairs))
    similarities = retrieval_similarities(
        embedding_pairs,
        embedding_model=embedding_model,
    )
    for row, similarity in zip(rows, similarities):
        row["retrieval_similarity"] = similarity
    LOGGER.info(
        "Finished R-S: mean=%.4f",
        mean(similarities) if similarities else 0.0,
    )

    active_judge_model = (judge_model or evaluation_judge_model()) if run_ge else None
    if run_ge:
        LOGGER.info("Running G-E judge for %d items with model=%s", len(rows), active_judge_model)
        for index_number, row in enumerate(rows, start=1):
            qa_id = str(row.get("qa_id", ""))
            LOGGER.info(
                "[%d/%d] G-E judging qa_id=%s route=%s f1=%.4f r_s=%.4f",
                index_number,
                len(rows),
                qa_id,
                row.get("generation_route", ""),
                float(row.get("f1", 0.0)),
                float(row.get("retrieval_similarity", 0.0)),
            )
            try:
                judge = judge_generation_quality(
                    question=str(row.get("question", "")),
                    reference_answer=str(row.get("reference_answer", "")),
                    generation=str(row.get("answer_for_scoring", row.get("answer", ""))),
                    model=active_judge_model,
                    item_id=qa_id,
                )
            except LLMCallError as error:
                LOGGER.error(
                    "G-E judge failed qa_id=%s model=%s. Last attempt: %s",
                    qa_id,
                    active_judge_model,
                    _last_attempt_message(error),
                )
                LOGGER.error(
                    "If this is an invalid model error, rerun with --judge-model set "
                    "or EVALUATION_JUDGE_MODEL set to an available OpenAI model."
                )
                raise
            row["ge_scores"] = judge["scores"]
            row["ge_dimension_average_0_10"] = judge["dimension_average_0_10"]
            row["ge_score_0_10"] = (
                judge["dimension_average_0_10"] + row["f1_0_10"]
            ) / 2.0
            row["ge_score_0_1"] = row["ge_score_0_10"] / 10.0
            row["ge_explanation"] = judge["explanation"]
            LOGGER.info(
                "[%d/%d] G-E done qa_id=%s dim_avg=%.2f ge=%.2f",
                index_number,
                len(rows),
                qa_id,
                row["ge_dimension_average_0_10"],
                row["ge_score_0_10"],
            )

    output = {
        "input_path": str(input_path),
        "graph_path": str(graph_path),
        "evidence_blocks_path": str(evidence_blocks_path),
        "parsed_dir": str(parsed_dir) if parsed_dir else "",
        "baseline": baseline,
        "embedding_model": embedding_model,
        "judge_model": active_judge_model if run_ge else "",
        "item_count": len(rows),
        "metrics": {
            "f1": (
                "word-level token F1 between scored answer and reference answer; "
                "0-1 scale, kept as an alias of f1_0_1"
            ),
            "f1_percent": "word-level token F1 on a 0-100 scale",
            "f1_0_10": "word-level token F1 rescaled to 0-10 for G-E combination",
            "answer_for_scoring": (
                "generated answer after removing citations, source IDs, crop IDs, "
                "SHOW_CROP markers, and simple markdown wrappers"
            ),
            "retrieval_similarity": (
                "cosine similarity between embeddings of retrieved knowledge and "
                "gold knowledge"
            ),
            "ge_score_0_10": (
                "mean of seven-dimension judge average and F1 scaled to 0-10"
            ),
        },
        "aggregate": _aggregate(rows),
        "items": rows,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote quality evaluation: %s", path)
    LOGGER.info("Aggregate metrics: %s", output["aggregate"])
    return path


def word_f1(prediction: str, ground_truth: str) -> float:
    """FlashRAG/SQuAD-style word-level F1 over normalized tokens."""
    pred_tokens = _answer_tokens(prediction)
    gold_tokens = _answer_tokens(ground_truth)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap <= 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def clean_answer_for_scoring(answer: str) -> str:
    """Remove evaluation/display markup before answer-level scoring.

    This does not summarize or rewrite the answer. It only removes source/crop
    markers that are artifacts of this system rather than answer content.
    """
    text = str(answer or "").strip()
    if not text:
        return ""

    answer_match = re.search(
        r"<answer>\s*(.*?)\s*</answer>",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if answer_match:
        text = answer_match.group(1).strip()

    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.fullmatch(r"\[SHOW_CROP:eb_\d+\]", line):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line).strip()
        if line.casefold() in {"answer", "final answer"}:
            continue
        lines.append(line)
    text = " ".join(lines)

    text = re.sub(r"\[SHOW_CROP:eb_\d+\]", "", text)
    text = re.sub(r"\[H:h_\d+\]", "", text)
    text = re.sub(r"\[EB:eb_\d+(?:[^\]]*)?\]", "", text)
    text = re.sub(r"\[S\d+\]", "", text)
    text = re.sub(r"^\s*(?:answer|final answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def retrieval_similarities(
    pairs: Sequence[tuple[str, str]],
    *,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[float]:
    """Embed retrieved/gold knowledge pairs and compute cosine similarities."""
    texts: list[str] = []
    positions: list[tuple[int, int]] = []
    for retrieved, gold in pairs:
        if not retrieved.strip() or not gold.strip():
            positions.append((-1, -1))
            continue
        left = len(texts)
        texts.append(retrieved)
        right = len(texts)
        texts.append(gold)
        positions.append((left, right))

    embeddings = _embed_texts(texts, model=embedding_model) if texts else []
    similarities: list[float] = []
    for left, right in positions:
        if left < 0 or right < 0:
            similarities.append(0.0)
            continue
        similarities.append(_cosine(embeddings[left], embeddings[right]))
    return similarities


def judge_generation_quality(
    *,
    question: str,
    reference_answer: str,
    generation: str,
    model: str,
    item_id: str,
) -> dict[str, Any]:
    """Run one seven-dimension G-E judge call and normalize the result."""
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict evaluator for retrieval-augmented QA. "
                    "Score only the generated answer against the question and "
                    "golden answer. Return strict JSON."
                ),
            },
            {"role": "user", "content": _ge_prompt(question, reference_answer, generation)},
        ],
        "response_format": _ge_response_format(),
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0
    raw = call_llm_json(
        request,
        stage="generation_evaluation_ge",
        context={"item_id": item_id, "model": model},
    )
    scores_raw = raw.get("scores", {})
    if not isinstance(scores_raw, Mapping):
        scores_raw = {}
    scores = {
        key: _score_0_10(scores_raw.get(key))
        for key in GE_DIMENSIONS
    }
    return {
        "scores": scores,
        "dimension_average_0_10": mean(scores.values()) if scores else 0.0,
        "explanation": str(raw.get("explanation", "")).strip(),
    }


def _ge_prompt(question: str, reference_answer: str, generation: str) -> str:
    dimension_lines = "\n".join(
        f"- {name}: {goal}. Rubric: {rubric}"
        for name, (goal, rubric) in GE_DIMENSIONS.items()
    )
    return f"""\
Evaluate the generated answer on seven dimensions using integer scores from 0 to 10.

Question:
{_compact(question, 1200)}

Golden answer:
{_compact(reference_answer, 1200)}

Dimensions:
{dimension_lines}

Return JSON with exactly:
- scores: object with one integer 0-10 for each dimension key
- explanation: brief rationale

Generated answer:
{_compact(generation, 5000)}
"""


def _ge_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "rag_generation_evaluation",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "scores": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            key: {"type": "integer", "minimum": 0, "maximum": 10}
                            for key in GE_DIMENSIONS
                        },
                        "required": list(GE_DIMENSIONS),
                    },
                    "explanation": {"type": "string"},
                },
                "required": ["scores", "explanation"],
            },
        },
    }


def _knowledge_index(
    *,
    graph_path: str | Path,
    evidence_blocks_path: str | Path,
    parsed_dir: str | Path | None,
) -> KnowledgeIndex:
    graph = _read_json(graph_path)
    evidence_payload = _read_json(evidence_blocks_path)
    blocks = evidence_payload.get("blocks", []) if isinstance(evidence_payload, Mapping) else []
    pages: dict[int, str] = {}
    if parsed_dir:
        try:
            pages = {
                page.page_number: page.text
                for page in load_page_texts(parsed_dir)
            }
        except Exception:
            pages = {}
    return KnowledgeIndex(
        hyperedges={
            str(edge.get("id", "")).strip(): edge
            for edge in graph.get("hyperedges", []) or []
            if str(edge.get("id", "")).strip()
        },
        nodes={
            str(node.get("id", "")).strip(): node
            for node in graph.get("nodes", []) or []
            if str(node.get("id", "")).strip()
        },
        evidence_blocks={
            str(block.get("id", "")).strip(): block
            for block in blocks
            if isinstance(block, Mapping) and str(block.get("id", "")).strip()
        },
        pages=pages,
    )


def _item_by_id(payload: Mapping[str, Any], *, baseline: str) -> dict[str, Mapping[str, Any]]:
    rows = {}
    for item in payload.get("items", []) or []:
        if str(item.get("baseline", "")) != baseline:
            continue
        qa_id = str(item.get("qa_id", "")).strip()
        if qa_id:
            rows[qa_id] = item
    return rows


def _retrieved_knowledge(item_row: Mapping[str, Any], index: KnowledgeIndex) -> str:
    retrieved = item_row.get("retrieved", {})
    if not isinstance(retrieved, Mapping):
        retrieved = {}
    parts = _knowledge_from_ids(
        hyperedge_ids=_strings(retrieved.get("hyperedge_ids", [])),
        evidence_block_ids=_strings(retrieved.get("evidence_block_ids", [])),
        node_ids=_strings(retrieved.get("node_ids", [])),
        page_numbers=[],
        index=index,
    )
    if parts:
        return "\n".join(parts)
    return "\n".join(_page_texts(retrieved.get("pages", []), index))


def _gold_knowledge(item_row: Mapping[str, Any], index: KnowledgeIndex) -> str:
    gold = item_row.get("gold", {})
    if not isinstance(gold, Mapping):
        gold = {}
    parts = _knowledge_from_ids(
        hyperedge_ids=_strings(gold.get("hyperedge_ids", [])),
        evidence_block_ids=_strings(gold.get("evidence_block_ids", [])),
        node_ids=_strings(gold.get("node_ids", [])),
        page_numbers=[],
        index=index,
    )
    if parts:
        return "\n".join(parts)
    return "\n".join(_page_texts(gold.get("pages", []), index))


def _knowledge_from_ids(
    *,
    hyperedge_ids: Sequence[str],
    evidence_block_ids: Sequence[str],
    node_ids: Sequence[str],
    page_numbers: Sequence[int],
    index: KnowledgeIndex,
) -> list[str]:
    parts: list[str] = []
    for edge_id in hyperedge_ids:
        edge = index.hyperedges.get(edge_id)
        if edge:
            parts.append(_hyperedge_text(edge, index))
    for block_id in evidence_block_ids:
        block = index.evidence_blocks.get(block_id)
        if block:
            parts.append(_evidence_block_text(block))
    for node_id in node_ids:
        node = index.nodes.get(node_id)
        if node:
            parts.append(_node_text(node))
    parts.extend(_page_texts(page_numbers, index))
    return [part for part in parts if part.strip()]


def _hyperedge_text(edge: Mapping[str, Any], index: KnowledgeIndex) -> str:
    node_names = []
    for node_id in edge.get("nodes", []) or []:
        node = index.nodes.get(str(node_id))
        if node:
            node_names.append(str(node.get("name", "")).strip())
    return _compact(
        " ".join(
            item
            for item in [
                f"[H:{edge.get('id', '')}]",
                str(edge.get("type", "")),
                str(edge.get("description", "")),
                "nodes=" + ", ".join(name for name in node_names if name),
                "pages=" + ",".join(str(page) for page in edge.get("pages", []) or []),
            ]
            if item
        ),
        1800,
    )


def _evidence_block_text(block: Mapping[str, Any]) -> str:
    return _compact(
        " ".join(
            item
            for item in [
                f"[EB:{block.get('id', '')}]",
                str(block.get("type", "")),
                str(block.get("text", "")),
                "linked_hyperedges="
                + ",".join(str(item) for item in block.get("linked_hyperedge_ids", []) or []),
                f"page={block.get('page', '')}",
            ]
            if item
        ),
        1800,
    )


def _node_text(node: Mapping[str, Any]) -> str:
    return _compact(
        " ".join(
            item
            for item in [
                f"[N:{node.get('id', '')}]",
                str(node.get("name", "")),
                str(node.get("entity_type", "")),
                str(node.get("description", "")),
            ]
            if item
        ),
        1200,
    )


def _page_texts(values: Any, index: KnowledgeIndex) -> list[str]:
    texts = []
    for page in _positive_ints(values):
        text = index.pages.get(page, "")
        if text:
            texts.append(_compact(f"[PAGE:{page}] {text}", 2500))
    return texts


def _embed_texts(texts: Sequence[str], *, model: str) -> list[np.ndarray]:
    from openai import OpenAI

    if not texts:
        return []
    kwargs: dict[str, Any] = {"api_key": os.environ.get("OPENAI_API_KEY")}
    base_url = os.environ.get("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)
    embeddings: list[np.ndarray] = []
    batch_size = 64
    for start in range(0, len(texts), batch_size):
        batch = [text or " " for text in texts[start : start + batch_size]]
        response = client.embeddings.create(model=model, input=batch)
        embeddings.extend(np.asarray(item.embedding, dtype=np.float32) for item in response.data)
    return embeddings


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 0:
        return 0.0
    return float(np.dot(left, right) / denom)


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = [
        "f1",
        "f1_0_1",
        "f1_percent",
        "f1_0_10",
        "retrieval_similarity",
        "ge_dimension_average_0_10",
        "ge_score_0_10",
        "ge_score_0_1",
    ]
    output: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
        if values:
            output[key] = round(mean(values), 6)
    return output


def _last_attempt_message(error: LLMCallError) -> str:
    attempts = error.to_dict().get("attempts", [])
    if not attempts:
        return str(error)
    last = attempts[-1]
    if not isinstance(last, Mapping):
        return str(error)
    return str(last.get("error", "") or last.get("content_preview", "") or error)


def _answer_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _score_0_10(value: Any) -> int:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    return max(0, min(score, 10))


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    output: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        if text and text not in seen:
            output.append(text)
            seen.add(text)
    return output


def _positive_ints(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    output: list[int] = []
    seen: set[int] = set()
    for item in value:
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in seen:
            output.append(number)
            seen.add(number)
    return output


def _compact(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate generated answers with F1, retrieval similarity, and G-E."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        help="Dataset id under data/, e.g. prestolabs. Alias supported: presolabs.",
    )
    parser.add_argument("--input", default=None, help="Generation evaluation JSON report.")
    parser.add_argument("--output", default=None, help="Output quality JSON path.")
    parser.add_argument("--graph-path", default=None)
    parser.add_argument("--evidence-blocks-path", default=None)
    parser.add_argument("--parsed-dir", default=None)
    parser.add_argument("--baseline", default="regex")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument(
        "--run-ge",
        action="store_true",
        help="Run seven-dimension LLM-as-judge G-E. Enabled by default when dataset is provided.",
    )
    parser.add_argument(
        "--skip-ge",
        action="store_true",
        help="With a dataset argument, compute only F1 and R-S.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge model. If omitted when G-E runs, requires EVALUATION_JUDGE_MODEL.",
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
    if args.run_ge and args.skip_ge:
        parser.error("--run-ge and --skip-ge cannot be used together.")
    dataset_paths = (
        resolve_dataset_paths(args.dataset, project_root=PROJECT_ROOT)
        if args.dataset
        else None
    )
    input_path = args.input or (
        str(dataset_paths.generation_report_path) if dataset_paths else None
    )
    output_path = args.output or (
        str(dataset_paths.quality_report_path) if dataset_paths else None
    )
    graph_path = args.graph_path or (
        str(dataset_paths.graph_path) if dataset_paths else None
    )
    evidence_blocks_path = args.evidence_blocks_path or (
        str(dataset_paths.evidence_blocks_path) if dataset_paths else None
    )
    parsed_dir = args.parsed_dir or (
        str(dataset_paths.parsed_dir) if dataset_paths else None
    )
    run_ge = args.run_ge or (dataset_paths is not None and not args.skip_ge)
    judge_model = args.judge_model or (evaluation_judge_model() if run_ge else None)
    if not input_path:
        parser.error("Provide a dataset argument or --input.")
    if not output_path:
        parser.error("Provide a dataset argument or --output.")
    if not graph_path:
        parser.error("Provide a dataset argument or --graph-path.")
    if not evidence_blocks_path:
        parser.error("Provide a dataset argument or --evidence-blocks-path.")
    if dataset_paths is not None:
        logging.info("Resolved dataset=%s", dataset_paths.dataset_id)
        logging.info("Input generation report: %s", input_path)
        logging.info("Output quality report: %s", output_path)
        logging.info("Graph path: %s", graph_path)
        logging.info("Evidence blocks path: %s", evidence_blocks_path)
        logging.info("Parsed dir: %s", parsed_dir)
        logging.info("Run G-E: %s judge_model=%s", run_ge, judge_model if run_ge else "")
    path = evaluate_quality_report(
        input_path=input_path,
        output_path=output_path,
        graph_path=graph_path,
        evidence_blocks_path=evidence_blocks_path,
        parsed_dir=parsed_dir,
        baseline=args.baseline,
        embedding_model=args.embedding_model,
        run_ge=run_ge,
        judge_model=judge_model,
    )
    print(f"Wrote quality evaluation: {path}")


if __name__ == "__main__":
    main()
