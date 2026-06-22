"""Retrieval baselines used by the evaluation CLI."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.construction.evidence.models import EvidenceBlockCollection
from src.construction.hypergraph.source import load_page_texts
from src.tools.embedding import MANIFEST_NAME, NanoVectorStore
from src.tools.retrieval import retrieve


DENSE_BASELINES = {
    "ours",
    "regex",
    "node_only",
    "hyperedge_only",
    "chunk_dense",
    "evidence_dense",
}
LEXICAL_BASELINES = {"chunk_lexical", "evidence_lexical"}
SUPPORTED_BASELINES = tuple(sorted(DENSE_BASELINES | LEXICAL_BASELINES))
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def run_baseline(
    *,
    name: str,
    question: str,
    graph_path: str | Path,
    evidence_blocks_path: str | Path | None = None,
    parsed_dir: str | Path | None = None,
    vdb_manifest_path: str | Path | None = None,
    model: str | None = None,
    top_k: int = 20,
    node_score_threshold: float | None = None,
) -> dict[str, Any]:
    """Run one named retrieval baseline and return ranked IDs."""
    if name == "ours":
        _require_model(name, model)
        return _dense_result(
            name=name,
            payload=retrieve(
                query=question,
                graph_path=graph_path,
                vdb_manifest_path=vdb_manifest_path,
                query_extraction_model=model,
                node_score_threshold=_node_score_threshold(node_score_threshold),
                top_hyperedges=top_k,
                max_expanded_hyperedges=top_k,
                max_expanded_nodes=top_k,
            ),
        )
    if name == "regex":
        return _dense_result(
            name=name,
            payload=retrieve(
                query=question,
                graph_path=graph_path,
                vdb_manifest_path=vdb_manifest_path,
                query_extraction_model=None,
                node_score_threshold=_node_score_threshold(node_score_threshold),
                top_hyperedges=top_k,
                max_expanded_hyperedges=top_k,
                max_expanded_nodes=top_k,
            ),
        )
    if name == "node_only":
        _require_model(name, model)
        return _dense_result(
            name=name,
            payload=retrieve(
                query=question,
                graph_path=graph_path,
                vdb_manifest_path=vdb_manifest_path,
                query_extraction_model=model,
                node_score_threshold=_node_score_threshold(node_score_threshold),
                top_hyperedges=0,
                max_expanded_hyperedges=top_k,
                max_expanded_nodes=top_k,
            ),
        )
    if name == "hyperedge_only":
        _require_model(name, model)
        return _dense_result(
            name=name,
            payload=retrieve(
                query=question,
                graph_path=graph_path,
                vdb_manifest_path=vdb_manifest_path,
                query_extraction_model=model,
                node_score_threshold=_node_score_threshold(node_score_threshold),
                top_nodes_per_entity=0,
                top_hyperedges=top_k,
                max_expanded_hyperedges=0,
                max_expanded_nodes=top_k,
            ),
        )
    if name == "chunk_lexical":
        if parsed_dir is None:
            raise ValueError("chunk_lexical baseline requires parsed_dir.")
        return _chunk_lexical_result(question=question, parsed_dir=parsed_dir, top_k=top_k)
    if name == "chunk_dense":
        if parsed_dir is None:
            raise ValueError("chunk_dense baseline requires parsed_dir.")
        return _chunk_dense_result(
            question=question,
            graph_path=graph_path,
            parsed_dir=parsed_dir,
            top_k=top_k,
        )
    if name == "evidence_lexical":
        if evidence_blocks_path is None:
            raise ValueError("evidence_lexical baseline requires evidence_blocks_path.")
        return _evidence_lexical_result(
            question=question,
            evidence_blocks_path=evidence_blocks_path,
            top_k=top_k,
        )
    if name == "evidence_dense":
        if evidence_blocks_path is None:
            raise ValueError("evidence_dense baseline requires evidence_blocks_path.")
        return _evidence_dense_result(
            question=question,
            graph_path=graph_path,
            evidence_blocks_path=evidence_blocks_path,
            top_k=top_k,
        )
    raise ValueError(f"Unsupported baseline '{name}'. Choose one of: {SUPPORTED_BASELINES}")


def _require_model(baseline: str, model: str | None) -> None:
    if model is None or not str(model).strip():
        raise ValueError(
            f"Baseline '{baseline}' requires an explicit LLM model. "
            "Pass --model; this path does not fall back to LLM_MODEL or a default model."
        )


def _dense_result(*, name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    hyperedges = list(payload.get("hyperedges", []) or [])
    nodes = list(payload.get("nodes", []) or [])
    return {
        "baseline": name,
        "retrieval_policy": payload.get("retrieval_policy", ""),
        "query_extraction": payload.get("query_extraction", {}),
        "hyperedge_ids": _unique(
            str(edge.get("hyperedge_id", "")).strip()
            for edge in hyperedges
        ),
        "evidence_block_ids": _unique(
            evidence_id
            for edge in hyperedges
            for evidence_id in edge.get("linked_evidence_block_ids", []) or []
        ),
        "node_ids": _unique(str(node.get("node_id", "")).strip() for node in nodes),
        "pages": _unique_ints(
            page
            for edge in hyperedges
            for page in edge.get("pages", []) or []
        ),
        "hyperedges": hyperedges,
        "nodes": nodes,
    }


def _node_score_threshold(value: float | None) -> float:
    return 0.0 if value is None else float(value)


def _chunk_lexical_result(
    *,
    question: str,
    parsed_dir: str | Path,
    top_k: int,
) -> dict[str, Any]:
    query_terms = _terms(question)
    rows = []
    for page in load_page_texts(parsed_dir):
        score = _bm25ish_score(query_terms, _terms(page.text))
        rows.append(
            {
                "page": page.page_number,
                "source": page.source_key,
                "score": score,
                "text": _compact(page.text, 500),
            }
        )
    rows = _rank_rows(rows, key="score")[:top_k]
    return {
        "baseline": "chunk_lexical",
        "retrieval_policy": "lexical_page_text_overlap",
        "hyperedge_ids": [],
        "evidence_block_ids": [],
        "node_ids": [],
        "pages": [row["page"] for row in rows],
        "chunks": rows,
    }


def _chunk_dense_result(
    *,
    question: str,
    graph_path: str | Path,
    parsed_dir: str | Path,
    top_k: int,
) -> dict[str, Any]:
    chunks = _chunk_rows(parsed_dir)
    store = _baseline_store(
        graph_path=graph_path,
        baseline_name="chunk_dense",
        records=[
            {
                "id": row["chunk_id"],
                "name": row["text"],
                "description": f"page={row['page']} source={row['source']}",
            }
            for row in chunks
        ],
    )
    hits_by_query, diag = store.search_nodes([question], limit=top_k)
    row_by_id = {row["chunk_id"]: row for row in chunks}
    rows = []
    for rank, hit in enumerate(hits_by_query.get(question, []), start=1):
        row = dict(row_by_id.get(str(hit.get("record_id")), {}))
        if not row:
            continue
        row["rank"] = rank
        row["score"] = float(hit.get("score", 0.0))
        rows.append(row)
    return {
        "baseline": "chunk_dense",
        "retrieval_policy": "dense_flat_chunk_vector_search",
        "embedding": diag,
        "hyperedge_ids": [],
        "evidence_block_ids": [],
        "node_ids": [],
        "pages": _unique_ints(row.get("page") for row in rows),
        "chunks": rows,
    }


def _evidence_lexical_result(
    *,
    question: str,
    evidence_blocks_path: str | Path,
    top_k: int,
) -> dict[str, Any]:
    query_terms = _terms(question)
    collection = EvidenceBlockCollection.load(evidence_blocks_path)
    rows = []
    for block in collection.blocks:
        text = " ".join(
            item
            for item in [
                block.id,
                block.type,
                block.text,
                " ".join(block.linked_node_ids),
                " ".join(block.linked_hyperedge_ids),
            ]
            if item
        )
        score = _bm25ish_score(query_terms, _terms(text))
        rows.append(
            {
                "evidence_block_id": block.id,
                "type": block.type,
                "page": block.page,
                "score": score,
                "linked_hyperedge_ids": block.linked_hyperedge_ids,
                "linked_node_ids": block.linked_node_ids,
                "text": _compact(block.text, 500),
            }
        )
    rows = _rank_rows(rows, key="score")[:top_k]
    return {
        "baseline": "evidence_lexical",
        "retrieval_policy": "lexical_evidence_projection_overlap",
        "hyperedge_ids": _unique(
            edge_id
            for row in rows
            for edge_id in row.get("linked_hyperedge_ids", []) or []
        ),
        "evidence_block_ids": [row["evidence_block_id"] for row in rows],
        "node_ids": _unique(
            node_id
            for row in rows
            for node_id in row.get("linked_node_ids", []) or []
        ),
        "pages": _unique_ints(row["page"] for row in rows),
        "evidence_blocks": rows,
    }


def _evidence_dense_result(
    *,
    question: str,
    graph_path: str | Path,
    evidence_blocks_path: str | Path,
    top_k: int,
) -> dict[str, Any]:
    collection = EvidenceBlockCollection.load(evidence_blocks_path)
    rows = [_evidence_row(block) for block in collection.blocks]
    store = _baseline_store(
        graph_path=graph_path,
        baseline_name="evidence_dense",
        records=[
            {
                "id": row["evidence_block_id"],
                "name": row["text"],
                "description": f"type={row['type']} page={row['page']}",
            }
            for row in rows
        ],
    )
    hits_by_query, diag = store.search_nodes([question], limit=top_k)
    row_by_id = {row["evidence_block_id"]: row for row in rows}
    ranked = []
    for rank, hit in enumerate(hits_by_query.get(question, []), start=1):
        row = dict(row_by_id.get(str(hit.get("record_id")), {}))
        if not row:
            continue
        row["rank"] = rank
        row["score"] = float(hit.get("score", 0.0))
        ranked.append(row)
    return {
        "baseline": "evidence_dense",
        "retrieval_policy": "dense_evidence_projection_vector_search",
        "embedding": diag,
        "hyperedge_ids": _unique(
            edge_id
            for row in ranked
            for edge_id in row.get("linked_hyperedge_ids", []) or []
        ),
        "evidence_block_ids": [row["evidence_block_id"] for row in ranked],
        "node_ids": _unique(
            node_id
            for row in ranked
            for node_id in row.get("linked_node_ids", []) or []
        ),
        "pages": _unique_ints(row.get("page") for row in ranked),
        "evidence_blocks": ranked,
    }


def _baseline_store(
    *,
    graph_path: str | Path,
    baseline_name: str,
    records: Sequence[Mapping[str, Any]],
) -> NanoVectorStore:
    artifact_dir = Path(graph_path).parent / "eval_vdb" / baseline_name
    manifest_path = artifact_dir / MANIFEST_NAME
    if _baseline_manifest_usable(manifest_path, len(records)):
        return NanoVectorStore.from_manifest(manifest_path)

    store = NanoVectorStore.create_for_document(
        document_id=f"{Path(graph_path).stem}:{baseline_name}",
        artifact_dir=artifact_dir,
    )
    store.reset_document()
    for record in records:
        store.upsert_node(record)
    store.write_artifacts({"nodes": list(records), "hyperedges": []})
    return NanoVectorStore.from_manifest(manifest_path)


def _baseline_manifest_usable(manifest_path: Path, expected_count: int) -> bool:
    if not manifest_path.exists():
        return False
    try:
        import json

        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except Exception:
        return False
    if int(manifest.get("node_count", -1)) != expected_count:
        return False
    entity_vdb = manifest_path.parent / str(manifest.get("entity_vdb", ""))
    return entity_vdb.exists()


def _chunk_rows(parsed_dir: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for page in load_page_texts(parsed_dir):
        tokens = page.text.split()
        if not tokens:
            continue
        stride = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
        for start in range(0, len(tokens), stride):
            chunk_tokens = tokens[start : start + CHUNK_SIZE]
            if not chunk_tokens:
                continue
            rows.append(
                {
                    "chunk_id": f"chunk_{len(rows) + 1:06d}",
                    "page": page.page_number,
                    "source": page.source_key,
                    "start_token": start,
                    "end_token": start + len(chunk_tokens),
                    "text": _compact(" ".join(chunk_tokens), 1200),
                }
            )
            if start + CHUNK_SIZE >= len(tokens):
                break
    return rows


def _evidence_row(block: Any) -> dict[str, Any]:
    text = " ".join(
        item
        for item in [
            block.id,
            block.type,
            block.text,
            " ".join(block.linked_node_ids),
            " ".join(block.linked_hyperedge_ids),
        ]
        if item
    )
    return {
        "evidence_block_id": block.id,
        "type": block.type,
        "page": block.page,
        "score": 0.0,
        "linked_hyperedge_ids": block.linked_hyperedge_ids,
        "linked_node_ids": block.linked_node_ids,
        "text": _compact(text, 1200),
    }


def _terms(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.casefold())
        if len(token) >= 2
    ]


def _bm25ish_score(query_terms: Sequence[str], doc_terms: Sequence[str]) -> float:
    if not query_terms or not doc_terms:
        return 0.0
    counts: dict[str, int] = {}
    for term in doc_terms:
        counts[term] = counts.get(term, 0) + 1
    score = 0.0
    doc_len = max(len(doc_terms), 1)
    for term in set(query_terms):
        tf = counts.get(term, 0)
        if tf:
            score += (1.0 + math.log(tf)) / math.sqrt(doc_len)
    return round(score, 6)


def _rank_rows(rows: Sequence[Mapping[str, Any]], *, key: str) -> list[dict[str, Any]]:
    return sorted(
        (dict(row) for row in rows),
        key=lambda row: (float(row.get(key, 0.0)), str(row)),
        reverse=True,
    )


def _unique(values: Any) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            result.append(text)
            seen.add(text)
    return result


def _unique_ints(values: Any) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in seen:
            result.append(number)
            seen.add(number)
    return result


def _compact(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."
