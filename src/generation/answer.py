"""Compatibility wrapper for Generate orchestration.

The active generation implementation lives in :mod:`src.generation.generate`.
This module keeps the older ``answer_question`` API available for the UI while
routing calls through the active generation loop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .generate import generate_answer

ProgressCallback = Callable[[Mapping[str, Any]], None]


def answer_question(
    *,
    question: str,
    graph_path: str | Path,
    evidence_blocks_path: str | Path,
    model: str | None = None,
    answer_mode: str = "default",
    vdb_manifest_path: str | Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Answer a question using the Generate module.

    Tool parameters are intentionally selected inside the generation loop.
    """
    result = generate_answer(
        question=question,
        graph_path=graph_path,
        evidence_blocks_path=evidence_blocks_path,
        model=model,
        answer_mode=answer_mode,
        vdb_manifest_path=vdb_manifest_path,
        progress_callback=progress_callback,
    )
    return _legacy_result(result)


def _legacy_result(result: Mapping[str, Any]) -> dict[str, Any]:
    shown_crops = [_legacy_crop(crop) for crop in result.get("shown_crops", []) or []]
    observations = list(result.get("observations", []) or [])
    retrieval = _retrieval_from_observations(observations)
    tool_trace = _compact_tool_trace(result)
    flow = list(result.get("flow", []) or [])
    route = str(result.get("route", "")).strip()
    used_multimodal = bool(result.get("used_multimodal", False))
    answer_source_selection = _compact_answer_source_selection(
        result.get("answer_source_selection", {})
    )
    semantic_queries = _compact_semantic_queries(result.get("semantic_queries", []))
    return {
        "question": result.get("question", ""),
        "answer": str(result.get("answer", "")).strip(),
        "route": route,
        "answer_mode": result.get("answer_mode", "default"),
        "graph_engine": result.get("graph_engine", "fixed_hypergraphrag_generate"),
        "flow": flow,
        "used_multimodal": used_multimodal,
        "shown_crops": shown_crops,
        "retrieval": retrieval,
        "tool_trace": tool_trace,
        "semantic_queries": semantic_queries,
        "answer_source_selection": answer_source_selection,
        "run_summary": {
            "route": route,
            "answer_mode": result.get("answer_mode", "default"),
            "used_multimodal": used_multimodal,
            "semantic_queries": semantic_queries,
            "answer_source_selection": answer_source_selection,
            "flow": flow,
            "counts": {
                "tool_calls": len(tool_trace),
                "retrieved_hyperedges": len(retrieval.get("hyperedges", [])),
                "retrieved_nodes": len(retrieval.get("nodes", [])),
                "shown_crops": len(shown_crops),
            },
        },
        "generation_steps": _legacy_steps(flow),
    }


def _legacy_crop(crop: Mapping[str, Any]) -> dict[str, Any]:
    crop_id = str(crop.get("id") or crop.get("evidence_block_id") or "").strip()
    return {
        **dict(crop),
        "id": crop_id,
        "marker": f"[SHOW_CROP:{crop_id}]" if crop_id else "",
        "crop_path": str(crop.get("crop_path", "")),
        "source_page_path": str(crop.get("source_page_path", "")),
        "type": crop.get("type", ""),
        "page": crop.get("page", ""),
    }


def _legacy_steps(raw_flow: list[Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for item in raw_flow:
        node = str(item or "").strip()
        if not node or node in {"start", "end"}:
            continue
        if node.startswith("tool:"):
            message = f"도구 실행: {node.removeprefix('tool:')}"
            stage = "tool_call"
        elif node in {"orchestrator", "controller"}:
            message = "근거 판단 중"
            stage = "decision"
        else:
            message = node
            stage = ""
        output.append({"node": node, "stage": stage, "message": message})
    return output


def _compact_tool_trace(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    calls = [call for call in result.get("tool_calls", []) or [] if isinstance(call, Mapping)]
    observations = [
        observation
        for observation in result.get("observations", []) or []
        if isinstance(observation, Mapping)
    ]
    observations_by_call_id = {
        str(observation.get("call_id", "")): observation for observation in observations
    }
    output: list[dict[str, Any]] = []
    for call in calls:
        call_id = str(call.get("id", "")).strip()
        tool = str(call.get("tool", "")).strip()
        item: dict[str, Any] = {
            "call_id": call_id,
            "tool": tool,
            "arguments": _compact_tool_arguments(tool, call.get("arguments", {})),
            "result": _compact_observation(observations_by_call_id.get(call_id)),
        }
        reason = str(call.get("reason", "") or "").strip()
        if reason:
            item["reason"] = _compact_text(reason, 180)
        repair_notes = _string_list(call.get("repair_notes", []))
        if repair_notes:
            item["repair_notes"] = [_compact_text(note, 140) for note in repair_notes]
        output.append(item)
    return output


def _compact_answer_source_selection(raw_selection: Any) -> dict[str, Any]:
    if not isinstance(raw_selection, Mapping):
        return {}
    return _drop_empty(
        {
            "semantic_queries": _compact_semantic_queries(
                raw_selection.get("semantic_queries", [])
            ),
            "hyperedge_ids": _limited_strings(raw_selection.get("hyperedge_ids", [])),
            "crop_ids": _limited_strings(raw_selection.get("crop_ids", [])),
            "notes": _compact_text(raw_selection.get("notes", ""), 180),
        }
    )


def _compact_semantic_queries(raw_queries: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
        return []
    output: list[dict[str, Any]] = []
    for raw in raw_queries[:8]:
        if not isinstance(raw, Mapping):
            continue
        output.append(
            _drop_empty(
                {
                    "id": _compact_text(raw.get("id", ""), 40),
                    "query": _compact_text(raw.get("query", ""), 180),
                    "state": _compact_text(
                        raw.get("state", raw.get("status", "")), 40
                    ),
                    "completion_reason": _compact_text(
                        raw.get("completion_reason", raw.get("completion_type", "")),
                        60,
                    ),
                    "note": _compact_text(
                        raw.get("note", raw.get("source_notes", "")),
                        220,
                    ),
                    "retrieve_log": _compact_query_logs(raw.get("retrieve_log", [])),
                    "crop_log": _compact_query_logs(raw.get("crop_log", [])),
                }
            )
        )
    return output


def _compact_query_logs(raw_logs: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_logs, Sequence) or isinstance(raw_logs, (str, bytes)):
        return []
    output: list[dict[str, Any]] = []
    for raw in raw_logs[:4]:
        if not isinstance(raw, Mapping):
            continue
        output.append(
            _drop_empty(
                {
                    "query": _compact_text(raw.get("query", ""), 120),
                    "evidence_block_id": _compact_text(
                        raw.get("evidence_block_id", ""), 80
                    ),
                    "projection_query": _compact_text(
                        raw.get("projection_query", ""), 120
                    ),
                    "hyperedge_count": len(raw.get("hyperedges", []) or []),
                    "node_count": len(raw.get("nodes", []) or []),
                    "relevant": raw.get("relevant"),
                    "answer": _compact_text(raw.get("answer", ""), 120),
                }
            )
        )
    return output


def _compact_semantic_query_sources(raw_sources: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_sources, Sequence) or isinstance(raw_sources, (str, bytes)):
        return []
    output: list[dict[str, Any]] = []
    for raw in raw_sources[:8]:
        if not isinstance(raw, Mapping):
            continue
        output.append(
            _drop_empty(
                {
                    "kind": _compact_text(raw.get("kind", ""), 40),
                    "id": _compact_text(raw.get("id", ""), 80),
                    "answer": _compact_text(raw.get("answer", ""), 180),
                    "support": _compact_text(raw.get("support", ""), 220),
                    "note": _compact_text(raw.get("note", ""), 140),
                }
            )
        )
    return output


def _compact_search_leads(raw_leads: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_leads, Sequence) or isinstance(raw_leads, (str, bytes)):
        return []
    output: list[dict[str, Any]] = []
    for raw in raw_leads[:6]:
        if not isinstance(raw, Mapping):
            continue
        output.append(
            _drop_empty(
                {
                    "source_id": _compact_text(raw.get("source_id", ""), 80),
                    "lead_query": _compact_text(raw.get("lead_query", ""), 180),
                    "recommended_tool": _compact_text(
                        raw.get("recommended_tool", ""), 40
                    ),
                    "target": _limited_strings(raw.get("target", [])),
                    "reason": _compact_text(raw.get("reason", ""), 140),
                }
            )
        )
    return output


def _compact_tool_arguments(tool: str, raw_arguments: Any) -> dict[str, Any]:
    if not isinstance(raw_arguments, Mapping):
        return {}
    arguments = dict(raw_arguments)
    if tool in {"retrieve", "retrieve_hyperedge"}:
        return _drop_empty(
            {
                "query_id": _compact_text(arguments.get("query_id", ""), 40),
                "query": _compact_text(arguments.get("query", ""), 180),
                "target_query": _compact_text(arguments.get("target_query", ""), 180),
                "limit": arguments.get("limit"),
                "grounded_by": _limited_strings(arguments.get("grounded_by", [])),
            }
        )
    if tool == "expand":
        return _drop_empty(
            {
                "target_query": _compact_text(arguments.get("target_query", ""), 180),
                "type": _compact_text(arguments.get("type", ""), 40),
                "target": _limited_strings(arguments.get("target", [])),
                "limit": arguments.get("limit"),
                "grounded_by": _limited_strings(arguments.get("grounded_by", [])),
            }
        )
    if tool in {"crops", "invest_evidence_block"}:
        return _drop_empty(
            {
                "query_id": _compact_text(arguments.get("query_id", ""), 40),
                "target_query": _compact_text(arguments.get("target_query", ""), 180),
                "projection_query": _compact_text(
                    arguments.get("projection_query", ""), 180
                ),
                "evidence_block_ids": _limited_strings(
                    arguments.get("evidence_block_ids")
                ),
                "grounded_by": _limited_strings(arguments.get("grounded_by", [])),
            }
        )
    if tool == "select_evidence":
        return _drop_empty(
            {
                "target_query": _compact_text(arguments.get("target_query", ""), 180),
                "candidate_evidence_block_ids": _limited_strings(
                    arguments.get("candidate_evidence_block_ids")
                ),
            }
        )
    return {
        key: value
        for key, value in arguments.items()
        if key in {"target_query", "limit", "type", "target"}
    }


def _compact_observation(observation: Mapping[str, Any] | None) -> dict[str, Any]:
    if not observation:
        return {}
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        data = {}
    tool = str(observation.get("tool", "")).strip()
    output: dict[str, Any] = _drop_empty(
        {
            "summary": _compact_text(observation.get("summary", ""), 180),
            "error": _compact_text(observation.get("error", ""), 180),
        }
    )
    if tool in {"retrieve", "retrieve_hyperedge"}:
        hyperedges = [
            edge for edge in data.get("hyperedges", []) or [] if isinstance(edge, Mapping)
        ]
        nodes = [node for node in data.get("nodes", []) or [] if isinstance(node, Mapping)]
        output.update(
            _drop_empty(
                {
                    "query": _compact_text(data.get("query", ""), 160),
                    "hyperedge_count": len(hyperedges),
                    "node_count": len(nodes),
                    "hyperedge_ids": _limited_strings(
                        _record_id(edge, "hyperedge_id") for edge in hyperedges
                    ),
                    "node_ids": _limited_strings(_record_id(node, "node_id") for node in nodes),
                }
            )
        )
    elif tool == "expand":
        hyperedges = [
            edge for edge in data.get("hyperedges", []) or [] if isinstance(edge, Mapping)
        ]
        nodes = [node for node in data.get("nodes", []) or [] if isinstance(node, Mapping)]
        evidence_blocks = [
            block for block in data.get("evidence_blocks", []) or [] if isinstance(block, Mapping)
        ]
        request = data.get("request", {})
        output.update(
            _drop_empty(
                {
                    "request": _compact_tool_arguments("expand", request),
                    "hyperedge_count": len(hyperedges),
                    "node_count": len(nodes),
                    "evidence_block_count": len(evidence_blocks),
                    "hyperedge_ids": _limited_strings(
                        _record_id(edge, "hyperedge_id") for edge in hyperedges
                    ),
                    "node_ids": _limited_strings(_record_id(node, "node_id") for node in nodes),
                    "evidence_block_ids": _limited_strings(
                        _record_id(block, "evidence_block_id") for block in evidence_blocks
                    ),
                }
            )
        )
    elif tool in {"crops", "invest_evidence_block"}:
        inspected = [
            block
            for block in data.get("inspected_crops", []) or []
            if isinstance(block, Mapping)
        ]
        request = data.get("request", {})
        output.update(
            _drop_empty(
                {
                    "request": _compact_tool_arguments(tool, request),
                    "inspected_crop_count": len(inspected),
                    "crop_ids": _limited_strings(
                        _record_id(block, "evidence_block_id") for block in inspected
                    ),
                }
            )
        )
    elif tool == "select_evidence":
        candidates = [
            block for block in data.get("candidates", []) or [] if isinstance(block, Mapping)
        ]
        output.update(
            _drop_empty(
                {
                    "candidate_count": len(candidates),
                    "selected_crop_ids": _limited_strings(
                        data.get("inspect_evidence_block_ids")
                    ),
                }
            )
        )
    return output


def _retrieval_from_observations(observations: list[Any]) -> dict[str, Any]:
    hyperedges: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    seen_edges: set[str] = set()
    seen_nodes: set[str] = set()
    for observation in observations:
        if not isinstance(observation, Mapping):
            continue
        data = observation.get("data", {})
        if not isinstance(data, Mapping):
            continue
        for edge in data.get("hyperedges", []) or []:
            if not isinstance(edge, Mapping):
                continue
            edge_id = _record_id(edge, "hyperedge_id")
            if edge_id and edge_id not in seen_edges:
                seen_edges.add(edge_id)
                hyperedges.append(_compact_hyperedge(edge))
        for node in data.get("nodes", []) or []:
            if not isinstance(node, Mapping):
                continue
            node_id = _record_id(node, "node_id")
            if node_id and node_id not in seen_nodes:
                seen_nodes.add(node_id)
                nodes.append(_compact_node(node))
    return {"hyperedges": hyperedges, "nodes": nodes}


def _compact_hyperedge(edge: Mapping[str, Any]) -> dict[str, Any]:
    return _drop_empty(
        {
            "hyperedge_id": _record_id(edge, "hyperedge_id"),
            "type": edge.get("type", ""),
            "description": _compact_text(edge.get("description", ""), 220),
            "nodes": _limited_strings(
                _record_id(node, "node_id") if isinstance(node, Mapping) else node
                for node in edge.get("nodes", []) or []
            ),
            "pages": _limited_strings(edge.get("pages", [])),
            "linked_evidence_block_ids": _limited_strings(
                edge.get("linked_evidence_block_ids")
                or edge.get("evidence_block_ids")
                or edge.get("evidence_ids")
            ),
            "score": edge.get("retrieval_score", edge.get("score")),
        }
    )


def _compact_node(node: Mapping[str, Any]) -> dict[str, Any]:
    return _drop_empty(
        {
            "node_id": _record_id(node, "node_id"),
            "name": node.get("name", ""),
            "entity_type": node.get("entity_type") or node.get("type", ""),
            "description": _compact_text(node.get("description", ""), 180),
            "score": node.get("score"),
        }
    )


def _record_id(item: Mapping[str, Any], primary_key: str) -> str:
    return str(item.get(primary_key) or item.get("id") or "").strip()


def _drop_empty(values: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in values.items()
        if value is not None and value != "" and value != [] and value != {}
    }


def _limited_strings(raw: Any, *, limit: int = 8) -> list[str]:
    values = _string_list(raw)
    if len(values) <= limit:
        return values
    return [*values[:limit], f"+{len(values) - limit} more"]


def _string_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    try:
        iterator = iter(raw)
    except TypeError:
        value = str(raw).strip()
        return [value] if value else []
    output: list[str] = []
    for item in iterator:
        value = str(item).strip()
        if value:
            output.append(value)
    return output


def _compact_text(raw: Any, limit: int) -> str:
    text = " ".join(str(raw or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."
