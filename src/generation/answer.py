"""Compatibility wrapper for dynamic Generate orchestration.

The active generation implementation lives in :mod:`src.generation.generate`.
This module keeps the older ``answer_question`` API available for the UI and
evaluation code while routing calls through the dynamic MCP-style orchestrator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from .generate import generate_answer

ProgressCallback = Callable[[Mapping[str, Any]], None]


def answer_question(
    *,
    question: str,
    graph_path: str | Path,
    evidence_blocks_path: str | Path,
    model: str | None = None,
    vdb_manifest_path: str | Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Answer a question using the dynamic Generate module.

    Tool parameters such as retrieval width, expansion scope, and crop count are
    intentionally selected by the orchestrator through tool-call arguments.
    """
    result = generate_answer(
        question=question,
        graph_path=graph_path,
        evidence_blocks_path=evidence_blocks_path,
        model=model,
        vdb_manifest_path=vdb_manifest_path,
        progress_callback=progress_callback,
    )
    return _legacy_result(result)


def _legacy_result(result: Mapping[str, Any]) -> dict[str, Any]:
    shown_crops = [_legacy_crop(crop) for crop in result.get("shown_crops", []) or []]
    observations = list(result.get("observations", []) or [])
    retrieval = _retrieval_from_observations(observations)
    return {
        **dict(result),
        "generation_route": result.get("route", ""),
        "generation_stage": "complete",
        "generation_status": "완료",
        "generation_steps": _legacy_steps(result.get("steps", []) or []),
        "native_evidence_required": bool(result.get("used_multimodal", False)),
        "used_multimodal": bool(result.get("used_multimodal", False)),
        "shown_crops": shown_crops,
        "loaded_crops": shown_crops,
        "missing_crops": [],
        "retrieval": retrieval,
        "retrieve_parameters": {},
        "prompt_hyperedge_count": len(retrieval.get("hyperedges", [])),
        "prompt": "",
        "stage1_prompt": "",
        "stage2_prompt": "",
        "prompt_structure": {
            "graph": "start -> orchestrator <-> tools -> end",
            "flow": result.get("flow", []),
            "tool_calls": result.get("tool_calls", []),
        },
        "context_data": "",
        "source_chunks": [],
        "evidence_packets": [],
        "fallback_error": "",
        "gate_result": {
            "answer": str(result.get("answer", "")).strip(),
            "requires_native_evidence": bool(result.get("used_multimodal", False)),
            "required_evidence_block_ids": [
                crop.get("id", "") for crop in shown_crops if crop.get("id")
            ],
            "native_evidence_reason": "",
            "native_evidence_reasons": [],
            "sufficiency": "dynamic_orchestrator",
        },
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


def _legacy_steps(raw_steps: list[Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for item in raw_steps:
        if not isinstance(item, Mapping):
            continue
        node = str(item.get("node", "")).strip() or "orchestrator"
        if node.startswith("tool:"):
            message = f"도구 실행: {node.removeprefix('tool:')}"
            stage = "tool_call"
        elif node == "orchestrator":
            message = "오케스트레이터 판단 중"
            stage = "decision"
        else:
            message = node
            stage = str(item.get("stage", ""))
        output.append({"node": node, "stage": stage, "message": message})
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
            edge_id = str(edge.get("hyperedge_id", "")).strip()
            if edge_id and edge_id not in seen_edges:
                seen_edges.add(edge_id)
                hyperedges.append(dict(edge))
        for node in data.get("nodes", []) or []:
            if not isinstance(node, Mapping):
                continue
            node_id = str(node.get("node_id", "")).strip()
            if node_id and node_id not in seen_nodes:
                seen_nodes.add(node_id)
                nodes.append(dict(node))
    return {"hyperedges": hyperedges, "nodes": nodes}
