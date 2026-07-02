"""Fixed HyperGraphRAG generation with optional native evidence inspection.

Flow:
    HyperGraphRAG retrieval -> evidence selector -> selected crop inspection
    -> answer from retrieved knowledge and inspected evidence
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.construction.evidence.models import (
    EVIDENCE_TYPES,
    EvidenceBlock,
    EvidenceBlockCollection,
)
from src.generation.prompts import (
    CROP_SYSTEM_PROMPT,
    EVIDENCE_SELECTOR_SYSTEM_PROMPT,
    FINAL_SYNTHESIS_SYSTEM_PROMPT,
    RQ1_FINAL_SYNTHESIS_SYSTEM_PROMPT,
)
from src.tools.config import generation_llm_model
from src.tools.embedding import default_manifest_path, usable_vdb_manifest
from src.tools.llm import call_llm_json, call_llm_text, supports_temperature_zero
from src.tools.retrieval import retrieve as hypergraphrag_retrieve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_RETRIEVE_LIMIT = 60
STATIC_EXPANSION_LIMIT = 50
SELECTOR_CANDIDATE_LIMIT = 80
SELECTOR_HYPEREDGE_LIMIT = 6
ANSWER_MODE_DEFAULT = "default"
ANSWER_MODE_RQ1 = "rq1"
ProgressCallback = Callable[[Mapping[str, Any]], None]


def generate_answer(
    *,
    question: str,
    graph_path: str | Path,
    evidence_blocks_path: str | Path,
    model: str | None = None,
    answer_mode: str = ANSWER_MODE_DEFAULT,
    vdb_manifest_path: str | Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Answer a question with fixed HyperGraphRAG retrieval plus evidence selection."""
    model = model or generation_llm_model()
    answer_mode = _normalize_answer_mode(answer_mode)
    graph_file = Path(graph_path)
    evidence_file = Path(evidence_blocks_path)
    graph = _read_json(graph_file)
    manifest_path = _resolve_vdb_manifest(
        graph_path=graph_file,
        graph=graph,
        explicit_manifest_path=Path(vdb_manifest_path) if vdb_manifest_path else None,
    )
    context = GenerationContext(
        graph=graph,
        graph_path=graph_file,
        evidence_blocks_path=evidence_file,
        vdb_manifest_path=manifest_path,
        model=model,
    )
    state: dict[str, Any] = {
        "question": question,
        "model": model,
        "answer_mode": answer_mode,
        "flow": ["start"],
        "tool_calls": [],
        "observations": [],
        "used_multimodal": False,
        "inspected_crops": [],
    }
    _emit(progress_callback, node="start", stage="start", message="Generate started")

    retrieve_observation = _run_retrieve(
        query=question.strip(),
        arguments=_hypergraphrag_retrieve_arguments(model),
        context=context,
        state=state,
        progress_callback=progress_callback,
    )
    state["retrieved_hyperedges"] = retrieve_observation.get("data", {}).get(
        "hyperedges",
        [],
    )
    state["retrieved_nodes"] = retrieve_observation.get("data", {}).get("nodes", [])
    state["evidence_candidates"] = _evidence_candidates_from_hyperedges(
        state["retrieved_hyperedges"],
        context,
    )

    selection = _select_evidence_blocks(
        question=question,
        state=state,
        context=context,
        model=model,
    )
    state["evidence_selection"] = selection
    _record_evidence_selection(
        selection,
        state=state,
        progress_callback=progress_callback,
    )

    inspect_requests = _inspection_requests(selection)
    for request in inspect_requests:
        evidence_id = str(request.get("evidence_block_id") or "").strip()
        projection_query = str(request.get("projection_query") or "").strip()
        _run_evidence_inspection(
            request={
                "evidence_block_ids": [evidence_id],
                "projection_query": projection_query,
                "question": question.strip(),
                "linked_hyperedge_ids": _string_list(
                    request.get("linked_hyperedge_ids", [])
                ),
                "reason": str(request.get("selection_note") or "").strip(),
            },
            context=context,
            state=state,
            progress_callback=progress_callback,
        )

    return _answer_from_state(
        question=question,
        state=state,
        model=model,
        graph_path=graph_file,
        evidence_blocks_path=evidence_file,
        vdb_manifest_path=manifest_path,
        progress_callback=progress_callback,
    )


def _hypergraphrag_retrieve_arguments(model: str) -> dict[str, Any]:
    return {
        "top_nodes_per_entity": STATIC_RETRIEVE_LIMIT,
        "top_hyperedges": STATIC_RETRIEVE_LIMIT,
        "max_expanded_hyperedges": STATIC_EXPANSION_LIMIT,
        "max_expanded_nodes": STATIC_EXPANSION_LIMIT,
        "query_extraction_model": model,
    }


def _run_retrieve(
    *,
    query: str,
    arguments: Mapping[str, Any],
    context: "GenerationContext",
    state: dict[str, Any],
    progress_callback: ProgressCallback | None,
) -> dict[str, Any]:
    if not query:
        raise RuntimeError("retrieve(query, arguments) requires query")
    call = {
        "tool": "retrieve",
        "arguments": {"query": query, **dict(arguments)},
        "reason": "HyperGraphRAG retrieval over the original question.",
    }
    call_id = f"call_{len(state['tool_calls']) + 1:03d}"
    recorded_call = {**call, "id": call_id}
    _emit(
        progress_callback,
        node="tool:retrieve",
        stage="tool_call",
        message=_tool_call_message(recorded_call),
        details=_tool_call_progress_details(recorded_call),
    )
    observation = context.retrieve(query=query, arguments=arguments)
    observation["id"] = f"obs_{len(state['observations']) + 1:03d}"
    observation["call_id"] = call_id
    state["flow"].append("tool:retrieve")
    state["tool_calls"].append(recorded_call)
    state["observations"].append(observation)
    _apply_observation_to_state(state, observation)
    _emit(
        progress_callback,
        node="tool:retrieve",
        stage="tool_result",
        message=_tool_result_message(observation),
        details=_tool_result_progress_details(observation),
    )
    return observation


def _run_evidence_inspection(
    *,
    request: Mapping[str, Any],
    context: "GenerationContext",
    state: dict[str, Any],
    progress_callback: ProgressCallback | None,
) -> dict[str, Any]:
    errors = context.validate_inspection_request(request, state=state)
    if errors:
        raise RuntimeError("Invalid evidence inspection request: " + "; ".join(errors))
    call = {
        "tool": "invest_evidence_block",
        "arguments": dict(request),
        "reason": "Inspect evidence selected from retrieved HyperGraphRAG context.",
    }
    call_id = f"call_{len(state['tool_calls']) + 1:03d}"
    recorded_call = {**call, "id": call_id}
    _emit(
        progress_callback,
        node="tool:invest_evidence_block",
        stage="tool_call",
        message=_tool_call_message(recorded_call),
        details=_tool_call_progress_details(recorded_call),
    )
    observation = context.inspect_evidence(request, state=state)
    observation["id"] = f"obs_{len(state['observations']) + 1:03d}"
    observation["call_id"] = call_id
    state["flow"].append("tool:invest_evidence_block")
    state["tool_calls"].append(recorded_call)
    state["observations"].append(observation)
    _apply_observation_to_state(state, observation)
    _emit(
        progress_callback,
        node="tool:invest_evidence_block",
        stage="tool_result",
        message=_tool_result_message(observation),
        details=_tool_result_progress_details(observation),
    )
    return observation


def _evidence_candidates_from_hyperedges(
    hyperedges: Sequence[Any],
    tools: "GenerationContext",
) -> list[dict[str, Any]]:
    candidates_by_id: dict[str, dict[str, Any]] = {}
    for edge in hyperedges:
        if not isinstance(edge, Mapping):
            continue
        edge_id = _edge_id(edge)
        linked_ids = _string_list(edge.get("linked_evidence_block_ids", []))
        if not linked_ids and edge_id:
            linked_ids = tools.edge_to_evidence_ids.get(edge_id, [])
        for evidence_id in linked_ids:
            block = tools.evidence_by_id.get(evidence_id)
            if block is None or block.type not in EVIDENCE_TYPES:
                continue
            candidate = candidates_by_id.setdefault(
                evidence_id,
                {
                    "evidence_block_id": block.id,
                    "type": block.type,
                    "page": block.page,
                    "projection_text": block.text,
                    "linked_hyperedge_ids": [],
                    "linked_hyperedges": [],
                },
            )
            if edge_id:
                candidate["linked_hyperedge_ids"] = _unique(
                    [*candidate.get("linked_hyperedge_ids", []), edge_id]
                )
    for candidate in candidates_by_id.values():
        linked_hyperedges = []
        for linked_edge_id in candidate.get("linked_hyperedge_ids", []):
            edge = tools.hyperedge_by_id.get(linked_edge_id, {})
            linked_hyperedges.append(
                {
                    "hyperedge_id": linked_edge_id,
                    "type": edge.get("type", ""),
                    "description": edge.get("description", ""),
                }
            )
        candidate["linked_hyperedges"] = linked_hyperedges
    return list(candidates_by_id.values())


def _select_evidence_blocks(
    *,
    question: str,
    state: Mapping[str, Any],
    context: "GenerationContext",
    model: str,
) -> dict[str, Any]:
    candidates = [
        candidate
        for candidate in state.get("evidence_candidates", []) or []
        if isinstance(candidate, Mapping)
    ]
    if not candidates:
        return {
            "inspect_requests": [],
            "inspect_evidence_block_ids": [],
            "selection_notes": {},
        }
    prompt = "\n".join(
        [
            "---Question---",
            question,
            "",
            "---Retrieved linked evidence candidates---",
            _json_preview(_selector_candidates_for_prompt(candidates)),
            "",
            "---Instructions---",
            "Select any evidence blocks whose native crop may be needed to answer the question.",
            "For each candidate, reason from the projection text and linked hyperedges.",
            (
                "Include a candidate only when there is a logically valid reason to "
                "inspect it, or when the crop is logically worth inspecting to verify "
                "information needed by the question."
            ),
            "For every selected block, write a specific projection_query telling the VLM what to inspect.",
            "The projection_query must be grounded in the linked hyperedge descriptions and evidence projection text.",
            "Return JSON only.",
        ]
    )
    payload = call_llm_json(
        _llm_request(
            model=model,
            system_prompt=EVIDENCE_SELECTOR_SYSTEM_PROMPT,
            content=prompt,
            response_format={"type": "json_object"},
        ),
        stage="generate_evidence_selector",
        context={"question": question},
    )
    return _normalize_evidence_selection(payload, candidates=candidates, context=context)


def _selector_candidates_for_prompt(
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for candidate in candidates[:SELECTOR_CANDIDATE_LIMIT]:
        linked_hyperedges = []
        for edge in candidate.get("linked_hyperedges", []) or []:
            if not isinstance(edge, Mapping):
                continue
            linked_hyperedges.append(
                {
                    "hyperedge_id": edge.get("hyperedge_id", ""),
                    "type": edge.get("type", ""),
                    "description": str(edge.get("description", "") or ""),
                }
            )
            if len(linked_hyperedges) >= SELECTOR_HYPEREDGE_LIMIT:
                break
        output.append(
            {
                "evidence_block_id": candidate.get("evidence_block_id", ""),
                "type": candidate.get("type", ""),
                "page": candidate.get("page", ""),
                "projection_text": str(candidate.get("projection_text", "") or ""),
                "linked_hyperedge_ids": _string_list(
                    candidate.get("linked_hyperedge_ids", [])
                ),
                "linked_hyperedges": linked_hyperedges,
            }
        )
    return output


def _normalize_evidence_selection(
    payload: Any,
    *,
    candidates: Sequence[Mapping[str, Any]],
    context: "GenerationContext",
) -> dict[str, Any]:
    candidate_by_id = {
        str(candidate.get("evidence_block_id") or "").strip(): candidate
        for candidate in candidates
        if str(candidate.get("evidence_block_id") or "").strip()
    }
    raw_requests = _raw_inspect_requests(payload)
    seen: set[str] = set()
    requests: list[dict[str, Any]] = []
    invalid: list[str] = []
    for raw in raw_requests:
        evidence_id = str(raw.get("evidence_block_id") or raw.get("id") or "").strip()
        if not evidence_id:
            invalid.append("inspect request is missing evidence_block_id")
            continue
        if evidence_id in seen:
            continue
        projection_query = str(
            raw.get("projection_query") or raw.get("query") or ""
        ).strip()
        if not projection_query:
            invalid.append(f"{evidence_id} is missing projection_query")
        candidate = candidate_by_id.get(evidence_id)
        block = context.evidence_by_id.get(evidence_id)
        if candidate is None:
            invalid.append(f"{evidence_id} was not linked from retrieved hyperedges")
        elif block is None:
            invalid.append(f"{evidence_id} is unknown")
        elif block.type not in EVIDENCE_TYPES:
            invalid.append(f"{evidence_id} is not an inspectable evidence type")
        linked_hyperedge_ids = _string_list(raw.get("linked_hyperedge_ids", []))
        if candidate is not None:
            allowed_edge_ids = set(
                _string_list(candidate.get("linked_hyperedge_ids", []))
            )
            if linked_hyperedge_ids:
                bad_edge_ids = [
                    edge_id
                    for edge_id in linked_hyperedge_ids
                    if edge_id not in allowed_edge_ids
                ]
                if bad_edge_ids:
                    invalid.append(
                        f"{evidence_id} references unlinked retrieved hyperedge(s): "
                        + ", ".join(bad_edge_ids)
                    )
            else:
                linked_hyperedge_ids = _string_list(
                    candidate.get("linked_hyperedge_ids", [])
                )
        if evidence_id and projection_query and candidate is not None and block is not None:
            selection_note = str(
                raw.get("selection_note") or raw.get("note") or raw.get("reason") or ""
            ).strip()
            seen.add(evidence_id)
            requests.append(
                {
                    "evidence_block_id": evidence_id,
                    "projection_query": projection_query,
                    "linked_hyperedge_ids": linked_hyperedge_ids,
                    "selection_note": selection_note,
                }
            )
    if invalid:
        raise RuntimeError("Invalid evidence selector output: " + "; ".join(invalid))
    selected_ids = [request["evidence_block_id"] for request in requests]
    raw_selection_notes = _normalize_selection_notes(
        payload.get("selection_notes", {}) if isinstance(payload, Mapping) else {}
    )
    selection_notes = {
        evidence_id: raw_selection_notes[evidence_id]
        for evidence_id in selected_ids
        if evidence_id in raw_selection_notes
    }
    for request in requests:
        evidence_id = request["evidence_block_id"]
        if request.get("selection_note") and evidence_id not in selection_notes:
            selection_notes[evidence_id] = str(request["selection_note"])
    return {
        "inspect_requests": requests,
        "inspect_evidence_block_ids": selected_ids,
        "selection_notes": selection_notes,
    }


def _raw_inspect_requests(payload: Any) -> list[Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        return []
    raw_requests = payload.get("inspect_requests", [])
    if isinstance(raw_requests, Sequence) and not isinstance(raw_requests, (str, bytes)):
        return [item for item in raw_requests if isinstance(item, Mapping)]
    return []


def _inspection_requests(selection: Mapping[str, Any]) -> list[dict[str, Any]]:
    requests = selection.get("inspect_requests", [])
    if not isinstance(requests, Sequence) or isinstance(requests, (str, bytes)):
        return []
    return [dict(request) for request in requests if isinstance(request, Mapping)]


def _normalize_selection_notes(raw: Any) -> dict[str, str]:
    if isinstance(raw, Mapping):
        return {
            str(key).strip(): str(value or "").strip()
            for key, value in raw.items()
            if str(key).strip()
        }
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        notes: dict[str, str] = {}
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            evidence_id = str(item.get("evidence_block_id") or item.get("id") or "").strip()
            note = str(item.get("note") or item.get("reason") or "").strip()
            if evidence_id:
                notes[evidence_id] = note
        return notes
    return {}


def _record_evidence_selection(
    selection: Mapping[str, Any],
    *,
    state: dict[str, Any],
    progress_callback: ProgressCallback | None,
) -> None:
    call_id = f"call_{len(state['tool_calls']) + 1:03d}"
    selected_ids = _string_list(selection.get("inspect_evidence_block_ids", []))
    inspect_requests = _inspection_requests(selection)
    candidate_ids = [
        str(candidate.get("evidence_block_id") or "").strip()
        for candidate in state.get("evidence_candidates", []) or []
        if isinstance(candidate, Mapping)
    ]
    call = {
        "id": call_id,
        "tool": "select_evidence",
        "arguments": {
            "target_query": state.get("question", ""),
            "candidate_evidence_block_ids": candidate_ids,
            "inspect_requests": inspect_requests,
        },
        "reason": "LLM selected retrieved linked evidence blocks and per-crop inspection queries.",
    }
    observation = {
        "id": f"obs_{len(state['observations']) + 1:03d}",
        "call_id": call_id,
        "tool": "select_evidence",
        "summary": f"Selected {len(selected_ids)} evidence block crop(s) for inspection.",
        "data": {
            "request": call["arguments"],
            "candidates": state.get("evidence_candidates", []),
            "inspect_requests": inspect_requests,
            "inspect_evidence_block_ids": selected_ids,
            "selection_notes": dict(selection.get("selection_notes", {}) or {}),
        },
    }
    _emit(
        progress_callback,
        node="tool:select_evidence",
        stage="tool_call",
        message=_tool_call_message(call),
        details=_tool_call_progress_details(call),
    )
    state["flow"].append("tool:select_evidence")
    state["tool_calls"].append(call)
    state["observations"].append(observation)
    _emit(
        progress_callback,
        node="tool:select_evidence",
        stage="tool_result",
        message=_tool_result_message(observation),
        details=_tool_result_progress_details(observation),
    )


class GenerationContext:
    """Stateful context for fixed HyperGraphRAG generation."""

    def __init__(
        self,
        *,
        graph: Mapping[str, Any],
        graph_path: Path,
        evidence_blocks_path: Path,
        vdb_manifest_path: Path,
        model: str,
    ) -> None:
        self.graph = dict(graph)
        self.graph_path = graph_path
        self.evidence_blocks_path = evidence_blocks_path
        self.vdb_manifest_path = vdb_manifest_path
        self.model = model
        self.evidence = EvidenceBlockCollection.load(evidence_blocks_path)
        self.node_by_id = {
            str(node.get("id") or node.get("node_id")): dict(node)
            for node in self.graph.get("nodes", []) or []
            if isinstance(node, Mapping) and (node.get("id") or node.get("node_id"))
        }
        self.hyperedge_by_id = {
            _edge_id(edge): dict(edge)
            for edge in self.graph.get("hyperedges", []) or []
            if isinstance(edge, Mapping) and _edge_id(edge)
        }
        self.evidence_by_id = {block.id: block for block in self.evidence.blocks}
        self.edge_to_evidence_ids = _build_edge_to_evidence_ids(
            self.hyperedge_by_id.values(),
            self.evidence.blocks,
        )
        self.evidence_to_edge_ids = _build_evidence_to_edge_ids(
            self.hyperedge_by_id.values(),
            self.evidence.blocks,
        )

    def validate_inspection_request(
        self,
        request: Mapping[str, Any],
        *,
        state: Mapping[str, Any],
    ) -> list[str]:
        evidence_ids = _string_list(request.get("evidence_block_ids", []))
        projection_query = str(request.get("projection_query") or "").strip()
        errors: list[str] = []
        if not evidence_ids:
            errors.append("invest_evidence_block requires evidence_block_ids")
        if not projection_query:
            errors.append("invest_evidence_block requires projection_query")
        candidate_ids = {
            str(candidate.get("evidence_block_id") or "").strip()
            for candidate in state.get("evidence_candidates", []) or []
            if isinstance(candidate, Mapping)
        }
        inspected_ids = {
            str(block.get("evidence_block_id") or "").strip()
            for block in state.get("inspected_crops", []) or []
            if isinstance(block, Mapping)
        }
        for evidence_id in evidence_ids:
            block = self.evidence_by_id.get(evidence_id)
            if block is None:
                errors.append(f"unknown evidence_block target: {evidence_id}")
                continue
            if block.type not in EVIDENCE_TYPES:
                errors.append(f"evidence_block is not inspectable type: {evidence_id}")
            if evidence_id not in candidate_ids:
                errors.append(f"evidence_block was not linked from retrieved hyperedges: {evidence_id}")
            if evidence_id in inspected_ids:
                errors.append(f"evidence_block already inspected: {evidence_id}")
            if not _resolve_project_path(block.crop_path).exists():
                errors.append(f"crop file does not exist: {evidence_id}")
        return errors

    def retrieve(self, *, query: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Run HyperGraphRAG retrieval with explicit query + retrieval arguments."""
        result = hypergraphrag_retrieve(
            query=query,
            graph_path=self.graph_path,
            graph=self.graph,
            vdb_manifest_path=self.vdb_manifest_path,
            top_nodes_per_entity=_positive_int(
                arguments.get("top_nodes_per_entity"),
                STATIC_RETRIEVE_LIMIT,
            ),
            top_hyperedges=_positive_int(
                arguments.get("top_hyperedges"),
                STATIC_RETRIEVE_LIMIT,
            ),
            max_expanded_hyperedges=_positive_int(
                arguments.get("max_expanded_hyperedges"),
                STATIC_EXPANSION_LIMIT,
            ),
            max_expanded_nodes=_positive_int(
                arguments.get("max_expanded_nodes"),
                STATIC_EXPANSION_LIMIT,
            ),
            query_extraction_model=str(
                arguments.get("query_extraction_model") or self.model
            ),
        )
        hyperedges = [
            self._public_hyperedge(edge)
            for edge in result.get("hyperedges", [])[:STATIC_RETRIEVE_LIMIT]
            if isinstance(edge, Mapping)
        ]
        nodes = [
            self._public_node(node)
            for node in result.get("nodes", [])[:STATIC_EXPANSION_LIMIT]
            if isinstance(node, Mapping)
        ]
        return {
            "tool": "retrieve",
            "summary": f"Retrieved {len(hyperedges)} hyperedges: {query}",
            "data": {
                "request": {
                    "query": query,
                    **dict(arguments),
                },
                "query": query,
                "hyperedges": hyperedges,
                "nodes": nodes,
                "query_extraction": result.get("query_extraction", {}),
                "retrieval_policy": result.get("retrieval_policy", ""),
            },
        }

    def inspect_evidence(
        self,
        request: Mapping[str, Any],
        *,
        state: Mapping[str, Any],
    ) -> dict[str, Any]:
        question = str(request.get("question") or state.get("question") or "").strip()
        projection_query = str(request.get("projection_query") or "").strip()
        evidence_ids = _string_list(request.get("evidence_block_ids", []))
        candidates = [self.evidence_by_id[evidence_id] for evidence_id in evidence_ids]
        selected_edge_ids = set(_string_list(request.get("linked_hyperedge_ids", [])))
        linked_hyperedges = [
            self._public_hyperedge(self.hyperedge_by_id[edge_id])
            for evidence_id in evidence_ids
            for edge_id in self.evidence_to_edge_ids.get(evidence_id, [])
            if edge_id in self.hyperedge_by_id
            and (not selected_edge_ids or edge_id in selected_edge_ids)
        ]
        prompt = _build_crop_prompt(
            question=question,
            projection_query=projection_query,
            evidence_blocks=[self._public_evidence_block(block) for block in candidates],
            linked_hyperedges=linked_hyperedges,
        )
        try:
            payload = call_llm_json(
                _llm_request(
                    model=self.model,
                    system_prompt=CROP_SYSTEM_PROMPT,
                    content=_multimodal_content(prompt, candidates),
                    response_format={"type": "json_object"},
                ),
                stage="generate_invest_evidence_block",
                context={
                    "question": question,
                    "evidence_block_ids": evidence_ids,
                },
            )
            interpretation = _normalize_crop_interpretation(
                payload,
                candidates=evidence_ids,
                projection_query=projection_query,
            )
            error = ""
        except Exception as exc:
            interpretation = {
                "projection_query": projection_query,
                "items": [
                    {
                        "evidence_block_id": block.id,
                        "relevant": False,
                        "semantic_projection": None,
                        "answer": None,
                        "support": None,
                        "note": f"Evidence inspection failed: {exc}",
                    }
                    for block in candidates
                ],
            }
            error = str(exc)
        inspected = [
            {
                **self._public_evidence_block(block),
                "linked_hyperedge_ids": self.evidence_to_edge_ids.get(block.id, []),
            }
            for block in candidates
        ]
        return {
            "tool": "invest_evidence_block",
            "summary": f"Inspected {len(inspected)} evidence block crop(s).",
            "data": {
                "request": {
                    "evidence_block_ids": evidence_ids,
                    "projection_query": projection_query,
                    "question": question,
                    "linked_hyperedge_ids": _string_list(
                        request.get("linked_hyperedge_ids", [])
                    ),
                    "reason": str(request.get("reason") or "").strip(),
                },
                "inspected_crops": inspected,
                "crop_interpretation": interpretation,
                "analysis": _crop_interpretation_summary(interpretation),
                "error": error,
            },
        }

    def _public_hyperedge(self, edge: Mapping[str, Any]) -> dict[str, Any]:
        edge_id = _edge_id(edge)
        evidence_ids = self.edge_to_evidence_ids.get(edge_id, [])
        return {
            "hyperedge_id": edge_id,
            "type": edge.get("type", ""),
            "description": edge.get("description", ""),
            "pages": _edge_pages(edge),
            "node_ids": _edge_node_ids(edge),
            "nodes": [
                self._public_node(self.node_by_id[node_id])
                for node_id in _edge_node_ids(edge)
                if node_id in self.node_by_id
            ][:10],
            "linked_evidence_block_ids": evidence_ids,
            "linked_evidence_blocks": [
                self._public_evidence_block(self.evidence_by_id[evidence_id])
                for evidence_id in evidence_ids
                if evidence_id in self.evidence_by_id
            ],
            "retrieval_score": edge.get("retrieval_score", edge.get("score", "")),
        }

    def _public_node(self, node: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "node_id": str(node.get("node_id") or node.get("id") or ""),
            "name": node.get("name", ""),
            "entity_type": node.get("entity_type", node.get("type", "")),
            "description": node.get("description", ""),
            "retrieval_score": node.get("retrieval_score", node.get("score", "")),
        }

    def _public_evidence_block(self, block: EvidenceBlock) -> dict[str, Any]:
        return {
            "evidence_block_id": block.id,
            "type": block.type,
            "page": block.page,
            "source": block.source,
            "crop_path": str(_resolve_project_path(block.crop_path)),
            "projection_text": block.text,
            "linked_hyperedge_ids": self.evidence_to_edge_ids.get(block.id, []),
            "linked_node_ids": block.linked_node_ids,
        }


def _apply_observation_to_state(state: dict[str, Any], observation: Mapping[str, Any]) -> None:
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        return
    tool = str(observation.get("tool") or "").strip()
    if tool == "invest_evidence_block":
        state["used_multimodal"] = True
        state["inspected_crops"] = _unique_dicts(
            [*state.get("inspected_crops", []), *data.get("inspected_crops", [])],
            key="evidence_block_id",
        )
    _accumulate_known_ids(state, observation)


def _answer_from_state(
    *,
    question: str,
    state: dict[str, Any],
    model: str,
    graph_path: Path,
    evidence_blocks_path: Path,
    vdb_manifest_path: Path,
    progress_callback: ProgressCallback | None,
) -> dict[str, Any]:
    call_id = f"call_{len(state['tool_calls']) + 1:03d}"
    answer_call = {
        "id": call_id,
        "tool": "answer",
        "arguments": {},
        "reason": "Retrieved knowledge and selected evidence inspections are complete.",
    }
    if not state["tool_calls"] or state["tool_calls"][-1].get("tool") != "answer":
        state["flow"].append("tool:answer")
        state["tool_calls"].append(answer_call)
        state["observations"].append(
            {
                "id": f"obs_{len(state['observations']) + 1:03d}",
                "call_id": call_id,
                "tool": "answer",
                "summary": "Answer generated from fixed HyperGraphRAG context.",
                "data": {
                    "retrieved_hyperedges": state.get("retrieved_hyperedges", []),
                    "retrieved_nodes": state.get("retrieved_nodes", []),
                    "evidence_selection": state.get("evidence_selection", {}),
                    "inspected_evidence_interpretations": _inspected_evidence_interpretations(
                        state
                    ),
                },
            }
        )
    _emit(
        progress_callback,
        node="tool:answer",
        stage="tool_call",
        message="answer 정리 중",
    )
    draft_answer = _synthesize_final_answer(
        question=question,
        state=state,
        model=model,
        answer_mode=state.get("answer_mode", ANSWER_MODE_DEFAULT),
    )
    finalized = _finalize_answer(
        draft_answer=draft_answer,
        state=state,
        answer_mode=state.get("answer_mode", ANSWER_MODE_DEFAULT),
    )
    return _final_result(
        question=question,
        answer=finalized["answer"],
        state=state,
        graph_path=graph_path,
        evidence_blocks_path=evidence_blocks_path,
        vdb_manifest_path=vdb_manifest_path,
        route="fixed_hypergraphrag_answer",
        progress_callback=progress_callback,
        shown_crop_ids=finalized["show_crop_ids"],
    )


def _synthesize_final_answer(
    *,
    question: str,
    state: Mapping[str, Any],
    model: str,
    answer_mode: str,
) -> str:
    if answer_mode == ANSWER_MODE_RQ1:
        system_prompt = RQ1_FINAL_SYNTHESIS_SYSTEM_PROMPT
        instructions = [
            "Return only the direct answer.",
            "If retrieved knowledge and inspected evidence do not support the answer, return exactly: unknown",
        ]
        marker_context: list[str] = []
    else:
        system_prompt = FINAL_SYNTHESIS_SYSTEM_PROMPT
        instructions = [
            "Write a concise answer grounded in the retrieved HyperGraphRAG knowledge.",
            "Use inspected native evidence findings first when they are available.",
            (
                "When relevant inspected crop evidence supports the answer, introduce "
                "the visual/statistical/table/formula source, put its exact "
                "[SHOW_CROP:<evidence_block_id>] marker on its own line, then explain "
                "the visible detail and inference."
            ),
            "If the retrieved knowledge is insufficient, say what source path was missing.",
        ]
        marker_context = [
            "",
            "---Available inline crop markers for UI rendering---",
            _build_inline_crop_marker_context(state),
        ]
    prompt = "\n".join(
        [
            "---Question---",
            question,
            "",
            "---Retrieved HyperGraphRAG knowledge---",
            _build_retrieved_knowledge_context(state),
            "",
            "---Evidence selector result---",
            _json_preview(state.get("evidence_selection", {})),
            "",
            "---Query-conditioned inspected evidence semantic projections---",
            _json_preview(_inspected_evidence_interpretations(state)),
            *marker_context,
            "",
            "---Instructions---",
            *instructions,
        ]
    )
    return call_llm_text(
        _llm_request(model=model, system_prompt=system_prompt, content=prompt),
        stage="generate_final_synthesis",
        context={"question": question},
    ).strip()


def _build_inline_crop_marker_context(state: Mapping[str, Any]) -> str:
    interpretations = _inspected_evidence_interpretations(state)
    rows: list[list[Any]] = [
        ["evidence_block_id", "marker", "relevant", "answer", "support"]
    ]
    for item in interpretations:
        evidence_id = str(item.get("evidence_block_id") or "").strip()
        if not evidence_id:
            continue
        rows.append(
            [
                evidence_id,
                f"[SHOW_CROP:{evidence_id}]",
                bool(item.get("relevant")),
                _compact_inline(item.get("answer"), 160),
                _compact_inline(item.get("support"), 260),
            ]
        )
    if len(rows) == 1:
        return "No inspected crop markers are available."
    return "\n".join(["```csv", _csv_rows(rows), "```"])


def _build_retrieved_knowledge_context(state: Mapping[str, Any]) -> str:
    nodes = [node for node in state.get("retrieved_nodes", []) or [] if isinstance(node, Mapping)]
    hyperedges = [
        edge for edge in state.get("retrieved_hyperedges", []) or [] if isinstance(edge, Mapping)
    ]
    evidence_candidates = [
        item for item in state.get("evidence_candidates", []) or [] if isinstance(item, Mapping)
    ]
    entities_rows: list[list[Any]] = [["id", "entity", "type", "description"]]
    for index, node in enumerate(nodes):
        entities_rows.append(
            [
                index,
                node.get("name", ""),
                node.get("entity_type", node.get("type", "")),
                str(node.get("description", "") or ""),
            ]
        )
    relationships_rows: list[list[Any]] = [["id", "hyperedge", "related_entities"]]
    for index, edge in enumerate(hyperedges):
        related_entities = "|".join(
            str(node.get("name") or node.get("node_id") or "")
            for node in edge.get("nodes", []) or []
            if isinstance(node, Mapping)
        )
        relationships_rows.append(
            [
                index,
                str(edge.get("description", "") or ""),
                related_entities,
            ]
        )
    sources_rows: list[list[Any]] = [
        ["id", "evidence_block_id", "type", "page", "projection_text"]
    ]
    for index, block in enumerate(evidence_candidates):
        sources_rows.append(
            [
                index,
                block.get("evidence_block_id", ""),
                block.get("type", ""),
                block.get("page", ""),
                str(block.get("projection_text", "") or ""),
            ]
        )
    return "\n".join(
        [
            "-----Entities-----",
            "```csv",
            _csv_rows(entities_rows),
            "```",
            "-----Relationships-----",
            "```csv",
            _csv_rows(relationships_rows),
            "```",
            "-----Sources-----",
            "```csv",
            _csv_rows(sources_rows),
            "```",
        ]
    )


def _inspected_evidence_interpretations(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for observation in state.get("observations", []) or []:
        if not isinstance(observation, Mapping) or observation.get("tool") != "invest_evidence_block":
            continue
        data = observation.get("data", {})
        if not isinstance(data, Mapping):
            continue
        request = data.get("request", {})
        if not isinstance(request, Mapping):
            request = {}
        interpretation = data.get("crop_interpretation", {})
        if not isinstance(interpretation, Mapping):
            interpretation = {}
        items = interpretation.get("items", [])
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            items = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            output.append(
                {
                    "evidence_block_id": item.get("evidence_block_id", ""),
                    "projection_query": interpretation.get(
                        "projection_query",
                        request.get("projection_query", ""),
                    ),
                    "semantic_projection": item.get("semantic_projection"),
                    "relevant": bool(item.get("relevant")),
                    "answer": item.get("answer"),
                    "support": item.get("support"),
                    "note": item.get("note", ""),
                    "request": request,
                }
            )
    return output


def _csv_rows(rows: Sequence[Sequence[Any]]) -> str:
    return "\n".join(",".join(_csv_cell(cell) for cell in row) for row in rows)


def _csv_cell(value: Any) -> str:
    text = str(value or "")
    if any(ch in text for ch in [",", '"', "\n"]):
        return '"' + text.replace('"', '""') + '"'
    return text


def _finalize_answer(
    *,
    draft_answer: str,
    state: Mapping[str, Any],
    answer_mode: str,
) -> dict[str, Any]:
    if answer_mode == ANSWER_MODE_RQ1:
        return {"answer": _clean_rq1_answer(draft_answer), "show_crop_ids": []}
    selected_ids = _string_list(
        state.get("evidence_selection", {}).get("inspect_evidence_block_ids", [])
        if isinstance(state.get("evidence_selection", {}), Mapping)
        else []
    )
    answer = str(draft_answer or "").strip()
    return {"answer": answer, "show_crop_ids": selected_ids}


def _final_result(
    *,
    question: str,
    answer: str,
    state: Mapping[str, Any],
    graph_path: Path,
    evidence_blocks_path: Path,
    vdb_manifest_path: Path,
    route: str,
    progress_callback: ProgressCallback | None,
    shown_crop_ids: Sequence[str],
) -> dict[str, Any]:
    _emit(
        progress_callback,
        node="end",
        stage="complete",
        message="Generate complete",
        details=[route],
    )
    flow = [*state.get("flow", []), "end"]
    return {
        "question": question,
        "answer": answer.strip(),
        "route": route,
        "answer_mode": state.get("answer_mode", ANSWER_MODE_DEFAULT),
        "graph_engine": "fixed_hypergraphrag_generate",
        "flow": flow,
        "tool_calls": state.get("tool_calls", []),
        "observations": state.get("observations", []),
        "semantic_queries": [],
        "semantic_query_history": [],
        "known_hyperedge_ids": state.get("known_hyperedge_ids", []),
        "known_node_ids": state.get("known_node_ids", []),
        "known_evidence_block_ids": state.get("known_evidence_block_ids", []),
        "answer_source_selection": {
            "semantic_queries": [],
            "hyperedge_ids": _unique(
                [
                    str(edge.get("hyperedge_id") or edge.get("id") or "").strip()
                    for edge in state.get("retrieved_hyperedges", []) or []
                    if isinstance(edge, Mapping)
                ]
            ),
            "crop_ids": _string_list(
                state.get("evidence_selection", {}).get("inspect_evidence_block_ids", [])
                if isinstance(state.get("evidence_selection", {}), Mapping)
                else []
            ),
            "evidence_selection": state.get("evidence_selection", {}),
            "notes": (
                "Final answer synthesized from fixed HyperGraphRAG retrieval "
                "and selected native evidence inspections."
            ),
        },
        "used_multimodal": bool(state.get("used_multimodal", False)),
        "inspected_crops": state.get("inspected_crops", []),
        "shown_crops": _select_inspected_crops(
            state.get("inspected_crops", []),
            shown_crop_ids,
        ),
        "graph_path": str(graph_path),
        "evidence_blocks_path": str(evidence_blocks_path),
        "vdb_manifest_path": str(vdb_manifest_path),
    }


def _build_crop_prompt(
    *,
    question: str,
    projection_query: str,
    evidence_blocks: Sequence[Mapping[str, Any]],
    linked_hyperedges: Sequence[Mapping[str, Any]],
) -> str:
    return "\n".join(
        [
            "---Question---",
            question,
            "",
            "---Evidence inspection query---",
            projection_query,
            "",
            "---Linked hyperedges---",
            _json_preview(linked_hyperedges),
            "",
            "---Evidence block metadata---",
            _json_preview(evidence_blocks),
            "",
            "---Instructions---",
            "Inspect each attached crop from the evidence inspection query perspective.",
            "Return one JSON item for every evidence block.",
        ]
    )


def _normalize_crop_interpretation(
    payload: Any,
    *,
    candidates: Sequence[str],
    projection_query: str,
) -> dict[str, Any]:
    candidate_ids = _unique(_string_list(candidates))
    raw_items: Any = []
    if isinstance(payload, Mapping):
        raw_items = payload.get("items", [])
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        raw_items = []
    by_id: dict[str, dict[str, Any]] = {}
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            continue
        evidence_id = str(raw.get("evidence_block_id") or raw.get("id") or "").strip()
        if evidence_id not in candidate_ids:
            continue
        relevant = bool(raw.get("relevant"))
        semantic_projection = _nullable_text(
            raw.get("semantic_projection")
            or raw.get("semantic_projection_result")
            or raw.get("projection")
        )
        by_id[evidence_id] = {
            "evidence_block_id": evidence_id,
            "relevant": relevant,
            "semantic_projection": semantic_projection if relevant else None,
            "answer": _nullable_text(raw.get("answer")) if relevant else None,
            "support": _nullable_text(raw.get("support")) if relevant else None,
            "note": str(raw.get("note", "") or "").strip(),
        }
    items: list[dict[str, Any]] = []
    for evidence_id in candidate_ids:
        items.append(
            by_id.get(
                evidence_id,
                {
                    "evidence_block_id": evidence_id,
                    "relevant": False,
                    "semantic_projection": None,
                    "answer": None,
                    "support": None,
                    "note": "No structured evidence interpretation was returned.",
                },
            )
        )
    return {"projection_query": projection_query, "items": items}


def _crop_interpretation_summary(interpretation: Mapping[str, Any]) -> str:
    items = interpretation.get("items", [])
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return "No crop interpretation items were returned."
    relevant = [item for item in items if isinstance(item, Mapping) and item.get("relevant")]
    if not relevant:
        return "No inspected evidence block was relevant to the projection query."
    parts: list[str] = []
    for item in relevant[:4]:
        parts.append(
            _compact_inline(
                (
                    f"{item.get('evidence_block_id', '')}: "
                    f"semantic_projection={item.get('semantic_projection', '')}; "
                    f"answer={item.get('answer', '')}; support={item.get('support', '')}"
                ),
                360,
            )
        )
    return " | ".join(parts)


def _accumulate_known_ids(state: dict[str, Any], observation: Mapping[str, Any]) -> None:
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        return
    hyperedge_ids: list[str] = []
    node_ids: list[str] = []
    evidence_ids: list[str] = []
    for edge in data.get("hyperedges", []) or []:
        if isinstance(edge, Mapping):
            hyperedge_ids.append(str(edge.get("hyperedge_id") or "").strip())
            evidence_ids.extend(_string_list(edge.get("linked_evidence_block_ids", [])))
            for node in edge.get("nodes", []) or []:
                if isinstance(node, Mapping):
                    node_ids.append(str(node.get("node_id") or "").strip())
    for node in data.get("nodes", []) or []:
        if isinstance(node, Mapping):
            node_ids.append(str(node.get("node_id") or "").strip())
    for block in data.get("inspected_crops", []) or []:
        if isinstance(block, Mapping):
            evidence_ids.append(str(block.get("evidence_block_id") or "").strip())
            hyperedge_ids.extend(_string_list(block.get("linked_hyperedge_ids", [])))
    state["known_hyperedge_ids"] = _unique([*state.get("known_hyperedge_ids", []), *hyperedge_ids])[:120]
    state["known_node_ids"] = _unique([*state.get("known_node_ids", []), *node_ids])[:160]
    state["known_evidence_block_ids"] = _unique([*state.get("known_evidence_block_ids", []), *evidence_ids])[:120]


def _tool_call_message(call: Mapping[str, Any]) -> str:
    tool = str(call.get("tool") or "").strip()
    if tool in {"retrieve", "retrieve_hyperedge"}:
        return "hyperedge retrieve 사용 중"
    if tool == "select_evidence":
        return "evidence block 선택 중"
    if tool == "invest_evidence_block":
        return "evidence block 확인 중"
    if tool == "answer":
        return "answer 정리 중"
    return f"{tool or 'tool'} 사용 중"


def _tool_result_message(observation: Mapping[str, Any]) -> str:
    tool = str(observation.get("tool") or "").strip()
    if tool in {"retrieve", "retrieve_hyperedge"}:
        return "hyperedge retrieve 완료"
    if tool == "select_evidence":
        return "evidence block 선택 완료"
    if tool == "invest_evidence_block":
        return "evidence block 확인 완료"
    return f"{tool or 'tool'} 완료"


def _tool_call_progress_details(call: Mapping[str, Any]) -> list[str]:
    arguments = call.get("arguments", {})
    if not isinstance(arguments, Mapping):
        arguments = {}
    details: list[str] = []
    tool = call.get("tool")
    if tool in {"retrieve", "retrieve_hyperedge"}:
        details.append(f"query={_compact_inline(arguments.get('query', ''), 160)}")
        details.append(
            f"top_hyperedges={arguments.get('top_hyperedges', STATIC_RETRIEVE_LIMIT)}"
        )
    elif tool == "select_evidence":
        details.append(
            f"target_query={_compact_inline(arguments.get('target_query', ''), 160)}"
        )
        _append_ids_detail(
            details,
            "candidate_evidence_block_ids",
            arguments.get("candidate_evidence_block_ids"),
        )
    elif tool == "invest_evidence_block":
        _append_ids_detail(
            details,
            "evidence_block_ids",
            arguments.get("evidence_block_ids"),
        )
        details.append(
            f"projection_query={_compact_inline(arguments.get('projection_query', ''), 160)}"
        )
    reason = str(call.get("reason") or "").strip()
    if reason:
        details.append(f"reason={_compact_inline(reason, 180)}")
    return [detail for detail in details if detail]


def _tool_result_progress_details(observation: Mapping[str, Any]) -> list[str]:
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        data = {}
    tool = str(observation.get("tool") or "").strip()
    details = [_compact_inline(str(observation.get("summary") or ""), 220)]
    if tool in {"retrieve", "retrieve_hyperedge"}:
        hyperedges = [
            edge
            for edge in data.get("hyperedges", []) or []
            if isinstance(edge, Mapping)
        ]
        nodes = [node for node in data.get("nodes", []) or [] if isinstance(node, Mapping)]
        details.append(f"retrieved hyperedges={len(hyperedges)}, nodes={len(nodes)}")
        _append_ids_detail(
            details,
            "hyperedge_ids",
            [edge.get("hyperedge_id", "") for edge in hyperedges],
        )
    elif tool == "select_evidence":
        selected_ids = _string_list(data.get("inspect_evidence_block_ids", []))
        details.append(f"selected={len(selected_ids)}")
        _append_ids_detail(details, "evidence_block_ids", selected_ids)
    elif tool == "invest_evidence_block":
        inspected = [
            block
            for block in data.get("inspected_crops", []) or []
            if isinstance(block, Mapping)
        ]
        details.append(f"inspected={len(inspected)}")
        _append_ids_detail(
            details,
            "evidence_block_ids",
            [block.get("evidence_block_id", "") for block in inspected],
        )
    return [detail for detail in details if detail]


def _append_ids_detail(details: list[str], label: str, values: Any) -> None:
    ids = _string_list(values)
    if ids:
        details.append(f"{label}={', '.join(ids[:8])}")


def _normalize_answer_mode(answer_mode: str | None) -> str:
    mode = str(answer_mode or ANSWER_MODE_DEFAULT).strip().lower()
    if mode == ANSWER_MODE_DEFAULT:
        return ANSWER_MODE_DEFAULT
    if mode == ANSWER_MODE_RQ1:
        return ANSWER_MODE_RQ1
    raise ValueError(f"Unsupported answer_mode: {answer_mode}")


def _clean_rq1_answer(answer: str) -> str:
    text = re.sub(r"\[SHOW_CROP:[A-Za-z0-9_-]+\]", "", str(answer or "")).strip()
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1).strip()
    text = re.sub(r"^```[A-Za-z0-9_-]*\s*|\s*```$", "", text).strip()
    text = re.sub(r"^[-*•]\s*", "", text).strip()
    text = re.sub(
        r"^(final answer|answer|direct answer|rq1 answer)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = text.strip("\"'` ")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if lines else "unknown"


def _llm_request(
    *,
    model: str,
    system_prompt: str,
    content: Any,
    response_format: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }
    if response_format is not None:
        request["response_format"] = dict(response_format)
    if supports_temperature_zero(model):
        request["temperature"] = 0
    return request


def _multimodal_content(prompt: str, blocks: Sequence[EvidenceBlock]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for block in blocks:
        content.append(
            {
                "type": "text",
                "text": f"Evidence block [EB:{block.id}] type={block.type} page={block.page}",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(_resolve_project_path(block.crop_path))},
            }
        )
    return content


def _image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_vdb_manifest(
    *,
    graph_path: Path,
    graph: Mapping[str, Any],
    explicit_manifest_path: Path | None,
) -> Path:
    manifest_path = explicit_manifest_path or default_manifest_path(graph_path)
    if usable_vdb_manifest(manifest_path, graph):
        return manifest_path
    raise FileNotFoundError(
        "Generation requires an existing VDB manifest that matches the graph. "
        f"Checked: {manifest_path}"
    )


def _build_edge_to_evidence_ids(
    hyperedges: Sequence[Mapping[str, Any]],
    blocks: Sequence[EvidenceBlock],
) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    for edge in hyperedges:
        edge_id = _edge_id(edge)
        output[edge_id] = _edge_evidence_ids(edge)
    for block in blocks:
        for edge_id in block.linked_hyperedge_ids:
            output.setdefault(str(edge_id), [])
            if block.id not in output[str(edge_id)]:
                output[str(edge_id)].append(block.id)
    return output


def _build_evidence_to_edge_ids(
    hyperedges: Sequence[Mapping[str, Any]],
    blocks: Sequence[EvidenceBlock],
) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    for edge in hyperedges:
        edge_id = _edge_id(edge)
        for evidence_id in _edge_evidence_ids(edge):
            output.setdefault(evidence_id, [])
            if edge_id not in output[evidence_id]:
                output[evidence_id].append(edge_id)
    for block in blocks:
        output.setdefault(block.id, [])
        for edge_id in block.linked_hyperedge_ids:
            if str(edge_id) not in output[block.id]:
                output[block.id].append(str(edge_id))
    return output


def _edge_evidence_ids(edge: Mapping[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in [
        "evidence_id",
        "evidence_block_ids",
        "linked_evidence_block_ids",
        "supporting_evidence_block_ids",
        "visual_evidence_block_ids",
        "selected_evidence_block_ids",
    ]:
        value = edge.get(key)
        if isinstance(value, str) and value.startswith("eb_"):
            ids.append(value)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            ids.extend(str(item) for item in value if str(item).startswith("eb_"))
    return _unique(ids)


def _edge_id(edge: Mapping[str, Any]) -> str:
    return str(edge.get("hyperedge_id") or edge.get("id") or "").strip()


def _edge_node_ids(edge: Mapping[str, Any]) -> list[str]:
    output: list[str] = []
    for node in edge.get("nodes", []) or []:
        if isinstance(node, Mapping):
            node_id = str(node.get("node_id") or node.get("id") or "").strip()
        else:
            node_id = str(node).strip()
        if node_id:
            output.append(node_id)
    return _unique(output)


def _edge_pages(edge: Mapping[str, Any]) -> list[int]:
    pages: list[int] = []
    for item in edge.get("pages", []) or []:
        try:
            pages.append(int(item))
        except (TypeError, ValueError):
            continue
    return _unique(pages)


def _resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return (PROJECT_ROOT / raw).resolve()


def _select_inspected_crops(
    inspected_crops: Sequence[Any],
    selected_ids: Sequence[str],
) -> list[dict[str, Any]]:
    selected = set(_string_list(selected_ids))
    if not selected:
        return []
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for crop in inspected_crops:
        if not isinstance(crop, Mapping):
            continue
        crop_id = str(crop.get("evidence_block_id") or "").strip()
        if crop_id and crop_id in selected and crop_id not in seen:
            seen.add(crop_id)
            output.append(dict(crop))
    return output


def _nullable_text(raw: Any) -> str | None:
    if raw in (None, "", [], {}):
        return None
    return str(raw).strip() or None


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _compact_inline(raw: Any, limit: int) -> str:
    compact = " ".join(str(raw or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Sequence):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _unique(values: Sequence[Any]) -> list[Any]:
    output: list[Any] = []
    seen: set[str] = set()
    for value in values:
        key = str(value)
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(value)
    return output


def _unique_dicts(values: Sequence[Any], *, key: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, Mapping):
            continue
        item_key = str(value.get(key) or "").strip()
        if item_key and item_key not in seen:
            seen.add(item_key)
            output.append(dict(value))
    return output


def _json_preview(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _emit(
    callback: ProgressCallback | None,
    *,
    node: str,
    stage: str,
    message: str,
    details: Sequence[str] | None = None,
) -> None:
    if callback is None:
        return
    event: dict[str, Any] = {"node": node, "stage": stage, "message": message}
    if details:
        event["details"] = list(details)
    callback(event)
