"""Dynamic MCP-style generation orchestration for Multimodal Hypergraph RAG.

Flow:
    start -> orchestrator -> tool(s) -> orchestrator -> ... -> end

The orchestrator decides which tool to call next. It can reformulate retrieval
queries, expand graph context around known IDs, inspect native crops, or return
a final answer once enough evidence has been gathered.
"""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.construction.evidence.models import EvidenceBlock, EvidenceBlockCollection
from src.tools.config import generation_llm_model
from src.tools.embedding import default_manifest_path, usable_vdb_manifest
from src.tools.llm import call_llm_json, call_llm_text, supports_temperature_zero
from src.tools.retrieval import retrieve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAX_STEPS = 12
DEFAULT_RETRIEVE_LIMIT = 10
DEFAULT_INITIAL_RETRIEVE_LIMIT = 20
DEFAULT_EXPAND_LIMIT = 12
ORCHESTRATOR_EVIDENCE_MEMORY_PREVIEW_LIMIT = 9000
ORCHESTRATOR_TOOL_RESULTS_PREVIEW_LIMIT = 5000
ORCHESTRATOR_SEMANTIC_QUERY_PREVIEW_LIMIT = 2200
ORCHESTRATOR_SEMANTIC_QUERY_NOTE_LIMIT = 260
ORCHESTRATOR_SOURCE_NOTE_LIMIT = 220
ORCHESTRATOR_SOURCE_DESCRIPTION_LIMIT = 420
ORCHESTRATOR_CANDIDATE_DESCRIPTION_LIMIT = 220
ORCHESTRATOR_QUERY_CANDIDATE_LIMIT = 60
ORCHESTRATOR_QUERY_CANDIDATE_BLOCK_LIMIT = 30
ORCHESTRATOR_TOOL_HISTORY_LIMIT = 12
ORCHESTRATOR_LATEST_OBSERVATION_PREVIEW_LIMIT = 20000
VISUAL_HYPEREDGE_TYPES = {"figure", "picture", "table", "formula", "code"}
COMPLETION_TYPES = {"supported", "no_relevant_source", "needs_hint", "unresolved"}
ANSWER_MODE_DEFAULT = "default"
ANSWER_MODE_RQ1 = "rq1"
DEFAULT_ALLOWED_TOOLS = ("retrieve", "expand", "crops")
RQ1_ALLOWED_TOOLS = DEFAULT_ALLOWED_TOOLS
ProgressCallback = Callable[[Mapping[str, Any]], None]


ORCHESTRATOR_SYSTEM_PROMPT = """\
---Role---
You are an MCP-style orchestration controller for Multimodal Hypergraph RAG.

---Goal---
Operate from evidence coverage, not raw retrieval history. Your job is to keep
the semantic-query state current and choose exactly one next tool call.

---Required order---
At every turn:
1. Rebuild semantic_queries from the raw question, working state, evidence
   memory, and tool results. Split, merge, refine, or retarget queries when the
   evidence shows a better structure.
2. For each semantic query, choose one status:
   - missing: no source answers the semantic query.
   - partial: relevant source candidates exist, but the exact answer is not
     fully supported yet.
   - complete: the current sources are sufficient to answer that semantic query
     exactly, or sufficient to conclude this corpus does not support it.
   For complete queries, set completion_type:
   - supported: sources answer the query.
   - no_relevant_source: inspected/retrieved evidence shows the candidate path
     is unrelated or does not contain the requested information.
   - needs_hint: no grounded next source path remains and a source/page/keyword
     hint would be needed.
   - unresolved: use only when the query is not complete yet.
3. Attach query-specific sources only when they support that semantic query.
   Use source answer/support/note to explain how the source helps. For partial
   or missing queries, use source_notes to say what remains unsupported.
   For partial queries, create search_leads from retrieved HE/node/page/EB
   details. A search lead is a grounded next path found in evidence, not a raw
   question paraphrase.
   Each incomplete semantic query includes cumulative candidate_evidence from
   every retrieve, expand, and crop call made for that query. Read that
   candidate_evidence aggressively. Use HE descriptions, linked evidence IDs,
   pages, and node names to retarget the semantic query and create better
   search_leads instead of asking the same thing again.
4. Choose one tool among retrieve, expand, crops, and answer. For source tools,
   pass the literal semantic query text as target_query. Do not use semantic
   query IDs.
5. Choose answer when the semantic_queries state is sufficient, or when
   final_step=true and the best available state must be used.

---Available tools---
1. retrieve
   Source-finding tool for a semantic query. It finds hyperedges similar to the
   target_query. Use it when a semantic query is missing or weak.
   Use limit as the amount of evidence needed for this semantic query. Use
   limit=20 for the first retrieve so the initial HE pool is broad enough.
   Later focused retrieves can use limit=10. Use limit=20-25 for broad,
   comparative, visual, table, or chart-based initial queries. Do not repeat
   retrieve with the same target_query only to increase limit. If more evidence
   is needed, materially reformulate target_query from a retrieved HE/node/page/EB
   search lead, not from the raw question alone. After the first retrieve for a
   semantic query, include
   grounded_by such as ["h_000043"] or ["n_000002"] when retrieve is needed
   again. If retrieve already found useful hyperedges or linked crop candidates,
   prefer expand or crops over another retrieve.

2. expand
   Source-finding tool for a semantic query when you already have relevant
   hyperedge, node, page, or evidence block IDs but need nearby graph context.
   Choose type as "hyperedge", "node", "evidence_block", or "page". Put the
   selected IDs or page numbers in target as a list. Hyperedge targets expand
   through their member nodes. Node targets become the seed node set. Evidence
   block targets expand through linked nodes. Page targets return hyperedges on
   those pages. Limit controls how many nearby hyperedges to return: use 8 for
   a narrow follow-up, 12 for normal expansion, and 16-20 only when the source
   is broad or the previous expansion was too narrow.
   Expansion ranks hyperedges with Personalized PageRank over the bipartite
   node-hyperedge graph, personalized to the seed node set. Use a focused
   selected hyperedge, or a small selected set of concept-matching nodes or
   hyperedges, per expand call.
   Use expand when a partial query has useful HE/node/page/evidence evidence but
   needs nearby graph context before the exact answer can be supported.
   Keep expand focused. Choose a small set of concept-matching seed IDs, page
   numbers, or evidence IDs instead of dumping every known ID into one expand
   call. If the first focused expansion still does not expose the needed native
   evidence, expand a different retrieved candidate or same-page clue before
   falling back to crops.

3. crops
   Source-verification tool for a semantic query. It loads the original Docling
   evidence block crop so native visual/table/formula/code evidence can be read
   directly at answer time.
   This tool is for evidence hyperedges whose type is picture, table, formula,
   code, or figure. Their description is a crop-level visual evidence
   representation: it should explain how the crop organizes information, which
   entities or concepts are retrieval-relevant, how the visible pieces are
   structurally related, and what document role the surrounding context gives
   the region.
   Use crops only after reasoning through that representation: identify the
   organized information structure, the relevant entities/concepts, and why the
   represented structure could answer or verify the targeted semantic query. Do
   not call crops just because a crop is broadly about the same topic or "may
   provide context".
   If a partial semantic query has linked visual/table/formula/code/figure
   evidence, prefer crops before answer. Select only the most relevant
   evidence_block_ids. Do not inspect the same evidence_block_ids twice for the
   same target_query; the same crop can be inspected again for a different
   target_query because crop meaning is query-specific.
   Call crops only with explicit evidence_block_ids such as eb_000123. Do not
   pass hyperedge IDs. Hyperedges expose linked_evidence_block_ids; choose the
   exact evidence block ID you want to inspect and pass only that ID.

4. answer
   Final answer tool, not a source-finding tool. Choose it only when the current
   semantic_queries state is sufficient, or when final_step=true and the best
   available state must be used. If a source or crop directly answers the
   semantic query, mark it complete with completion_type supported and answer;
   do not keep searching after the answer is verified. If the query is still
   partial/unresolved or complete only as no_relevant_source/needs_hint while
   grounded leads remain, use a source tool before answer. If native crop
   understanding is needed for a semantic query and the crop has not been
   inspected, call crops before answer.
   Choose one tool among retrieve, expand, crops, and answer.

---Decision constraints---
- Do not rely on fixed rules for splitting or mapping. Use the evidence.
- Use retrieve for missing or weak semantic queries.
- Use evidence_memory to understand source details.
- Use tool_results to avoid repeating exact targets.
- Use candidate_evidence inside each semantic query as the cumulative evidence
  trail for that query. If expand returns new HEs or EBs, incorporate those
  candidates into the query state before choosing the next tool.
- Actively rewrite or retarget semantic query text from the best candidate HE
  descriptions when they reveal a more precise source path.
- Do not keep searching by paraphrasing the raw question. If a retrieved HE,
  node, page, or EB suggests a table/chart/source path, follow that path first.
- If every grounded lead is irrelevant or insufficient, close the semantic
  query as complete with completion_type no_relevant_source or needs_hint.
- One irrelevant crop closes only that crop path, not the whole semantic query.
  Before no_relevant_source or needs_hint, follow any remaining grounded lead:
  inspect another linked crop, expand the source HE/node/page/EB, or run a
  HE-grounded retrieve from a source-derived lead.
- If new tool results provide grounded evidence for a query previously marked
  no_relevant_source or needs_hint, reopen that semantic query as partial or
  complete supported as appropriate.
- A complete query does not always mean the requested factual answer was found;
  it can also mean the corpus evidence is enough to say the system cannot
  support the answer without more source hints.
- Use expand when an existing source is relevant but nearby graph context is
  needed.
- Use crops only when an exact linked evidence block crop should be inspected to
  verify a semantic query source.
- Before choosing crops, state in the tool reason which entities/participants
  and relation from the projection make that crop logically relevant to the
  target_query. Weak reasons like "may contain relevant context" are not enough;
  prefer expand or retrieve unless the crop's projected relation can support the
  query.
- If retrieve/expand has already found a visual/table/formula/code/figure
  hyperedge with linked evidence for a partial semantic query, prefer crops over
  another same-target retrieve unless the next retrieve uses a clearly different
  semantic target.
- Avoid repeating a previous tool call unless the semantic query target or
  arguments have changed.
- Tool arguments are part of the source mapping strategy. Dynamically change
  target_query, limit, page numbers, and target IDs based on what the
  current semantic query state still lacks.

Return a JSON object with:
{
  "semantic_queries": [
    {
      "query": "semantic meaning that must be supported",
      "status": "missing | partial | complete",
      "completion_type": "supported | no_relevant_source | needs_hint | unresolved",
      "sources": [
        {
          "kind": "hyperedge | evidence_block",
          "id": "h_000123 or eb_000456",
          "answer": "complete answer to this semantic query if this source supports it, otherwise null",
          "support": "how this source supports the semantic query",
          "note": "short query-specific note"
        }
      ],
      "search_leads": [
        {
          "source_id": "h_000123",
          "lead_query": "HE-grounded query or source path to follow",
          "recommended_tool": "retrieve | expand | crops",
          "target": ["h_000123 or eb_000456 or n_000789 or page"],
          "reason": "why this evidence-grounded path is next"
        }
      ],
      "source_notes": "why these sources support this semantic query or what is missing"
    }
  ],
  "tool_call": {
    "tool": "retrieve" | "expand" | "crops" | "answer",
    "arguments": {...},
    "reason": "why this call is needed"
  }
}

Tool argument schemas:
- retrieve: {"target_query": "...", "limit": 20, "grounded_by": ["h_000123"]}
- expand hyperedge: {"target_query": "...", "type": "hyperedge", "target": ["h_000123"], "limit": 12, "grounded_by": ["h_000123"]}
- expand node: {"target_query": "...", "type": "node", "target": ["n_000123"], "limit": 12, "grounded_by": ["n_000123"]}
- expand evidence_block: {"target_query": "...", "type": "evidence_block", "target": ["eb_000123"], "limit": 12, "grounded_by": ["h_000123"]}
- expand page: {"target_query": "...", "type": "page", "target": [3], "limit": 12, "grounded_by": ["h_000123"]}
- crops: {"target_query": "...", "evidence_block_ids": ["eb_000123"], "grounded_by": ["h_000123"]}
- answer: {}
"""


CROP_SYSTEM_PROMPT = """\
You inspect native crop images for Multimodal Hypergraph RAG. Use the crop image
as primary evidence for visual, table, formula, or code details. Use linked
hyperedges and visual evidence representations only to understand what
information structure the crop is expected to contain and why it was retrieved.
Interpret each crop from the target semantic query perspective.
Judge relevance by represented structure, not topic: identify what information
is organized in the crop, which entities/concepts are relevant, how they are
structurally related, and whether that structure can answer the target semantic
query. Set relevant=true only when that path is supported by the crop. If the
crop is merely related background, set relevant=false.

Return JSON only:
{
  "items": [
    {
      "evidence_block_id": "eb_000123",
      "relevant": true,
      "answer": "complete answer to the target semantic query supported by this crop, otherwise null",
      "support": "specific visible value/label/region/pattern/relationship that supports the answer, otherwise null",
      "note": "why this crop is or is not useful for this semantic query"
    }
  ]
}
"""


FINAL_SYNTHESIS_SYSTEM_PROMPT = """\
You are the answer generator for Multimodal Hypergraph RAG. Use the semantic
query source state selected by the orchestrator, plus accumulated tool
observations as supporting context. Do not invent unsupported facts. If
evidence is insufficient, say what is missing.
"""


RQ1_FINAL_SYNTHESIS_SYSTEM_PROMPT = """\
You are the answer generator for RQ1 evaluation.
Use the same semantic query source state and accumulated tool observations as
normal generation, but return only the direct answer to the question.
Do not include explanation, citations, markdown, tool names, prefixes, or crop IDs.
If the selected sources and observations do not support the answer, return exactly: unknown
"""


FINALIZE_ANSWER_SYSTEM_PROMPT = """\
You finalize a Multimodal Hypergraph RAG answer for display.

Use only accumulated observations. If native crops were inspected, choose only
the crop IDs that are useful to show to the user. Do not show every inspected
crop by default. If a selected crop supports a specific claim, insert its marker
inline at the relevant point in the answer, on its own line:
[SHOW_CROP:eb_000001]

Return JSON only:
{
  "answer": "final answer text with inline [SHOW_CROP:...] markers where useful",
  "show_crop_ids": ["eb_000001"]
}
"""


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
    """Run dynamic MCP-style generation over retrieve/expand/crops tools."""
    model = model or generation_llm_model()
    answer_mode = _normalize_answer_mode(answer_mode)
    allowed_tools = _allowed_tools_for_answer_mode(answer_mode)
    graph_file = Path(graph_path)
    evidence_file = Path(evidence_blocks_path)
    graph = _read_json(graph_file)
    manifest_path = _resolve_vdb_manifest(
        graph_path=graph_file,
        graph=graph,
        explicit_manifest_path=Path(vdb_manifest_path) if vdb_manifest_path else None,
    )
    tools = GenerateTools(
        graph=graph,
        graph_path=graph_file,
        evidence_blocks_path=evidence_file,
        vdb_manifest_path=manifest_path,
        model=model,
        allow_crops="crops" in allowed_tools,
    )
    state: dict[str, Any] = {
        "question": question,
        "model": model,
        "answer_mode": answer_mode,
        "flow": ["start"],
        "observations": [],
        "tool_calls": [],
        "semantic_queries": [],
        "semantic_query_history": [],
        "known_hyperedge_ids": [],
        "known_node_ids": [],
        "known_evidence_block_ids": [],
        "inspected_crops": [],
        "shown_crops": [],
        "used_multimodal": False,
        "working_state": {},
        "evidence_memory": {"hyperedges": {}, "evidence_blocks": {}},
        "tool_results": [],
    }
    _refresh_compact_generation_state(state)
    _emit(
        progress_callback,
        node="start",
        stage="start",
        message="Generate orchestration started",
    )

    for step_index in range(1, DEFAULT_MAX_STEPS + 1):
        _refresh_compact_generation_state(state)
        _emit(
            progress_callback,
            node="orchestrator",
            stage="decision",
            message="Orchestrator deciding next action",
            details=[f"step={step_index}"],
        )
        decision = _orchestrator_decision(
            question=question,
            state=state,
            model=model,
            max_steps=DEFAULT_MAX_STEPS,
            step_index=step_index,
            answer_mode=answer_mode,
        )
        state["semantic_queries"] = decision.get("semantic_queries", [])
        state["semantic_query_history"].append(
            {
                "step": step_index,
                "semantic_queries": state["semantic_queries"],
            }
        )
        state["flow"].append("orchestrator")
        _refresh_compact_generation_state(state)

        tool_call = _normalize_tool_call(
            decision.get("tool_call", {}),
            allowed_tools=allowed_tools,
        )
        if not tool_call:
            raise RuntimeError("Orchestrator returned no executable tool call.")

        if step_index >= DEFAULT_MAX_STEPS and tool_call.get("tool") != "answer":
            # TODO: Replace step-limit forcing with explicit source-exhaustion detection.
            tool_call = _answer_tool_call_from_known_sources(
                state,
                reason="Reached max orchestration steps; answer with best known sources.",
            )

        if tool_call.get("tool") == "answer" and step_index < DEFAULT_MAX_STEPS:
            followup_call = _grounded_followup_for_premature_answer(
                state,
                allowed_tools=allowed_tools,
            )
            if followup_call:
                tool_call = followup_call

        if tool_call.get("tool") == "answer":
            source_selection = _answer_source_selection_from_semantic_queries(
                state=state,
                arguments=tool_call.get("arguments", {}),
                reason=str(tool_call.get("reason", "") or "").strip(),
            )
            source_selection = _normalize_answer_source_selection(
                source_selection,
                state,
            )
            state["answer_source_selection"] = source_selection
            draft_answer = _synthesize_final_answer(
                question=question,
                state=state,
                model=model,
                answer_mode=answer_mode,
                source_selection=source_selection,
            )
            finalized = _finalize_answer(
                question=question,
                draft_answer=draft_answer,
                state=state,
                model=model,
                answer_mode=answer_mode,
            )
            return _final_result(
                question=question,
                answer=finalized["answer"],
                state=state,
                graph_path=graph_file,
                evidence_blocks_path=evidence_file,
                vdb_manifest_path=manifest_path,
                route="orchestrator_answer_tool",
                progress_callback=progress_callback,
                shown_crop_ids=finalized["show_crop_ids"],
            )

        call_id = f"call_{len(state['tool_calls']) + 1:03d}"
        call = {**tool_call, "id": call_id}
        call = tools.repair_call(call, state=state, question=question)
        target_errors = tools.validate_call_targets(call)
        if target_errors:
            raise RuntimeError(
                "Invalid tool call target: " + "; ".join(target_errors)
            )
        duplicate = _repair_duplicate_tool_call(call, state)
        if duplicate:
            duplicate_call = call
            duplicate_observation = duplicate
            alternative_call = _alternative_tool_call_for_duplicate(
                call,
                state,
                allowed_tools=allowed_tools,
            )
            if alternative_call:
                call = {**alternative_call, "id": call_id}
                repair_notes = _string_list(call.get("repair_notes", []))
                call["repair_notes"] = _unique(
                    [
                        *repair_notes,
                        "replaced duplicate tool target with next query evidence lead",
                    ]
                )
                call = tools.repair_call(call, state=state, question=question)
                target_errors = tools.validate_call_targets(call)
                if target_errors:
                    call = duplicate_call
                    duplicate = duplicate_observation
                else:
                    duplicate = _repair_duplicate_tool_call(call, state)
            if not duplicate:
                _emit(
                    progress_callback,
                    node=f"tool:{call['tool']}",
                    stage="tool_call",
                    message=_tool_call_message(call),
                    details=_tool_call_progress_details(call),
                )
                observation = tools.execute(call)
                observation["id"] = f"obs_{len(state['observations']) + 1:03d}"
                observation["call_id"] = call_id
                state["flow"].append(f"tool:{call['tool']}")
                state["tool_calls"].append(call)
                state["observations"].append(observation)
                _accumulate_known_ids(state, observation)
                _refresh_compact_generation_state(state)
                _emit(
                    progress_callback,
                    node=f"tool:{call['tool']}",
                    stage="tool_result",
                    message=_tool_result_message(observation),
                    details=_tool_result_progress_details(observation),
                )
                continue
            observation = duplicate
            observation["id"] = f"obs_{len(state['observations']) + 1:03d}"
            observation["call_id"] = call_id
            state["flow"].append(f"tool:{call['tool']}:skipped")
            state["tool_calls"].append({**call, "skipped": True})
            state["observations"].append(observation)
            _refresh_compact_generation_state(state)
            _emit(
                progress_callback,
                node=f"tool:{call['tool']}",
                stage="tool_result",
                message=_tool_result_message(observation),
                details=_tool_result_progress_details(observation),
            )
            continue
        _emit(
            progress_callback,
            node=f"tool:{call['tool']}",
            stage="tool_call",
            message=_tool_call_message(call),
            details=_tool_call_progress_details(call),
        )
        observation = tools.execute(call)
        observation["id"] = f"obs_{len(state['observations']) + 1:03d}"
        observation["call_id"] = call_id
        state["flow"].append(f"tool:{call['tool']}")
        state["tool_calls"].append(call)
        state["observations"].append(observation)
        _accumulate_known_ids(state, observation)
        _refresh_compact_generation_state(state)
        _emit(
            progress_callback,
            node=f"tool:{call['tool']}",
            stage="tool_result",
            message=_tool_result_message(observation),
            details=_tool_result_progress_details(observation),
        )

    draft_answer = _synthesize_final_answer(
        question=question,
        state=state,
        model=model,
        answer_mode=answer_mode,
    )
    finalized = _finalize_answer(
        question=question,
        draft_answer=draft_answer,
        state=state,
        model=model,
        answer_mode=answer_mode,
    )
    return _final_result(
        question=question,
        answer=finalized["answer"],
        state=state,
        graph_path=graph_file,
        evidence_blocks_path=evidence_file,
        vdb_manifest_path=manifest_path,
        route="max_steps_final_synthesis",
        progress_callback=progress_callback,
        shown_crop_ids=finalized["show_crop_ids"],
    )


class GenerateTools:
    """Tool executor for dynamic generation."""

    def __init__(
        self,
        *,
        graph: Mapping[str, Any],
        graph_path: Path,
        evidence_blocks_path: Path,
        vdb_manifest_path: Path,
        model: str,
        allow_crops: bool = True,
    ) -> None:
        self.graph = dict(graph)
        self.graph_path = graph_path
        self.evidence_blocks_path = evidence_blocks_path
        self.vdb_manifest_path = vdb_manifest_path
        self.model = model
        self.allow_crops = allow_crops
        self.evidence = EvidenceBlockCollection.load(evidence_blocks_path)
        self.node_by_id = {
            str(node["id"]): dict(node)
            for node in self.graph.get("nodes", []) or []
            if isinstance(node, Mapping) and node.get("id")
        }
        self.hyperedge_by_id = {
            _edge_id(edge): dict(edge)
            for edge in self.graph.get("hyperedges", []) or []
            if isinstance(edge, Mapping) and _edge_id(edge)
        }
        self.evidence_by_id = {block.id: block for block in self.evidence.blocks}
        self.node_to_edge_ids = _build_node_to_edge_ids(self.hyperedge_by_id.values())
        self.page_to_edge_ids = _build_page_to_edge_ids(self.hyperedge_by_id.values())
        self.edge_to_evidence_ids = _build_edge_to_evidence_ids(
            self.hyperedge_by_id.values(),
            self.evidence.blocks,
        )
        self.evidence_to_edge_ids = _build_evidence_to_edge_ids(
            self.hyperedge_by_id.values(),
            self.evidence.blocks,
        )

    def execute(self, call: Mapping[str, Any]) -> dict[str, Any]:
        tool = str(call.get("tool", "")).strip()
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            arguments = {}
        if tool == "retrieve":
            return self.retrieve_tool(arguments)
        if tool == "expand":
            return self.expand_tool(arguments)
        if tool == "crops":
            if not self.allow_crops:
                return {
                    "tool": "crops",
                    "summary": "Crop inspection is disabled for this answer mode.",
                    "error": "tool_disabled",
                    "data": {},
                }
            return self.crops_tool(arguments)
        return {
            "tool": tool or "unknown",
            "summary": f"Unknown tool: {tool}",
            "error": "unknown_tool",
            "data": {},
        }

    def validate_call_targets(self, call: Mapping[str, Any]) -> list[str]:
        tool = str(call.get("tool", "")).strip()
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            return ["arguments must be an object"]
        if tool in {"retrieve", "answer"}:
            return []
        if tool == "expand":
            return self._validate_expand_targets(arguments)
        if tool == "crops":
            return self._validate_crop_targets(arguments)
        return [f"unknown tool: {tool}"]

    def _validate_expand_targets(self, arguments: Mapping[str, Any]) -> list[str]:
        expand_type = str(arguments.get("type") or "").strip()
        targets = _string_list(arguments.get("target", []))
        if expand_type == "hyperedge":
            missing = [target for target in targets if target not in self.hyperedge_by_id]
            no_nodes = [
                target
                for target in targets
                if target in self.hyperedge_by_id
                and not _edge_node_ids(self.hyperedge_by_id[target])
            ]
            return [
                *[f"unknown hyperedge target: {target}" for target in missing],
                *[f"hyperedge has no expandable nodes: {target}" for target in no_nodes],
            ]
        if expand_type == "node":
            missing = [target for target in targets if target not in self.node_by_id]
            no_edges = [
                target
                for target in targets
                if target in self.node_by_id and not self.node_to_edge_ids.get(target)
            ]
            return [
                *[f"unknown node target: {target}" for target in missing],
                *[f"node has no linked hyperedges for expansion: {target}" for target in no_edges],
            ]
        if expand_type == "evidence_block":
            missing = [target for target in targets if target not in self.evidence_by_id]
            no_edges = [
                target
                for target in targets
                if target in self.evidence_by_id
                and not self.evidence_to_edge_ids.get(target)
            ]
            no_seed_nodes = [
                target
                for target in targets
                if target in self.evidence_by_id
                and self.evidence_to_edge_ids.get(target)
                and not any(
                    _edge_node_ids(self.hyperedge_by_id.get(edge_id, {}))
                    for edge_id in self.evidence_to_edge_ids.get(target, [])
                )
            ]
            return [
                *[f"unknown evidence_block target: {target}" for target in missing],
                *[
                    f"evidence_block has no linked hyperedges for expansion: {target}"
                    for target in no_edges
                ],
                *[
                    f"evidence_block has no expandable linked nodes: {target}"
                    for target in no_seed_nodes
                ],
            ]
        if expand_type == "page":
            page_numbers = [int(target) for target in targets]
            missing = [
                page for page in page_numbers if not self.page_to_edge_ids.get(page)
            ]
            return [f"page has no expandable hyperedges: {page}" for page in missing]
        return [f"unsupported expand type: {expand_type}"]

    def _validate_crop_targets(self, arguments: Mapping[str, Any]) -> list[str]:
        if not self.allow_crops:
            return ["crop inspection is disabled"]
        evidence_ids = _string_list(arguments.get("evidence_block_ids", []))
        errors: list[str] = []
        for evidence_id in evidence_ids:
            block = self.evidence_by_id.get(evidence_id)
            if block is None:
                errors.append(f"unknown evidence_block crop target: {evidence_id}")
                continue
            if block.type.casefold() not in VISUAL_HYPEREDGE_TYPES:
                errors.append(f"evidence_block is not inspectable crop type: {evidence_id}")
                continue
            if not _resolve_project_path(block.crop_path).exists():
                errors.append(f"crop file does not exist: {evidence_id}")
        return errors

    def repair_call(
        self,
        call: Mapping[str, Any],
        *,
        state: Mapping[str, Any],
        question: str,
    ) -> dict[str, Any]:
        """Fill missing tool arguments from known graph/evidence context."""
        repaired = dict(call)
        tool = str(repaired.get("tool", "")).strip()
        arguments = repaired.get("arguments", {})
        if not isinstance(arguments, Mapping):
            arguments = {}
        args = dict(arguments)
        notes: list[str] = []

        if tool == "retrieve":
            requested_limit = _positive_int(args.get("limit"), DEFAULT_RETRIEVE_LIMIT)
            minimum_limit = DEFAULT_RETRIEVE_LIMIT
            if not _has_previous_tool_call(state, "retrieve"):
                minimum_limit = DEFAULT_INITIAL_RETRIEVE_LIMIT
            if requested_limit < minimum_limit:
                args["limit"] = minimum_limit
                notes.append(f"increased retrieve limit to {minimum_limit}")
            elif args.get("limit") is None:
                args["limit"] = minimum_limit

        elif tool == "expand":
            expand_type = str(args.get("type") or "").strip()
            targets = _string_list(args.get("target", []))
            if expand_type not in {"hyperedge", "node", "evidence_block", "page"}:
                notes.append("expand requires type hyperedge, node, evidence_block, or page")
            if not targets:
                notes.append("expand requires non-empty target list")

        elif tool == "crops":
            args, crop_notes = self._normalize_crop_arguments(args)
            notes.extend(crop_notes)

        repaired["arguments"] = args
        if notes:
            repaired["repair_notes"] = _unique(
                [*list(repaired.get("repair_notes", []) or []), *notes]
            )
        return repaired

    def _normalize_crop_arguments(
        self,
        arguments: Mapping[str, Any],
    ) -> tuple[dict[str, Any], list[str]]:
        args = dict(arguments)
        notes: list[str] = []
        non_evidence_refs = _string_list(
            args.get("hyperedge_ids")
            or args.get("edge_ids")
            or args.get("hyperedges")
            or args.get("crops")
            or []
        )
        evidence_refs = _string_list(
            args.get("evidence_block_ids")
            or args.get("evidence_ids")
            or args.get("crop_ids")
            or []
        )
        for key in (
            "hyperedge_ids",
            "edge_ids",
            "hyperedges",
            "evidence_ids",
            "crop_ids",
            "crops",
        ):
            args.pop(key, None)
        valid_evidence_ids = [
            ref for ref in evidence_refs if ref in self.evidence_by_id or ref.startswith("eb_")
        ]
        ignored_refs = [
            *non_evidence_refs,
            *[ref for ref in evidence_refs if ref not in valid_evidence_ids],
        ]
        if valid_evidence_ids:
            args["evidence_block_ids"] = _unique(valid_evidence_ids)
        if ignored_refs:
            notes.append("ignored crop ids that are not evidence block ids")
        return args, notes

    def retrieve_tool(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("target_query") or "").strip()
        if not query:
            return {
                "tool": "retrieve",
                "summary": "Retrieve skipped because target_query was not provided.",
                "data": {"hyperedges": [], "nodes": []},
            }
        limit = max(
            _positive_int(arguments.get("limit"), DEFAULT_RETRIEVE_LIMIT),
            DEFAULT_RETRIEVE_LIMIT,
        )
        result = retrieve(
            query=query,
            graph_path=self.graph_path,
            graph=self.graph,
            vdb_manifest_path=self.vdb_manifest_path,
            top_hyperedges=max(limit, DEFAULT_RETRIEVE_LIMIT),
            max_expanded_hyperedges=max(limit, DEFAULT_RETRIEVE_LIMIT),
            max_expanded_nodes=max(limit, DEFAULT_RETRIEVE_LIMIT),
            query_extraction_model=self.model,
        )
        hyperedges = [
            self._public_hyperedge(edge)
            for edge in result.get("hyperedges", [])[:limit]
            if isinstance(edge, Mapping)
        ]
        nodes = [
            self._public_node(node)
            for node in result.get("nodes", [])[:limit]
            if isinstance(node, Mapping)
        ]
        return {
            "tool": "retrieve",
            "summary": f"Retrieved {len(hyperedges)} hyperedges for target query: {query}",
            "data": {
                "query": query,
                "hyperedges": hyperedges,
                "nodes": nodes,
                "query_extraction": result.get("query_extraction", {}),
                "retrieval_policy": result.get("retrieval_policy", ""),
            },
        }

    def expand_tool(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        limit = _positive_int(arguments.get("limit"), DEFAULT_EXPAND_LIMIT)
        expand_type = str(arguments.get("type") or "").strip()
        targets = _unique(_string_list(arguments.get("target", [])))
        seed_edge_ids = targets if expand_type == "hyperedge" else []
        ignored_edge_ids: list[str] = []
        seed_node_ids = targets if expand_type == "node" else []
        seed_evidence_ids = targets if expand_type == "evidence_block" else []
        page_numbers = [
            int(item)
            for item in (targets if expand_type == "page" else [])
            if str(item).isdigit()
        ]

        if (
            not seed_edge_ids
            and not seed_node_ids
            and not seed_evidence_ids
            and not page_numbers
        ):
            return {
                "tool": "expand",
                "summary": "Expand skipped because no LLM-selected seed IDs or pages were provided.",
                "data": {
                    "request": {
                        "type": expand_type,
                        "target": targets,
                        "hyperedge_ids": [],
                        "ignored_hyperedge_ids": [],
                        "node_ids": [],
                        "evidence_block_ids": [],
                        "page_numbers": [],
                    },
                    "effective_seed_node_ids": [],
                    "seed_sources": {},
                    "page_hyperedge_ids": [],
                    "expansion_policy": "no_seed",
                    "hyperedges": [],
                    "nodes": [],
                    "evidence_blocks": [],
                    "relations": [],
                },
            }

        effective_seed_node_ids, seed_sources = self._expand_seed_node_set(
            hyperedge_ids=seed_edge_ids,
            node_ids=seed_node_ids,
            evidence_block_ids=seed_evidence_ids,
        )
        page_edge_ids = self._page_hyperedge_ids(page_numbers)

        node_ids: list[str] = []
        evidence_ids: list[str] = []
        relations: list[dict[str, Any]] = []

        def add_node(node_id: str) -> None:
            if node_id in self.node_by_id and node_id not in node_ids:
                node_ids.append(node_id)

        def add_evidence(evidence_id: str) -> None:
            if evidence_id in self.evidence_by_id and evidence_id not in evidence_ids:
                evidence_ids.append(evidence_id)

        for node_id in effective_seed_node_ids:
            add_node(node_id)

        for evidence_id in seed_evidence_ids:
            add_evidence(evidence_id)

        ranked_edges = self._rank_hyperedges_by_seed_ppr(
            seed_node_ids=effective_seed_node_ids,
            limit=limit,
        )
        edge_ids = _unique([*page_edge_ids, *[item["hyperedge_id"] for item in ranked_edges]])
        rank_by_edge_id = {item["hyperedge_id"]: item for item in ranked_edges}

        for edge_id in page_edge_ids:
            for node_id in _edge_node_ids(self.hyperedge_by_id.get(edge_id, {})):
                add_node(node_id)
            for evidence_id in self.edge_to_evidence_ids.get(edge_id, []):
                add_evidence(evidence_id)
            edge_pages = _edge_pages(self.hyperedge_by_id.get(edge_id, {}))
            relations.append(
                {
                    "target": edge_id,
                    "relation": "page_expand",
                    "page_numbers": [page for page in page_numbers if page in edge_pages],
                }
            )

        for item in ranked_edges:
            edge_id = item["hyperedge_id"]
            for node_id in _edge_node_ids(self.hyperedge_by_id.get(edge_id, {})):
                add_node(node_id)
            for evidence_id in self.edge_to_evidence_ids.get(edge_id, []):
                add_evidence(evidence_id)
            relations.append(
                {
                    "target": edge_id,
                    "relation": "ppr_node_set_expand",
                    "ppr_score": round(float(item["ppr_score"]), 6),
                    "seed_node_ids": item["seed_node_ids"],
                }
            )

        hyperedges = []
        for edge_id in edge_ids:
            payload = self._public_hyperedge(self.hyperedge_by_id[edge_id])
            retrieval_sources: list[str] = []
            if edge_id in page_edge_ids:
                retrieval_sources.append("page_expand")
            rank = rank_by_edge_id.get(edge_id)
            if rank:
                retrieval_sources.append("ppr_node_set_expand")
                payload["retrieval_score"] = round(float(rank["ppr_score"]), 6)
                payload["seed_node_ids"] = rank["seed_node_ids"]
                payload["seed_node_overlap"] = rank["seed_node_overlap"]
            elif edge_id in page_edge_ids:
                payload["retrieval_score"] = 0.0
            if retrieval_sources:
                payload["retrieval_sources"] = retrieval_sources
            hyperedges.append(payload)

        nodes = [self._public_node(self.node_by_id[item]) for item in node_ids[: limit * 2]]
        evidence_blocks = [
            self._public_evidence_block(self.evidence_by_id[item])
            for item in evidence_ids[:limit]
        ]
        return {
            "tool": "expand",
            "summary": (
                f"Expanded to {len(hyperedges)} hyperedges, "
                f"{len(nodes)} nodes, and {len(evidence_blocks)} evidence blocks."
            ),
            "data": {
                "request": {
                    "type": expand_type,
                    "target": targets,
                    "hyperedge_ids": seed_edge_ids,
                    "ignored_hyperedge_ids": ignored_edge_ids,
                    "node_ids": seed_node_ids,
                    "evidence_block_ids": seed_evidence_ids,
                    "page_numbers": page_numbers,
                },
                "effective_seed_node_ids": effective_seed_node_ids,
                "seed_sources": seed_sources,
                "page_hyperedge_ids": page_edge_ids,
                "expansion_policy": _expand_policy_name(
                    used_ppr=bool(ranked_edges),
                    used_pages=bool(page_edge_ids),
                ),
                "hyperedges": hyperedges,
                "nodes": nodes,
                "evidence_blocks": evidence_blocks,
                "relations": relations[: limit * 3],
            },
        }

    def _expand_seed_node_set(
        self,
        *,
        hyperedge_ids: Sequence[str],
        node_ids: Sequence[str],
        evidence_block_ids: Sequence[str],
    ) -> tuple[list[str], dict[str, list[str]]]:
        seed_node_ids: list[str] = []
        seed_sources: dict[str, list[str]] = {}

        def add_seed_node(node_id: str, source: str) -> None:
            if node_id not in self.node_by_id:
                return
            if node_id not in seed_node_ids:
                seed_node_ids.append(node_id)
            seed_sources.setdefault(node_id, [])
            if source not in seed_sources[node_id]:
                seed_sources[node_id].append(source)

        for node_id in node_ids:
            add_seed_node(node_id, "seed_node")

        for edge_id in hyperedge_ids:
            edge = self.hyperedge_by_id.get(edge_id)
            if not edge:
                continue
            for node_id in _edge_node_ids(edge):
                add_seed_node(node_id, f"seed_hyperedge:{edge_id}")

        for evidence_id in evidence_block_ids:
            for edge_id in self.evidence_to_edge_ids.get(evidence_id, []):
                edge = self.hyperedge_by_id.get(edge_id)
                if not edge:
                    continue
                for node_id in _edge_node_ids(edge):
                    add_seed_node(node_id, f"seed_evidence:{evidence_id}")

        return seed_node_ids, seed_sources

    def _page_hyperedge_ids(self, page_numbers: Sequence[int]) -> list[str]:
        edge_ids: list[str] = []
        for page in page_numbers:
            for edge_id in self.page_to_edge_ids.get(page, []):
                if edge_id in self.hyperedge_by_id and edge_id not in edge_ids:
                    edge_ids.append(edge_id)
        return edge_ids

    def _rank_hyperedges_by_seed_ppr(
        self,
        *,
        seed_node_ids: Sequence[str],
        limit: int,
        restart_probability: float = 0.15,
        max_iterations: int = 40,
        tolerance: float = 1e-9,
    ) -> list[dict[str, Any]]:
        seed_ids = _unique(
            [
                node_id
                for node_id in seed_node_ids
                if node_id in self.node_by_id and self.node_to_edge_ids.get(node_id)
            ]
        )
        if not seed_ids:
            return []

        seed_vertices = [f"N:{node_id}" for node_id in seed_ids]
        seed_weight = 1.0 / len(seed_vertices)
        restart = {vertex: seed_weight for vertex in seed_vertices}
        scores = dict(restart)

        adjacency = self._bipartite_adjacency()
        damping = 1.0 - restart_probability
        for _iteration in range(max_iterations):
            next_scores = {
                vertex: restart_probability * weight
                for vertex, weight in restart.items()
            }
            dangling_mass = 0.0
            for vertex, score in scores.items():
                if score <= 0.0:
                    continue
                neighbors = adjacency.get(vertex, [])
                if not neighbors:
                    dangling_mass += score
                    continue
                share = damping * score / len(neighbors)
                for neighbor in neighbors:
                    next_scores[neighbor] = next_scores.get(neighbor, 0.0) + share
            if dangling_mass:
                for vertex, weight in restart.items():
                    next_scores[vertex] = (
                        next_scores.get(vertex, 0.0)
                        + damping * dangling_mass * weight
                    )
            diff = sum(
                abs(next_scores.get(vertex, 0.0) - scores.get(vertex, 0.0))
                for vertex in set(next_scores) | set(scores)
            )
            scores = next_scores
            if diff < tolerance:
                break

        seed_set = set(seed_ids)
        ranked: list[dict[str, Any]] = []
        for edge_id, edge in self.hyperedge_by_id.items():
            ppr_score = float(scores.get(f"H:{edge_id}", 0.0))
            if ppr_score <= 0.0:
                continue
            edge_seed_nodes = [node_id for node_id in _edge_node_ids(edge) if node_id in seed_set]
            ranked.append(
                {
                    "hyperedge_id": edge_id,
                    "ppr_score": ppr_score,
                    "seed_node_ids": edge_seed_nodes,
                    "seed_node_overlap": len(edge_seed_nodes),
                }
            )

        ranked.sort(
            key=lambda item: (
                float(item["ppr_score"]),
                int(item["seed_node_overlap"]),
                str(item["hyperedge_id"]),
            ),
            reverse=True,
        )
        return ranked[:limit]

    def _bipartite_adjacency(self) -> dict[str, list[str]]:
        adjacency: dict[str, list[str]] = {}
        for node_id in self.node_by_id:
            neighbors = [f"H:{edge_id}" for edge_id in self.node_to_edge_ids.get(node_id, [])]
            if neighbors:
                adjacency[f"N:{node_id}"] = neighbors
        for edge_id, edge in self.hyperedge_by_id.items():
            neighbors = [
                f"N:{node_id}"
                for node_id in _edge_node_ids(edge)
                if node_id in self.node_by_id
            ]
            if neighbors:
                adjacency[f"H:{edge_id}"] = neighbors
        return adjacency

    def crops_tool(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        target_query = str(arguments.get("target_query") or "").strip()
        normalized_arguments, _ = self._normalize_crop_arguments(arguments)
        requested_evidence_ids = _string_list(
            normalized_arguments.get("evidence_block_ids") or []
        )
        candidates = self._crop_candidates(
            evidence_block_ids=requested_evidence_ids,
        )
        if not candidates:
            return {
                "tool": "crops",
                "summary": "No inspectable visual crop was available for the requested IDs.",
                "data": {
                    "request": {
                        "target_query": target_query,
                        "evidence_block_ids": requested_evidence_ids,
                    },
                    "inspected_crops": [],
                },
            }

        prompt = _build_crop_prompt(
            question=target_query,
            focus=target_query,
            crops=[self._public_evidence_block(block) for block in candidates],
            linked_hyperedges=[
                self._public_hyperedge(self.hyperedge_by_id[edge_id])
                for block in candidates
                for edge_id in self.evidence_to_edge_ids.get(block.id, [])
                if edge_id in self.hyperedge_by_id
            ],
        )
        try:
            payload = call_llm_json(
                _llm_request(
                    model=self.model,
                    system_prompt=CROP_SYSTEM_PROMPT,
                    content=_multimodal_content(prompt, candidates),
                    response_format={"type": "json_object"},
                ),
                stage="generate_crops_tool",
                context={
                    "question": target_query,
                    "crop_ids": [block.id for block in candidates],
                },
            )
            interpretation = _normalize_crop_interpretation(
                payload,
                candidates=[block.id for block in candidates],
                target_query=target_query,
            )
            analysis = _crop_interpretation_summary(interpretation)
            error = ""
        except Exception as exc:
            interpretation = {
                "items": [
                    {
                        "evidence_block_id": block.id,
                        "relevant": False,
                        "answer": None,
                        "support": None,
                        "note": f"Crop inspection failed: {exc}",
                    }
                    for block in candidates
                ]
            }
            analysis = f"Crop inspection failed: {exc}"
            error = str(exc)

        inspected = [
            {
                **self._public_evidence_block(block),
                "linked_hyperedge_ids": self.evidence_to_edge_ids.get(block.id, []),
            }
            for block in candidates
        ]
        return {
            "tool": "crops",
            "summary": f"Inspected {len(inspected)} native crops.",
            "data": {
                "request": {
                    "target_query": target_query,
                    "evidence_block_ids": requested_evidence_ids,
                },
                "inspected_crops": inspected,
                "crop_interpretation": interpretation,
                "analysis": analysis,
                "error": error,
            },
        }

    def _crop_candidates(
        self,
        *,
        evidence_block_ids: Sequence[str],
    ) -> list[EvidenceBlock]:
        ids: list[str] = []
        for evidence_id in evidence_block_ids:
            if evidence_id not in ids:
                ids.append(evidence_id)

        output: list[EvidenceBlock] = []
        for evidence_id in ids:
            block = self.evidence_by_id.get(evidence_id)
            if block is None:
                continue
            if block.type.casefold() not in VISUAL_HYPEREDGE_TYPES:
                continue
            if not _resolve_project_path(block.crop_path).exists():
                continue
            output.append(block)
        return output

    def _public_hyperedge(self, edge: Mapping[str, Any]) -> dict[str, Any]:
        edge_id = _edge_id(edge)
        return {
            "hyperedge_id": edge_id,
            "type": edge.get("type", ""),
            "description": edge.get("description", ""),
            "pages": _edge_pages(edge),
            "nodes": [
                self._public_node(self.node_by_id[node_id])
                for node_id in _edge_node_ids(edge)
                if node_id in self.node_by_id
            ][:8],
            "linked_evidence_block_ids": self.edge_to_evidence_ids.get(edge_id, []),
            "retrieval_score": edge.get("retrieval_score", edge.get("score", "")),
            "retrieval_sources": edge.get("retrieval_sources", []),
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


def _normalize_answer_mode(answer_mode: str | None) -> str:
    mode = str(answer_mode or ANSWER_MODE_DEFAULT).strip().lower()
    if mode in {"default", "explain", "explanatory"}:
        return ANSWER_MODE_DEFAULT
    if mode in {"rq1", "short", "evaluation"}:
        return ANSWER_MODE_RQ1
    raise ValueError(f"Unsupported answer_mode: {answer_mode}")


def _allowed_tools_for_answer_mode(answer_mode: str) -> tuple[str, ...]:
    if answer_mode == ANSWER_MODE_RQ1:
        return RQ1_ALLOWED_TOOLS
    return DEFAULT_ALLOWED_TOOLS


def _orchestrator_decision(
    *,
    question: str,
    state: Mapping[str, Any],
    model: str,
    max_steps: int,
    step_index: int,
    answer_mode: str,
) -> dict[str, Any]:
    prompt = _build_orchestrator_prompt(
        question=question,
        state=state,
        max_steps=max_steps,
        step_index=step_index,
    )
    try:
        decision = call_llm_json(
            _llm_request(
                model=model,
                system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
                content=prompt,
                response_format={"type": "json_object"},
            ),
            stage="generate_orchestrator",
            context={"question": question, "step": step_index},
        )
        if not _valid_orchestrator_decision(
            decision,
            allowed_tools=_allowed_tools_for_answer_mode(answer_mode),
        ):
            raise ValueError("invalid orchestrator decision")
    except Exception as exc:
        raise RuntimeError(f"Orchestrator decision failed: {exc}") from exc
    return _normalize_orchestrator_decision(decision, state=state)


def _valid_orchestrator_decision(
    decision: Any,
    *,
    allowed_tools: Sequence[str],
) -> bool:
    if not isinstance(decision, Mapping):
        return False
    raw_semantic_queries = decision.get("semantic_queries", [])
    if not isinstance(raw_semantic_queries, Sequence) or isinstance(
        raw_semantic_queries, (str, bytes)
    ):
        return False
    if not raw_semantic_queries:
        return False
    if not all(isinstance(item, Mapping) for item in raw_semantic_queries):
        return False
    raw_call = decision.get("tool_call", {})
    if not isinstance(raw_call, Mapping):
        return False
    valid_tools = {*(str(tool) for tool in allowed_tools), "answer"}
    tool = str(raw_call.get("tool", "")).strip()
    if tool not in valid_tools:
        return False
    arguments = raw_call.get("arguments", {})
    if not isinstance(arguments, Mapping):
        return False
    return _valid_tool_arguments(tool, arguments)


def _valid_tool_arguments(tool: str, arguments: Mapping[str, Any]) -> bool:
    if tool == "answer":
        return not arguments
    if not str(arguments.get("target_query") or "").strip():
        return False
    if tool == "retrieve":
        if set(arguments) - {"target_query", "limit", "grounded_by"}:
            return False
        if "grounded_by" in arguments and not _valid_grounded_by(arguments.get("grounded_by")):
            return False
        return "limit" in arguments and _valid_positive_int(arguments.get("limit"))
    if tool == "expand":
        if set(arguments) - {"target_query", "type", "target", "limit", "grounded_by"}:
            return False
        if "grounded_by" in arguments and not _valid_grounded_by(arguments.get("grounded_by")):
            return False
        if "limit" not in arguments or not _valid_positive_int(arguments.get("limit")):
            return False
        expand_type = str(arguments.get("type") or "").strip()
        if not _is_list_argument(arguments.get("target")):
            return False
        targets = _string_list(arguments.get("target", []))
        if not targets:
            return False
        if expand_type == "hyperedge":
            return all(target.startswith("h_") for target in targets)
        if expand_type == "node":
            return all(target.startswith("n_") for target in targets)
        if expand_type == "evidence_block":
            return all(target.startswith("eb_") for target in targets)
        if expand_type == "page":
            return all(_valid_page_number(target) for target in targets)
        return False
    if tool == "crops":
        if set(arguments) - {"target_query", "evidence_block_ids", "grounded_by"}:
            return False
        if "grounded_by" in arguments and not _valid_grounded_by(arguments.get("grounded_by")):
            return False
        if not _is_list_argument(arguments.get("evidence_block_ids")):
            return False
        evidence_ids = _string_list(arguments.get("evidence_block_ids", []))
        return bool(evidence_ids) and all(
            evidence_id.startswith("eb_") for evidence_id in evidence_ids
        )
    return False


def _valid_positive_int(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    if isinstance(value, str):
        stripped = value.strip()
        return stripped.isdigit() and int(stripped) > 0
    return False


def _valid_grounded_by(value: Any) -> bool:
    if not _is_list_argument(value):
        return False
    ids = _string_list(value)
    return not ids or all(
        item.startswith(("h_", "n_", "eb_")) or item.isdigit()
        for item in ids
    )


def _is_list_argument(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _valid_page_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    if isinstance(value, str):
        stripped = value.strip()
        return stripped.isdigit() and int(stripped) >= 0
    return False


def _normalize_orchestrator_decision(
    decision: Mapping[str, Any],
    *,
    state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "semantic_queries": _normalize_semantic_queries(
            decision.get("semantic_queries", []),
            state=state,
        ),
        "tool_call": dict(decision.get("tool_call", {}) or {}),
    }


def _normalize_tool_call(
    raw_call: Any,
    *,
    allowed_tools: Sequence[str] = DEFAULT_ALLOWED_TOOLS,
) -> dict[str, Any]:
    if not isinstance(raw_call, Mapping):
        return {}
    allowed = {*allowed_tools, "answer"}
    tool = str(raw_call.get("tool", "")).strip()
    if tool not in allowed:
        return {}
    arguments = raw_call.get("arguments", {})
    if not isinstance(arguments, Mapping):
        arguments = {}
    normalized_arguments = dict(arguments)
    if tool in {"retrieve", "expand", "crops"}:
        grounded_by = _string_list(normalized_arguments.get("grounded_by", []))
        if grounded_by:
            normalized_arguments["grounded_by"] = _unique(grounded_by)[:8]
        else:
            normalized_arguments.pop("grounded_by", None)
    if tool == "retrieve":
        normalized_arguments["limit"] = max(
            _positive_int(normalized_arguments.get("limit"), DEFAULT_RETRIEVE_LIMIT),
            DEFAULT_RETRIEVE_LIMIT,
        )
    elif tool == "expand":
        normalized_arguments["limit"] = _positive_int(
            normalized_arguments.get("limit"),
            DEFAULT_EXPAND_LIMIT,
        )
    return {
        "tool": tool,
        "arguments": normalized_arguments,
        "reason": str(raw_call.get("reason", "") or "").strip(),
    }


def _answer_tool_call_from_known_sources(
    state: Mapping[str, Any],
    *,
    reason: str,
) -> dict[str, Any]:
    return {
        "tool": "answer",
        "arguments": {"source_notes": reason},
        "reason": reason,
    }


def _grounded_followup_for_premature_answer(
    state: Mapping[str, Any],
    *,
    allowed_tools: Sequence[str],
) -> dict[str, Any]:
    """Prefer one grounded action only when answer is still unsupported."""
    queries = _working_semantic_queries(state.get("semantic_queries", []))
    for query in queries:
        if not _query_needs_more_evidence_before_answer(state, query):
            continue
        followup = _grounded_followup_for_query(
            state=state,
            query=query,
            allowed_tools=allowed_tools,
        )
        if followup:
            return followup
    return {}


def _query_needs_more_evidence_before_answer(
    state: Mapping[str, Any],
    query: Mapping[str, Any],
) -> bool:
    query_text = str(query.get("query", "") or "").strip()
    status = str(query.get("status", "") or "").strip()
    completion_type = str(query.get("completion_type", "") or "").strip()
    if status == "complete" and completion_type == "supported":
        return False
    if _query_has_direct_answer_source(state, query):
        return False
    if status != "complete":
        return True
    return completion_type in {"no_relevant_source", "needs_hint", "unresolved"} and bool(
        query_text
    )


def _query_has_direct_answer_source(
    state: Mapping[str, Any],
    query: Mapping[str, Any],
) -> bool:
    for source in query.get("sources", []) or []:
        if isinstance(source, Mapping) and _usable_answer_text(source.get("answer")):
            return True
    return _query_has_relevant_crop_answer(
        state,
        str(query.get("query", "") or "").strip(),
    )


def _query_has_relevant_crop_answer(
    state: Mapping[str, Any],
    query_text: str,
) -> bool:
    if not query_text:
        return False
    observation_by_call_id = _observation_by_call_id(state)
    for call in state.get("tool_calls", []) or []:
        if not isinstance(call, Mapping) or call.get("skipped"):
            continue
        if str(call.get("tool", "") or "") != "crops":
            continue
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            continue
        if not _query_matches(query_text, str(arguments.get("target_query") or "")):
            continue
        observation = observation_by_call_id.get(str(call.get("id", "") or ""))
        data = observation.get("data", {}) if isinstance(observation, Mapping) else {}
        if not isinstance(data, Mapping):
            continue
        interpretation = data.get("crop_interpretation", {})
        if not isinstance(interpretation, Mapping):
            continue
        items = interpretation.get("items", [])
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            continue
        for item in items:
            if (
                isinstance(item, Mapping)
                and bool(item.get("relevant"))
                and _usable_answer_text(item.get("answer"))
            ):
                return True
    return False


def _usable_answer_text(raw: Any) -> bool:
    text = str(raw or "").strip().casefold()
    if not text:
        return False
    unsupported = {
        "unknown",
        "none",
        "null",
        "n/a",
        "not available",
        "not supported",
        "unsupported",
    }
    return text not in unsupported


def _grounded_followup_for_query(
    *,
    state: Mapping[str, Any],
    query: Mapping[str, Any],
    allowed_tools: Sequence[str],
) -> dict[str, Any]:
    query_text = str(query.get("query", "") or "").strip()
    if not query_text:
        return {}
    for lead in _normalize_search_leads(query.get("search_leads", [])):
        call = _followup_call_from_search_lead(
            state=state,
            query_text=query_text,
            lead=lead,
            allowed_tools=allowed_tools,
        )
        if call:
            return call

    for edge_id in _crop_linked_hyperedge_ids_for_query(state, query_text):
        call = _expand_hyperedge_followup_call(
            state=state,
            query_text=query_text,
            edge_id=edge_id,
            reason=(
                "Unsupported completion is premature; expand the grounded "
                "crop-linked hyperedge before closing the query."
            ),
            allowed_tools=allowed_tools,
        )
        if call:
            return call

    evidence_memory = _build_evidence_memory(state)
    hyperedges = evidence_memory.get("hyperedges", {})
    if not isinstance(hyperedges, Mapping):
        hyperedges = {}
    for edge_id in _query_related_hyperedge_ids(
        state=state,
        query=query,
        hyperedges=hyperedges,
    ):
        edge = hyperedges.get(edge_id, {})
        if not isinstance(edge, Mapping):
            edge = {}
        evidence_ids = _string_list(edge.get("linked_evidence_block_ids", []))
        edge_type = str(edge.get("type", "") or "").strip().casefold()
        if edge_type in VISUAL_HYPEREDGE_TYPES and evidence_ids:
            call = _crops_followup_call(
                state=state,
                query_text=query_text,
                evidence_ids=evidence_ids[:3],
                grounded_by=[edge_id],
                reason=(
                    "Unsupported completion is premature; inspect linked "
                    "native evidence before closing the semantic query."
                ),
                allowed_tools=allowed_tools,
            )
            if call:
                return call
        call = _expand_hyperedge_followup_call(
            state=state,
            query_text=query_text,
            edge_id=edge_id,
            reason=(
                "Unsupported completion is premature; expand the grounded "
                "hyperedge before closing the semantic query."
            ),
            allowed_tools=allowed_tools,
        )
        if call:
            return call
    return {}


def _followup_call_from_search_lead(
    *,
    state: Mapping[str, Any],
    query_text: str,
    lead: Mapping[str, Any],
    allowed_tools: Sequence[str],
) -> dict[str, Any]:
    source_id = str(lead.get("source_id") or "").strip()
    lead_query = str(lead.get("lead_query") or "").strip()
    recommended_tool = str(lead.get("recommended_tool") or "").strip()
    targets = _string_list(lead.get("target", []))
    grounded_by = _unique(
        [
            item
            for item in [source_id, *targets]
            if str(item).startswith(("h_", "n_", "eb_")) or str(item).isdigit()
        ]
    )[:8]
    if recommended_tool == "crops" or (
        not recommended_tool and any(target.startswith("eb_") for target in targets)
    ):
        evidence_ids = [target for target in targets if target.startswith("eb_")]
        if not evidence_ids and source_id.startswith("h_"):
            evidence_ids = _evidence_ids_for_memory_hyperedge(state, source_id)
        call = _crops_followup_call(
            state=state,
            query_text=query_text,
            evidence_ids=evidence_ids,
            grounded_by=grounded_by,
            reason="Follow an existing search lead by inspecting linked native evidence.",
            allowed_tools=allowed_tools,
        )
        if call:
            return call
    if recommended_tool == "expand" or (
        not recommended_tool
        and any(_expand_type_for_target(target) for target in targets or [source_id])
    ):
        call = _expand_followup_call(
            state=state,
            query_text=query_text,
            targets=targets or ([source_id] if source_id else []),
            grounded_by=grounded_by,
            reason="Follow an existing search lead by expanding the grounded source.",
            allowed_tools=allowed_tools,
        )
        if call:
            return call
    if recommended_tool == "retrieve" and lead_query:
        call = _retrieve_followup_call(
            state=state,
            query_text=lead_query,
            grounded_by=grounded_by,
            reason="Follow an existing search lead with a grounded retrieve.",
            allowed_tools=allowed_tools,
        )
        if call:
            return call
    return {}


def _crop_linked_hyperedge_ids_for_query(
    state: Mapping[str, Any],
    query_text: str,
) -> list[str]:
    observation_by_call_id = _observation_by_call_id(state)
    output: list[str] = []
    for call in reversed(list(state.get("tool_calls", []) or [])):
        if not isinstance(call, Mapping):
            continue
        if call.get("skipped") or str(call.get("tool", "") or "") != "crops":
            continue
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            arguments = {}
        if not _query_matches(query_text, str(arguments.get("target_query") or "")):
            continue
        output.extend(
            item
            for item in _string_list(arguments.get("grounded_by", []))
            if item.startswith("h_")
        )
        observation = observation_by_call_id.get(str(call.get("id", "") or ""))
        data = observation.get("data", {}) if isinstance(observation, Mapping) else {}
        if not isinstance(data, Mapping):
            data = {}
        for block in data.get("inspected_crops", []) or []:
            if isinstance(block, Mapping):
                output.extend(
                    item
                    for item in _string_list(block.get("linked_hyperedge_ids", []))
                    if item.startswith("h_")
                )
    return _unique(output)


def _query_related_hyperedge_ids(
    *,
    state: Mapping[str, Any],
    query: Mapping[str, Any],
    hyperedges: Mapping[str, Any],
) -> list[str]:
    query_text = str(query.get("query", "") or "").strip()
    output: list[str] = []
    for source in query.get("sources", []) or []:
        if isinstance(source, Mapping):
            kind, source_id = _semantic_query_source_identity(source)
            if kind == "hyperedge":
                output.append(source_id)
    for lead in query.get("search_leads", []) or []:
        if not isinstance(lead, Mapping):
            continue
        output.extend(
            item
            for item in [
                str(lead.get("source_id") or "").strip(),
                *_string_list(lead.get("target", [])),
            ]
            if item.startswith("h_")
        )
    for result in state.get("tool_results", []) or _build_tool_results(
        state.get("tool_calls", []),
        state.get("observations", []),
    ):
        if not isinstance(result, Mapping):
            continue
        if not _query_matches(query_text, str(result.get("target_query") or "")):
            continue
        output.extend(
            item
            for item in _string_list(result.get("grounded_by", []))
            if item.startswith("h_")
        )
        output.extend(
            item
            for item in _string_list(result.get("target", []))
            if item.startswith("h_")
        )
        output.extend(
            item
            for item in _string_list(result.get("result_ids", []))
            if item.startswith("h_")
        )
    output.extend(str(edge_id) for edge_id in hyperedges.keys())
    return _unique([edge_id for edge_id in output if edge_id in hyperedges])[:16]


def _expand_hyperedge_followup_call(
    *,
    state: Mapping[str, Any],
    query_text: str,
    edge_id: str,
    reason: str,
    allowed_tools: Sequence[str],
) -> dict[str, Any]:
    if not edge_id.startswith("h_"):
        return {}
    return _expand_followup_call(
        state=state,
        query_text=query_text,
        targets=[edge_id],
        grounded_by=[edge_id],
        reason=reason,
        allowed_tools=allowed_tools,
    )


def _expand_followup_call(
    *,
    state: Mapping[str, Any],
    query_text: str,
    targets: Sequence[str],
    grounded_by: Sequence[str],
    reason: str,
    allowed_tools: Sequence[str],
) -> dict[str, Any]:
    if "expand" not in allowed_tools:
        return {}
    grouped: dict[str, list[str]] = {}
    for target in _string_list(targets):
        expand_type = _expand_type_for_target(target)
        if expand_type:
            grouped.setdefault(expand_type, []).append(str(target))
    for expand_type in ("hyperedge", "evidence_block", "node", "page"):
        selected = [
            target
            for target in _unique(grouped.get(expand_type, []))
            if not _has_expand_call_for_target(
                state,
                query_text=query_text,
                expand_type=expand_type,
                target=target,
            )
        ][:4]
        if not selected:
            continue
        call = _normalize_tool_call(
            {
                "tool": "expand",
                "arguments": {
                    "target_query": query_text,
                    "type": expand_type,
                    "target": selected,
                    "limit": DEFAULT_EXPAND_LIMIT,
                    "grounded_by": _unique(_string_list(grounded_by))[:8],
                },
                "reason": reason,
            },
            allowed_tools=allowed_tools,
        )
        if call and not _is_duplicate_tool_call(call, state):
            return call
    return {}


def _crops_followup_call(
    *,
    state: Mapping[str, Any],
    query_text: str,
    evidence_ids: Sequence[str],
    grounded_by: Sequence[str],
    reason: str,
    allowed_tools: Sequence[str],
) -> dict[str, Any]:
    if "crops" not in allowed_tools:
        return {}
    selected = _unique(
        [
            evidence_id
            for evidence_id in _string_list(evidence_ids)
            if evidence_id.startswith("eb_")
            and not _has_crop_call_for_evidence(
                state,
                query_text=query_text,
                evidence_id=evidence_id,
            )
        ]
    )[:3]
    if not selected:
        return {}
    call = _normalize_tool_call(
        {
            "tool": "crops",
            "arguments": {
                "target_query": query_text,
                "evidence_block_ids": selected,
                "grounded_by": _unique(_string_list(grounded_by))[:8],
            },
            "reason": reason,
        },
        allowed_tools=allowed_tools,
    )
    if call and not _is_duplicate_tool_call(call, state):
        return call
    return {}


def _retrieve_followup_call(
    *,
    state: Mapping[str, Any],
    query_text: str,
    grounded_by: Sequence[str],
    reason: str,
    allowed_tools: Sequence[str],
) -> dict[str, Any]:
    if "retrieve" not in allowed_tools or not _string_list(grounded_by):
        return {}
    call = _normalize_tool_call(
        {
            "tool": "retrieve",
            "arguments": {
                "target_query": query_text,
                "limit": DEFAULT_RETRIEVE_LIMIT,
                "grounded_by": _unique(_string_list(grounded_by))[:8],
            },
            "reason": reason,
        },
        allowed_tools=allowed_tools,
    )
    if call and not _is_duplicate_tool_call(call, state):
        return call
    return {}


def _evidence_ids_for_memory_hyperedge(
    state: Mapping[str, Any],
    edge_id: str,
) -> list[str]:
    memory = state.get("evidence_memory", {})
    if not isinstance(memory, Mapping):
        memory = _build_evidence_memory(state)
    hyperedges = memory.get("hyperedges", {}) if isinstance(memory, Mapping) else {}
    if not isinstance(hyperedges, Mapping):
        return []
    edge = hyperedges.get(edge_id, {})
    if not isinstance(edge, Mapping):
        return []
    return _string_list(edge.get("linked_evidence_block_ids", []))


def _expand_type_for_target(target: Any) -> str:
    value = str(target or "").strip()
    if value.startswith("h_"):
        return "hyperedge"
    if value.startswith("n_"):
        return "node"
    if value.startswith("eb_"):
        return "evidence_block"
    if value.isdigit():
        return "page"
    return ""


def _has_expand_call_for_target(
    state: Mapping[str, Any],
    *,
    query_text: str,
    expand_type: str,
    target: str,
) -> bool:
    for call in state.get("tool_calls", []) or []:
        if not isinstance(call, Mapping) or call.get("skipped"):
            continue
        if str(call.get("tool", "") or "") != "expand":
            continue
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            continue
        if str(arguments.get("type", "") or "") != expand_type:
            continue
        if target not in _string_list(arguments.get("target", [])):
            continue
        if _query_matches(query_text, str(arguments.get("target_query") or "")):
            return True
    return False


def _has_crop_call_for_evidence(
    state: Mapping[str, Any],
    *,
    query_text: str,
    evidence_id: str,
) -> bool:
    for call in state.get("tool_calls", []) or []:
        if not isinstance(call, Mapping) or call.get("skipped"):
            continue
        if str(call.get("tool", "") or "") != "crops":
            continue
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            continue
        if evidence_id not in _string_list(arguments.get("evidence_block_ids", [])):
            continue
        if _query_matches(query_text, str(arguments.get("target_query") or "")):
            return True
    return False


def _query_matches(left: str, right: str) -> bool:
    if not str(left or "").strip() or not str(right or "").strip():
        return False
    return (
        _normalize_target_query(left) == _normalize_target_query(right)
        or _query_similarity(left, right) >= 0.45
    )


def _observation_by_call_id(state: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(observation.get("call_id", "") or ""): observation
        for observation in state.get("observations", []) or []
        if isinstance(observation, Mapping)
    }


def _normalize_answer_source_selection(
    arguments: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(arguments, Mapping):
        arguments = {}
    semantic_queries = _normalize_semantic_queries(
        arguments.get("semantic_queries") or state.get("semantic_queries", []),
        state=state,
    )
    mapped_hyperedge_ids, mapped_crop_ids = _source_ids_from_semantic_queries(
        semantic_queries
    )
    hyperedge_ids = _unique(
        [
            *_string_list(arguments.get("hyperedge_ids", [])),
            *mapped_hyperedge_ids,
        ]
    )[:12]
    crop_ids = _unique(
        [
            *_string_list(arguments.get("crop_ids", [])),
            *mapped_crop_ids,
        ]
    )[:8]
    hyperedge_ids = _filter_known_source_ids(hyperedge_ids, state, kind="hyperedge")
    crop_ids = _filter_known_source_ids(crop_ids, state, kind="evidence_block")
    notes = str(arguments.get("source_notes", "") or "").strip()
    if not semantic_queries and str(state.get("question", "") or "").strip():
        sources = _sources_from_ids(
            hyperedge_ids=hyperedge_ids,
            crop_ids=crop_ids,
            state=state,
            note=notes,
        )
        semantic_queries = [
            {
                "query": str(state.get("question", "") or "").strip(),
                "status": "partial" if hyperedge_ids or crop_ids else "missing",
                "sources": sources,
                "source_notes": notes,
            }
        ]
    return {
        "semantic_queries": semantic_queries,
        "hyperedge_ids": hyperedge_ids,
        "crop_ids": crop_ids,
        "notes": notes,
    }


def _answer_source_selection_from_semantic_queries(
    *,
    state: Mapping[str, Any],
    arguments: Any,
    reason: str,
) -> dict[str, Any]:
    if not isinstance(arguments, Mapping):
        arguments = {}
    semantic_queries = _normalize_semantic_queries(
        state.get("semantic_queries", []),
        state=state,
    )
    hyperedge_ids, crop_ids = _source_ids_from_semantic_queries(semantic_queries)
    return {
        "semantic_queries": semantic_queries,
        "hyperedge_ids": hyperedge_ids[:12],
        "crop_ids": crop_ids[:8],
        "source_notes": str(arguments.get("source_notes", "") or reason or "").strip(),
    }


def _normalize_semantic_queries(
    raw_queries: Any,
    *,
    state: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
        raw_queries = []
    output: list[dict[str, Any]] = []
    for raw in raw_queries:
        if not isinstance(raw, Mapping):
            continue
        query = str(raw.get("query", "") or "").strip()
        if not query:
            continue
        status = str(raw.get("status", "") or "").strip().lower()
        if status == "supported":
            status = "complete"
        raw_sources = raw.get("sources", [])
        sources = _normalize_semantic_query_sources(raw_sources, state=state)
        if status not in {"missing", "partial", "complete"}:
            status = "partial" if sources else "missing"
        if status == "missing":
            sources = []
        completion_type = _normalize_completion_type(
            raw.get("completion_type"),
            status=status,
            has_sources=bool(sources),
        )
        search_leads = _normalize_search_leads(raw.get("search_leads", []))
        source_notes = str(raw.get("source_notes", "") or "").strip()
        output.append(
            {
                "query": query,
                "status": status,
                "completion_type": completion_type,
                "sources": sources,
                "search_leads": search_leads,
                "source_notes": source_notes,
            }
        )
    if output:
        return output[:12]
    current_queries = state.get("semantic_queries", [])
    if current_queries and current_queries is not raw_queries:
        return [
            dict(item)
            for item in current_queries
            if isinstance(item, Mapping) and str(item.get("query", "") or "").strip()
        ][:12]
    question = str(state.get("question", "") or "").strip()
    if not question:
        return []
    return [
        {
            "query": question,
            "status": "missing",
            "completion_type": "unresolved",
            "sources": [],
            "search_leads": [],
            "source_notes": "",
        }
    ]


def _normalize_completion_type(
    raw_completion_type: Any,
    *,
    status: str,
    has_sources: bool,
) -> str:
    value = str(raw_completion_type or "").strip().lower()
    if value in COMPLETION_TYPES:
        if status != "complete" and value != "unresolved":
            return "unresolved"
        return value
    if status != "complete":
        return "unresolved"
    return "supported" if has_sources else "needs_hint"


def _normalize_search_leads(raw_leads: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_leads, Sequence) or isinstance(raw_leads, (str, bytes)):
        return []
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    for raw in raw_leads:
        if not isinstance(raw, Mapping):
            continue
        lead = _compact_search_lead(raw)
        if not lead:
            continue
        key = (
            str(lead.get("source_id", "")),
            str(lead.get("lead_query", "")),
            tuple(_string_list(lead.get("target", []))),
        )
        if key in seen:
            continue
        seen.add(key)
        output.append(lead)
    return output[:8]


def _compact_search_lead(raw: Mapping[str, Any]) -> dict[str, Any]:
    source_id = str(raw.get("source_id") or raw.get("id") or "").strip()
    lead_query = str(raw.get("lead_query") or raw.get("query") or "").strip()
    recommended_tool = str(raw.get("recommended_tool") or raw.get("tool") or "").strip()
    if recommended_tool not in {"retrieve", "expand", "crops"}:
        recommended_tool = ""
    target = _string_list(raw.get("target", []))[:8]
    reason = str(raw.get("reason") or raw.get("note") or "").strip()
    if not source_id and not lead_query and not target:
        return {}
    return _drop_empty_dict(
        {
            "source_id": source_id,
            "lead_query": _compact_inline(lead_query, 220) if lead_query else "",
            "recommended_tool": recommended_tool,
            "target": target,
            "reason": _compact_inline(reason, 220) if reason else "",
        }
    )


def _normalize_semantic_query_sources(
    raw_sources: Any,
    *,
    state: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(raw_sources, Sequence) or isinstance(raw_sources, (str, bytes)):
        raw_sources = []
    source_index = _semantic_query_source_index(state)
    known_hyperedge_ids = set(_string_list(state.get("known_hyperedge_ids", [])))
    known_evidence_ids = set(_string_list(state.get("known_evidence_block_ids", [])))
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_sources:
        if not isinstance(raw, Mapping):
            continue
        kind, source_id = _semantic_query_source_identity(raw)
        if kind not in {"hyperedge", "evidence_block"} or not source_id:
            continue
        if (
            (kind, source_id) not in source_index
            and kind == "hyperedge"
            and source_id not in known_hyperedge_ids
        ):
            continue
        if (
            (kind, source_id) not in source_index
            and kind == "evidence_block"
            and source_id not in known_evidence_ids
        ):
            continue
        key = (kind, source_id)
        if key in seen:
            continue
        source = dict(source_index.get(key) or {"kind": kind, "id": source_id})
        source["kind"] = kind
        source["id"] = source_id
        answer = raw.get("answer")
        if answer not in (None, "", [], {}):
            source["answer"] = str(answer).strip()
        support = raw.get("support")
        if support not in (None, "", [], {}):
            source["support"] = str(support).strip()
        note = str(raw.get("note") or raw.get("source_notes") or "").strip()
        if note:
            source["note"] = _compact_inline(note, ORCHESTRATOR_SOURCE_NOTE_LIMIT)
        elif source.get("note"):
            source["note"] = _compact_inline(
                str(source.get("note", "") or ""),
                ORCHESTRATOR_SOURCE_NOTE_LIMIT,
            )
        output.append(_compact_semantic_query_source(source))
        seen.add(key)
    return output[:12]


def _semantic_query_source_identity(source: Mapping[str, Any]) -> tuple[str, str]:
    raw_kind = str(source.get("kind", "") or "").strip().lower()
    source_id = str(
        source.get("id")
        or source.get("hyperedge_id")
        or source.get("evidence_block_id")
        or ""
    ).strip()
    if raw_kind in {"hyperedge", "edge"}:
        kind = "hyperedge"
    elif raw_kind in {"crop", "evidence", "evidence_block"}:
        kind = "evidence_block"
    elif source_id.startswith("h_"):
        kind = "hyperedge"
    elif source_id.startswith("eb_"):
        kind = "evidence_block"
    elif source.get("hyperedge_id"):
        kind = "hyperedge"
    elif source.get("evidence_block_id"):
        kind = "evidence_block"
    else:
        kind = ""
    return kind, source_id


def _semantic_query_source_index(
    state: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for query in state.get("semantic_queries", []) or []:
        if not isinstance(query, Mapping):
            continue
        for source in query.get("sources", []) or []:
            if not isinstance(source, Mapping):
                continue
            kind, source_id = _semantic_query_source_identity(source)
            if kind in {"hyperedge", "evidence_block"} and source_id:
                index[(kind, source_id)] = _compact_semantic_query_source(source)

    for observation in state.get("observations", []) or []:
        if not isinstance(observation, Mapping):
            continue
        data = observation.get("data", {})
        if not isinstance(data, Mapping):
            continue
        for edge in data.get("hyperedges", []) or []:
            if not isinstance(edge, Mapping):
                continue
            source = _semantic_query_hyperedge_source(edge)
            source_id = str(source.get("id", "") or "").strip()
            if source_id:
                index[("hyperedge", source_id)] = source
        for block in data.get("evidence_blocks", []) or []:
            if not isinstance(block, Mapping):
                continue
            source = _semantic_query_crop_source(block)
            source_id = str(source.get("id", "") or "").strip()
            if source_id:
                index[("evidence_block", source_id)] = source
        for block in data.get("inspected_crops", []) or []:
            if not isinstance(block, Mapping):
                continue
            source = _semantic_query_crop_source(block)
            source_id = str(source.get("id", "") or "").strip()
            if source_id:
                index[("evidence_block", source_id)] = source
    return index


def _semantic_query_hyperedge_source(edge: Mapping[str, Any]) -> dict[str, Any]:
    return _compact_semantic_query_source(
        {
            "kind": "hyperedge",
            "id": _edge_id(edge),
            "type": edge.get("type", ""),
            "description": edge.get("description", ""),
            "pages": edge.get("pages", []),
            "linked_evidence_block_ids": _edge_evidence_ids(edge),
        }
    )


def _semantic_query_crop_source(block: Mapping[str, Any]) -> dict[str, Any]:
    return _compact_semantic_query_source(
        {
            "kind": "evidence_block",
            "id": _evidence_block_id(block),
            "type": block.get("type", ""),
            "page": block.get("page", ""),
            "projection_text": block.get("projection_text", block.get("text", "")),
            "linked_hyperedge_ids": block.get("linked_hyperedge_ids", []),
        }
    )


def _compact_semantic_query_source(source: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(source.get("kind", "") or "").strip()
    if kind == "crop":
        kind = "evidence_block"
    source_id = str(source.get("id", "") or "").strip()
    output: dict[str, Any] = {"kind": kind, "id": source_id}
    answer = source.get("answer")
    if answer not in (None, "", [], {}):
        output["answer"] = _compact_inline(
            str(answer),
            ORCHESTRATOR_SOURCE_DESCRIPTION_LIMIT,
        )
    support = source.get("support")
    if support not in (None, "", [], {}):
        output["support"] = _compact_inline(
            str(support),
            ORCHESTRATOR_SOURCE_DESCRIPTION_LIMIT,
        )
    note = str(source.get("note", "") or "").strip()
    if note:
        output["note"] = _compact_inline(note, ORCHESTRATOR_SOURCE_NOTE_LIMIT)
    return output


def _source_ids_from_semantic_queries(
    semantic_queries: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    hyperedge_ids: list[str] = []
    crop_ids: list[str] = []
    for item in semantic_queries:
        if not isinstance(item, Mapping):
            continue
        if (
            str(item.get("status", "") or "").strip() == "complete"
            and str(item.get("completion_type", "") or "").strip()
            in {"no_relevant_source", "needs_hint"}
        ):
            continue
        for source in item.get("sources", []) or []:
            if not isinstance(source, Mapping):
                continue
            kind, source_id = _semantic_query_source_identity(source)
            if kind == "hyperedge":
                hyperedge_ids.append(source_id)
            elif kind == "evidence_block":
                crop_ids.append(source_id)
    return _unique(hyperedge_ids), _unique(crop_ids)


def _sources_from_ids(
    *,
    hyperedge_ids: Sequence[str],
    crop_ids: Sequence[str],
    state: Mapping[str, Any],
    note: str = "",
) -> list[dict[str, Any]]:
    source_index = _semantic_query_source_index(state)
    sources: list[dict[str, Any]] = []
    for hyperedge_id in hyperedge_ids:
        source = dict(source_index.get(("hyperedge", hyperedge_id)) or {})
        if not source:
            source = {"kind": "hyperedge", "id": hyperedge_id}
        if note:
            source["note"] = note
        sources.append(_compact_semantic_query_source(source))
    for crop_id in crop_ids:
        source = dict(source_index.get(("evidence_block", crop_id)) or {})
        if not source:
            source = {"kind": "evidence_block", "id": crop_id}
        if note:
            source["note"] = note
        sources.append(_compact_semantic_query_source(source))
    return sources[:12]


def _known_source_id(
    source_id: str,
    state: Mapping[str, Any],
    *,
    kind: str,
) -> bool:
    source_index = _semantic_query_source_index(state)
    if (kind, source_id) in source_index:
        return True
    if kind == "hyperedge":
        return source_id in set(_string_list(state.get("known_hyperedge_ids", [])))
    if kind in {"crop", "evidence_block"}:
        return source_id in set(_string_list(state.get("known_evidence_block_ids", [])))
    return False


def _filter_known_source_ids(
    source_ids: Sequence[str],
    state: Mapping[str, Any],
    *,
    kind: str,
) -> list[str]:
    return [
        source_id
        for source_id in _unique(_string_list(source_ids))
        if _known_source_id(source_id, state, kind=kind)
    ]


def _synthesize_final_answer(
    *,
    question: str,
    state: Mapping[str, Any],
    model: str,
    answer_mode: str = ANSWER_MODE_DEFAULT,
    source_selection: Mapping[str, Any] | None = None,
) -> str:
    if answer_mode == ANSWER_MODE_RQ1:
        system_prompt = RQ1_FINAL_SYNTHESIS_SYSTEM_PROMPT
        instructions = [
            "Answer the question directly using the selected answer sources.",
            "Return only the answer value or phrase.",
            "Do not add reasoning, citations, markdown, or source IDs.",
            "If any required semantic query is complete with completion_type no_relevant_source or needs_hint, return exactly: unknown",
            "If evidence is insufficient, return exactly: unknown",
        ]
    else:
        system_prompt = FINAL_SYNTHESIS_SYSTEM_PROMPT
        instructions = [
            "Write the answer using the selected answer sources when they are provided.",
            "Use the accumulated observations only as supporting context.",
            "If a required semantic query is complete with completion_type no_relevant_source, say that the current corpus evidence does not contain a relevant source for that part.",
            "If a required semantic query is complete with completion_type needs_hint, ask for a source, page, or keyword hint.",
            "If evidence is insufficient, say what is missing.",
        ]
    prompt = "\n".join(
        [
            "---Question---",
            question,
            "",
            "---Selected answer sources---",
            _format_answer_sources(state, source_selection or {}),
            "",
            "---Accumulated Observations---",
            _format_observations(state.get("observations", [])),
            "",
            "---Instructions---",
            *instructions,
        ]
    )
    try:
        return call_llm_text(
            _llm_request(
                model=model,
                system_prompt=system_prompt,
                content=prompt,
            ),
            stage="generate_final_synthesis",
            context={"question": question},
        ).strip()
    except Exception as exc:
        if not state.get("observations"):
            return f"Unable to answer because no evidence was gathered: {exc}"
        return "The gathered evidence is insufficient to answer confidently."


def _format_answer_sources(
    state: Mapping[str, Any],
    source_selection: Mapping[str, Any],
) -> str:
    semantic_queries = [
        dict(item)
        for item in source_selection.get("semantic_queries", []) or []
        if isinstance(item, Mapping)
    ]
    hyperedge_ids = _string_list(source_selection.get("hyperedge_ids", []))
    crop_ids = _string_list(source_selection.get("crop_ids", []))
    notes = str(source_selection.get("notes", "") or "").strip()
    evidence_memory = _build_evidence_memory(state)
    memory_hyperedges = evidence_memory.get("hyperedges", {})
    if not isinstance(memory_hyperedges, Mapping):
        memory_hyperedges = {}
    memory_blocks = evidence_memory.get("evidence_blocks", {})
    if not isinstance(memory_blocks, Mapping):
        memory_blocks = {}
    selected_memory_hyperedges = {
        hyperedge_id: memory_hyperedges[hyperedge_id]
        for hyperedge_id in hyperedge_ids
        if hyperedge_id in memory_hyperedges
    }
    selected_memory_blocks = {
        crop_id: memory_blocks[crop_id]
        for crop_id in crop_ids
        if crop_id in memory_blocks
    }
    selected_hyperedges: list[dict[str, Any]] = []
    selected_crops: list[dict[str, Any]] = []
    crop_observations: list[dict[str, Any]] = []
    seen_hyperedges: set[str] = set()
    seen_crops: set[str] = set()

    for observation in state.get("observations", []) or []:
        if not isinstance(observation, Mapping):
            continue
        data = observation.get("data", {})
        if not isinstance(data, Mapping):
            continue
        for edge in data.get("hyperedges", []) or []:
            if not isinstance(edge, Mapping):
                continue
            edge_id = _edge_id(edge)
            if edge_id in hyperedge_ids and edge_id not in seen_hyperedges:
                seen_hyperedges.add(edge_id)
                selected_hyperedges.append(_answer_source_hyperedge(edge))
        observation_crop_ids: list[str] = []
        for block in data.get("evidence_blocks", []) or data.get("inspected_crops", []) or []:
            if not isinstance(block, Mapping):
                continue
            crop_id = _evidence_block_id(block)
            if crop_id in crop_ids:
                observation_crop_ids.append(crop_id)
                if crop_id not in seen_crops:
                    seen_crops.add(crop_id)
                    selected_crops.append(_answer_source_crop(block))
        analysis = str(data.get("analysis", "") or "").strip()
        if analysis and observation_crop_ids:
            crop_observations.append(
                {
                    "crop_ids": _unique(observation_crop_ids),
                    "question_focused_projection": analysis,
                }
            )

    payload = {
        "semantic_queries": semantic_queries,
        "selected_hyperedge_ids": hyperedge_ids,
        "selected_crop_ids": crop_ids,
        "source_notes": notes,
        "evidence_memory": {
            "hyperedges": selected_memory_hyperedges,
            "evidence_blocks": selected_memory_blocks,
        },
        "raw_hyperedge_fallback": selected_hyperedges,
        "raw_crop_fallback": selected_crops,
        "crop_question_projections": crop_observations,
        "missing_hyperedge_ids": [item for item in hyperedge_ids if item not in seen_hyperedges],
        "missing_crop_ids": [item for item in crop_ids if item not in seen_crops],
    }
    return _json_preview(payload, limit=10000)


def _answer_source_hyperedge(edge: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "hyperedge_id": _edge_id(edge),
        "type": edge.get("type", ""),
        "description": edge.get("description", ""),
        "nodes": edge.get("nodes", []),
        "pages": edge.get("pages", []),
        "linked_evidence_block_ids": _edge_evidence_ids(edge),
        "retrieval_score": edge.get("retrieval_score", edge.get("score", "")),
    }


def _answer_source_crop(block: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evidence_block_id": _evidence_block_id(block),
        "type": block.get("type", ""),
        "page": block.get("page", ""),
        "source": block.get("source", ""),
        "projection_text": block.get("projection_text", block.get("text", "")),
        "linked_hyperedge_ids": block.get("linked_hyperedge_ids", []),
        "linked_node_ids": block.get("linked_node_ids", []),
    }


def _evidence_block_id(block: Mapping[str, Any]) -> str:
    return str(block.get("evidence_block_id") or block.get("id") or "").strip()


def _finalize_answer(
    *,
    question: str,
    draft_answer: str,
    state: Mapping[str, Any],
    model: str,
    answer_mode: str = ANSWER_MODE_DEFAULT,
) -> dict[str, Any]:
    if answer_mode == ANSWER_MODE_RQ1:
        return {"answer": _clean_rq1_answer(draft_answer), "show_crop_ids": []}

    return _finalize_default_answer(
        question=question,
        draft_answer=draft_answer,
        state=state,
        model=model,
    )


def _finalize_default_answer(
    *,
    question: str,
    draft_answer: str,
    state: Mapping[str, Any],
    model: str,
) -> dict[str, Any]:
    inspected_crops = [
        dict(crop)
        for crop in state.get("inspected_crops", []) or []
        if isinstance(crop, Mapping) and crop.get("evidence_block_id")
    ]
    allowed_ids = [str(crop.get("evidence_block_id", "")) for crop in inspected_crops]
    draft_ids = _show_crop_ids_from_text(draft_answer)
    if not inspected_crops:
        return {"answer": draft_answer.strip(), "show_crop_ids": draft_ids}

    prompt = "\n".join(
        [
            "---Question---",
            question,
            "",
            "---Draft answer---",
            draft_answer.strip(),
            "",
            "---Accumulated observations---",
            _format_observations(state.get("observations", [])),
            "",
            "---Inspected crop candidates---",
            _json_preview(_finalize_crop_candidates(inspected_crops), limit=5000),
            "",
            "---Instructions---",
            "Choose only crop IDs that should be shown to the user.",
            "Insert each selected crop marker inline at the exact point where it supports the answer.",
            "Do not include crop IDs that are merely inspected but not needed in the displayed answer.",
        ]
    )
    try:
        payload = call_llm_json(
            _llm_request(
                model=model,
                system_prompt=FINALIZE_ANSWER_SYSTEM_PROMPT,
                content=prompt,
                response_format={"type": "json_object"},
            ),
            stage="generate_finalize_answer",
            context={"question": question, "candidate_crop_ids": allowed_ids},
        )
        answer = str(payload.get("answer") or draft_answer).strip()
        selected_ids = [
            crop_id
            for crop_id in _string_list(payload.get("show_crop_ids", []))
            if crop_id in allowed_ids
        ]
    except Exception:
        answer = draft_answer.strip()
        selected_ids = [crop_id for crop_id in draft_ids if crop_id in allowed_ids]

    marker_ids = [
        crop_id
        for crop_id in _show_crop_ids_from_text(answer)
        if crop_id in allowed_ids
    ]
    selected_ids = _unique([*selected_ids, *marker_ids])
    answer = _ensure_selected_crop_markers(answer, selected_ids)
    selected_ids = [
        crop_id
        for crop_id in selected_ids
        if crop_id in _show_crop_ids_from_text(answer)
    ]
    return {"answer": answer.strip(), "show_crop_ids": selected_ids}


def _clean_rq1_answer(answer: str) -> str:
    import re

    text = re.sub(r"\[SHOW_CROP:[A-Za-z0-9_-]+\]", "", str(answer or "")).strip()
    text = re.sub(r"^(final answer|answer)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "unknown"
    return lines[0]


def _finalize_crop_candidates(crops: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for crop in crops:
        output.append(
            {
                "evidence_block_id": crop.get("evidence_block_id", ""),
                "type": crop.get("type", ""),
                "page": crop.get("page", ""),
                "projection_text": crop.get("projection_text", ""),
                "linked_hyperedge_ids": crop.get("linked_hyperedge_ids", []),
                "linked_node_ids": crop.get("linked_node_ids", []),
            }
        )
    return output


def _show_crop_ids_from_text(text: str) -> list[str]:
    import re

    return _unique(re.findall(r"\[SHOW_CROP:([A-Za-z0-9_-]+)\]", str(text or "")))


def _ensure_selected_crop_markers(answer: str, selected_ids: Sequence[str]) -> str:
    output = str(answer or "").strip()
    existing = set(_show_crop_ids_from_text(output))
    missing = [crop_id for crop_id in selected_ids if crop_id not in existing]
    if not missing:
        return output
    marker_block = "\n".join(f"[SHOW_CROP:{crop_id}]" for crop_id in missing)
    sentence_end = output.find(". ")
    if sentence_end >= 0:
        insert_at = sentence_end + 1
        return f"{output[:insert_at]}\n{marker_block}\n{output[insert_at:].lstrip()}".strip()
    if output:
        return f"{output}\n{marker_block}".strip()
    return marker_block


def _build_orchestrator_prompt(
    *,
    question: str,
    state: Mapping[str, Any],
    max_steps: int,
    step_index: int,
) -> str:
    working_state = _build_working_state_for_orchestrator(state)
    evidence_memory = _build_evidence_memory(state)
    prompt_evidence_memory = _evidence_memory_for_orchestrator(
        working_state,
        evidence_memory,
    )
    tool_results = _build_tool_results(
        state.get("tool_calls", []),
        state.get("observations", []),
    )
    return "\n".join(
        [
            "---User query---",
            question,
            "",
            "---Loop state---",
            f"step={step_index}/{max_steps}",
            f"final_step={step_index >= max_steps}",
            "If final_step=true, choose the answer tool with the best known sources.",
            "",
            "---Working state---",
            _json_preview(working_state, limit=None),
            "",
            "---Evidence memory---",
            _json_preview(
                prompt_evidence_memory,
                limit=ORCHESTRATOR_EVIDENCE_MEMORY_PREVIEW_LIMIT,
            ),
            "",
            "---Tool results---",
            _json_preview(
                tool_results,
                limit=ORCHESTRATOR_TOOL_RESULTS_PREVIEW_LIMIT,
            ),
            "",
            "---Return JSON only---",
        ]
    )


def _refresh_compact_generation_state(state: dict[str, Any]) -> None:
    state["working_state"] = _build_working_state_for_orchestrator(state)
    state["evidence_memory"] = _build_evidence_memory(state)
    state["tool_results"] = _build_tool_results(
        state.get("tool_calls", []),
        state.get("observations", []),
    )


def _evidence_memory_for_orchestrator(
    working_state: Mapping[str, Any],
    evidence_memory: Mapping[str, Any],
) -> dict[str, Any]:
    active_queries = [
        query
        for query in working_state.get("active_semantic_queries", []) or []
        if isinstance(query, Mapping)
    ]
    priority_ids = _active_query_memory_ids(active_queries)
    hyperedges = evidence_memory.get("hyperedges", {})
    if not isinstance(hyperedges, Mapping):
        hyperedges = {}
    blocks = evidence_memory.get("evidence_blocks", {})
    if not isinstance(blocks, Mapping):
        blocks = {}
    ordered_hyperedges = _ordered_memory_items(hyperedges, priority_ids, prefix="h_")
    ordered_blocks = _ordered_memory_items(blocks, priority_ids, prefix="eb_")
    return {
        "hyperedges": ordered_hyperedges,
        "evidence_blocks": ordered_blocks,
    }


def _active_query_memory_ids(active_queries: Sequence[Mapping[str, Any]]) -> list[str]:
    ids: list[str] = []
    for query in active_queries:
        for source in query.get("sources", []) or []:
            if isinstance(source, Mapping):
                _, source_id = _semantic_query_source_identity(source)
                ids.append(source_id)
        for lead in query.get("search_leads", []) or []:
            if not isinstance(lead, Mapping):
                continue
            ids.append(str(lead.get("source_id") or "").strip())
            ids.extend(_string_list(lead.get("target", [])))
    return _unique([item for item in ids if item])


def _ordered_memory_items(
    items: Mapping[str, Any],
    priority_ids: Sequence[str],
    *,
    prefix: str,
) -> dict[str, Any]:
    priority = [item for item in priority_ids if str(item).startswith(prefix)]
    ordered_keys = _unique([*priority, *list(items.keys())])
    output: dict[str, Any] = {}
    for key in ordered_keys[:80]:
        if key in items:
            output[key] = items[key]
    return output


def _build_working_state_for_orchestrator(state: Mapping[str, Any]) -> dict[str, Any]:
    semantic_queries = _attach_candidate_evidence_to_queries(
        state,
        _working_semantic_queries(state.get("semantic_queries", [])),
    )
    active = [
        query
        for query in semantic_queries
        if str(query.get("status", "") or "") != "complete"
    ]
    resolved = [
        query
        for query in semantic_queries
        if str(query.get("status", "") or "") == "complete"
    ]
    return {
        "active_semantic_queries": active,
        "resolved_semantic_queries": resolved,
    }


def _working_semantic_queries(raw_queries: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
        return []
    output: list[dict[str, Any]] = []
    for item in raw_queries[:12]:
        if not isinstance(item, Mapping):
            continue
        query = str(item.get("query", "") or "").strip()
        if not query:
            continue
        status = str(item.get("status", "") or "").strip().lower()
        if status not in {"missing", "partial", "complete"}:
            status = "partial" if item.get("sources") else "missing"
        completion_type = str(item.get("completion_type", "") or "").strip()
        if completion_type not in COMPLETION_TYPES:
            completion_type = (
                "supported"
                if status == "complete" and item.get("sources")
                else "needs_hint"
                if status == "complete"
                else "unresolved"
            )
        sources = [
            _compact_semantic_query_source(source)
            for source in item.get("sources", []) or []
            if isinstance(source, Mapping)
        ][:12]
        output.append(
            {
                "query": query,
                "status": status,
                "completion_type": completion_type,
                "sources": sources,
                "search_leads": _normalize_search_leads(
                    item.get("search_leads", [])
                ),
                "source_notes": _compact_inline(
                    str(item.get("source_notes", "") or ""),
                    ORCHESTRATOR_SEMANTIC_QUERY_NOTE_LIMIT,
                ),
            }
        )
    return output


def _attach_candidate_evidence_to_queries(
    state: Mapping[str, Any],
    semantic_queries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for query in semantic_queries:
        item = dict(query)
        if _should_attach_candidate_evidence(item):
            candidate_evidence = _candidate_evidence_for_query(
                state,
                str(item.get("query", "") or ""),
            )
            if candidate_evidence:
                item["candidate_evidence"] = candidate_evidence
        output.append(item)
    return output


def _should_attach_candidate_evidence(query: Mapping[str, Any]) -> bool:
    status = str(query.get("status", "") or "").strip()
    completion_type = str(query.get("completion_type", "") or "").strip()
    return status != "complete" or completion_type in {
        "no_relevant_source",
        "needs_hint",
        "unresolved",
    }


def _candidate_evidence_for_query(
    state: Mapping[str, Any],
    query_text: str,
) -> dict[str, Any]:
    query_text = str(query_text or "").strip()
    if not query_text:
        return {}
    observation_by_call_id = _observation_by_call_id(state)
    hyperedges: dict[str, dict[str, Any]] = {}
    evidence_blocks: dict[str, dict[str, Any]] = {}
    sequence = 0
    for call in state.get("tool_calls", []) or []:
        if not isinstance(call, Mapping) or call.get("skipped"):
            continue
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            arguments = {}
        target_query = str(arguments.get("target_query") or "").strip()
        if not _query_matches(query_text, target_query):
            continue
        observation = observation_by_call_id.get(str(call.get("id", "") or ""))
        if not isinstance(observation, Mapping):
            continue
        data = observation.get("data", {})
        if not isinstance(data, Mapping):
            continue
        sequence += 1
        tool = str(call.get("tool", "") or "").strip()
        seen_in = f"{tool}:{call.get('id', sequence)}"
        for edge in data.get("hyperedges", []) or []:
            if not isinstance(edge, Mapping):
                continue
            edge_id = _edge_id(edge)
            if not edge_id:
                continue
            _upsert_candidate_hyperedge(
                hyperedges,
                edge,
                seen_in=seen_in,
                ordinal=sequence,
            )
            for evidence_id in _edge_evidence_ids(edge):
                _upsert_candidate_evidence_block(
                    evidence_blocks,
                    {"evidence_block_id": evidence_id},
                    seen_in=f"linked_from:{edge_id}",
                    ordinal=sequence,
                    linked_hyperedge_ids=[edge_id],
                )
        for block in data.get("evidence_blocks", []) or []:
            if isinstance(block, Mapping):
                _upsert_candidate_evidence_block(
                    evidence_blocks,
                    block,
                    seen_in=seen_in,
                    ordinal=sequence,
                )
        crop_interpretation = data.get("crop_interpretation", {})
        crop_projection_by_id = _candidate_crop_projection_by_id(crop_interpretation)
        for block in data.get("inspected_crops", []) or []:
            if not isinstance(block, Mapping):
                continue
            evidence_id = _evidence_block_id(block)
            projection = crop_projection_by_id.get(evidence_id, {})
            _upsert_candidate_evidence_block(
                evidence_blocks,
                block,
                seen_in=seen_in,
                ordinal=sequence,
                inspected=True,
                projection=projection,
            )

    for edge_id, edge in list(hyperedges.items()):
        linked_evidence_ids = _string_list(edge.get("linked_evidence_block_ids", []))
        edge["expanded"] = _has_expand_call_for_target(
            state,
            query_text=query_text,
            expand_type="hyperedge",
            target=edge_id,
        )
        edge["linked_crop_status"] = _linked_crop_status_for_query(
            state,
            query_text=query_text,
            evidence_ids=linked_evidence_ids,
        )
        hyperedges[edge_id] = _drop_empty_dict(edge)

    for evidence_id, block in list(evidence_blocks.items()):
        block["inspected"] = bool(block.get("inspected")) or _has_crop_call_for_evidence(
            state,
            query_text=query_text,
            evidence_id=evidence_id,
        )
        evidence_blocks[evidence_id] = _drop_empty_dict(block)

    hyperedge_items = _ordered_candidate_items(hyperedges.values())
    block_items = _ordered_candidate_items(evidence_blocks.values())
    return _drop_empty_dict(
        {
            "hyperedges": [
                _compact_candidate_item(item)
                for item in hyperedge_items[:ORCHESTRATOR_QUERY_CANDIDATE_LIMIT]
            ],
            "evidence_blocks": [
                _compact_candidate_item(item)
                for item in block_items[:ORCHESTRATOR_QUERY_CANDIDATE_BLOCK_LIMIT]
            ],
            "open_leads": _candidate_open_leads(
                state=state,
                query_text=query_text,
                hyperedges=hyperedge_items,
                evidence_blocks=block_items,
            ),
        }
    )


def _upsert_candidate_hyperedge(
    candidates: dict[str, dict[str, Any]],
    edge: Mapping[str, Any],
    *,
    seen_in: str,
    ordinal: int,
) -> None:
    edge_id = _edge_id(edge)
    if not edge_id:
        return
    current = dict(candidates.get(edge_id, {}))
    current["id"] = edge_id
    current["kind"] = "hyperedge"
    current["type"] = current.get("type") or edge.get("type", "")
    current["description"] = current.get("description") or _compact_inline(
        str(edge.get("description", "") or ""),
        ORCHESTRATOR_CANDIDATE_DESCRIPTION_LIMIT,
    )
    current["pages"] = _unique([*current.get("pages", []), *_edge_pages(edge)])[:8]
    current["linked_evidence_block_ids"] = _unique(
        [
            *current.get("linked_evidence_block_ids", []),
            *_edge_evidence_ids(edge),
        ]
    )[:12]
    current["node_names"] = _unique(
        [
            *current.get("node_names", []),
            *[
                _compact_inline(str(node.get("name", "") or ""), 80)
                for node in edge.get("nodes", []) or []
                if isinstance(node, Mapping)
                and str(node.get("name", "") or "").strip()
            ],
        ]
    )[:8]
    if edge.get("score") is not None and current.get("score") is None:
        current["score"] = edge.get("score")
    _mark_candidate_seen(current, seen_in=seen_in, ordinal=ordinal)
    candidates[edge_id] = current


def _upsert_candidate_evidence_block(
    candidates: dict[str, dict[str, Any]],
    block: Mapping[str, Any],
    *,
    seen_in: str,
    ordinal: int,
    linked_hyperedge_ids: Sequence[str] | None = None,
    inspected: bool = False,
    projection: Mapping[str, Any] | None = None,
) -> None:
    evidence_id = _evidence_block_id(block)
    if not evidence_id:
        return
    current = dict(candidates.get(evidence_id, {}))
    current["id"] = evidence_id
    current["kind"] = "evidence_block"
    current["type"] = current.get("type") or block.get("type", "")
    current["page"] = current.get("page") or block.get("page", "")
    current["linked_hyperedge_ids"] = _unique(
        [
            *current.get("linked_hyperedge_ids", []),
            *_string_list(block.get("linked_hyperedge_ids", [])),
            *_string_list(linked_hyperedge_ids or []),
        ]
    )[:12]
    current["inspected"] = bool(current.get("inspected")) or bool(inspected)
    if projection:
        current["relevant"] = bool(projection.get("relevant"))
        answer = _nullable_compact_text(projection.get("answer"), 240)
        support = _nullable_compact_text(projection.get("support"), 320)
        note = _compact_inline(str(projection.get("note", "") or ""), 220)
        if answer:
            current["answer"] = answer
        if support:
            current["support"] = support
        if note:
            current["note"] = note
    _mark_candidate_seen(current, seen_in=seen_in, ordinal=ordinal)
    candidates[evidence_id] = current


def _mark_candidate_seen(
    candidate: dict[str, Any],
    *,
    seen_in: str,
    ordinal: int,
) -> None:
    candidate["seen_in"] = _unique([*candidate.get("seen_in", []), seen_in])[:8]
    candidate["first_seen"] = min(
        [int(candidate.get("first_seen", ordinal) or ordinal), ordinal]
    )
    candidate["last_seen"] = max(
        [int(candidate.get("last_seen", ordinal) or ordinal), ordinal]
    )


def _candidate_crop_projection_by_id(raw_interpretation: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_interpretation, Mapping):
        return {}
    output: dict[str, dict[str, Any]] = {}
    items = raw_interpretation.get("items", [])
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        evidence_id = str(item.get("evidence_block_id") or "").strip()
        if evidence_id:
            output[evidence_id] = dict(item)
    return output


def _ordered_candidate_items(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    candidates = [dict(item) for item in items if isinstance(item, Mapping)]
    return sorted(
        candidates,
        key=lambda item: (
            -int(item.get("last_seen", 0) or 0),
            str(item.get("id", "")),
        ),
    )


def _compact_candidate_item(item: Mapping[str, Any]) -> dict[str, Any]:
    output = dict(item)
    output.pop("first_seen", None)
    output.pop("last_seen", None)
    description = str(output.get("description", "") or "").strip()
    if description:
        output["description"] = _compact_inline(
            description,
            ORCHESTRATOR_CANDIDATE_DESCRIPTION_LIMIT,
        )
    return _drop_empty_dict(output)


def _candidate_open_leads(
    *,
    state: Mapping[str, Any],
    query_text: str,
    hyperedges: Sequence[Mapping[str, Any]],
    evidence_blocks: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    leads: list[dict[str, Any]] = []
    for edge in hyperedges:
        if not isinstance(edge, Mapping):
            continue
        edge_id = str(edge.get("id") or "").strip()
        edge_type = str(edge.get("type", "") or "").strip().casefold()
        evidence_ids = _string_list(edge.get("linked_evidence_block_ids", []))
        if edge_type in VISUAL_HYPEREDGE_TYPES:
            uninspected = [
                evidence_id
                for evidence_id in evidence_ids
                if not _has_crop_call_for_evidence(
                    state,
                    query_text=query_text,
                    evidence_id=evidence_id,
                )
            ]
            if edge_id and uninspected:
                leads.append(
                    {
                        "tool": "crops",
                        "target": uninspected[:3],
                        "grounded_by": [edge_id],
                        "reason": "linked native evidence has not been inspected for this semantic query",
                    }
                )
        if edge_id and not _has_expand_call_for_target(
            state,
            query_text=query_text,
            expand_type="hyperedge",
            target=edge_id,
        ):
            leads.append(
                {
                    "tool": "expand",
                    "type": "hyperedge",
                    "target": [edge_id],
                    "grounded_by": [edge_id],
                    "reason": "candidate HE has not been expanded for this semantic query",
                }
            )
        if len(leads) >= 10:
            break
    for block in evidence_blocks:
        if len(leads) >= 10:
            break
        if not isinstance(block, Mapping):
            continue
        evidence_id = str(block.get("id") or "").strip()
        if not evidence_id or _has_crop_call_for_evidence(
            state,
            query_text=query_text,
            evidence_id=evidence_id,
        ):
            continue
        if str(block.get("type", "") or "").strip().casefold() not in VISUAL_HYPEREDGE_TYPES:
            continue
        leads.append(
            {
                "tool": "crops",
                "target": [evidence_id],
                "grounded_by": _string_list(block.get("linked_hyperedge_ids", []))[:4],
                "reason": "candidate evidence block has not been inspected for this semantic query",
            }
        )
    return leads[:10]


def _linked_crop_status_for_query(
    state: Mapping[str, Any],
    *,
    query_text: str,
    evidence_ids: Sequence[str],
) -> str:
    ids = _string_list(evidence_ids)
    if not ids:
        return "none"
    inspected = [
        evidence_id
        for evidence_id in ids
        if _has_crop_call_for_evidence(
            state,
            query_text=query_text,
            evidence_id=evidence_id,
        )
    ]
    if not inspected:
        return "uninspected"
    if _any_relevant_crop_for_query(
        state,
        query_text=query_text,
        evidence_ids=inspected,
    ):
        return "inspected_relevant"
    if len(inspected) == len(ids):
        return "inspected_irrelevant"
    return "partly_inspected"


def _any_relevant_crop_for_query(
    state: Mapping[str, Any],
    *,
    query_text: str,
    evidence_ids: Sequence[str],
) -> bool:
    evidence_id_set = set(_string_list(evidence_ids))
    observation_by_call_id = _observation_by_call_id(state)
    for call in state.get("tool_calls", []) or []:
        if not isinstance(call, Mapping) or call.get("skipped"):
            continue
        if str(call.get("tool", "") or "") != "crops":
            continue
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            continue
        if not _query_matches(query_text, str(arguments.get("target_query") or "")):
            continue
        observation = observation_by_call_id.get(str(call.get("id", "") or ""))
        data = observation.get("data", {}) if isinstance(observation, Mapping) else {}
        if not isinstance(data, Mapping):
            continue
        interpretation = data.get("crop_interpretation", {})
        if not isinstance(interpretation, Mapping):
            continue
        items = interpretation.get("items", [])
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            continue
        for item in items:
            if (
                isinstance(item, Mapping)
                and str(item.get("evidence_block_id") or "") in evidence_id_set
                and bool(item.get("relevant"))
            ):
                return True
    return False


def _build_evidence_memory(state: Mapping[str, Any]) -> dict[str, Any]:
    memory: dict[str, Any] = {"hyperedges": {}, "evidence_blocks": {}}
    observations = [
        observation
        for observation in state.get("observations", []) or []
        if isinstance(observation, Mapping)
    ]
    for observation in observations:
        tool = str(observation.get("tool", "") or "").strip()
        outcome = _classify_tool_outcome(observation)
        note = _compact_inline(str(observation.get("summary", "") or ""), 180)
        data = observation.get("data", {})
        if not isinstance(data, Mapping):
            continue
        for edge in data.get("hyperedges", []) or []:
            if isinstance(edge, Mapping):
                edge_id = _edge_id(edge)
                _upsert_memory_hyperedge(
                    memory,
                    _memory_hyperedge_from_edge(
                        edge,
                        seen_by=[tool],
                        outcome=outcome,
                        note=note,
                    ),
                )
                for evidence_id in _edge_evidence_ids(edge):
                    _upsert_memory_evidence_block(
                        memory,
                        {
                            "evidence_block_id": evidence_id,
                            "linked_hyperedge_ids": [edge_id] if edge_id else [],
                            "seen_by": ["linked_from_hyperedge"],
                            "outcome": "partial",
                            "projection_text": [],
                        },
                    )
        for block in data.get("evidence_blocks", []) or []:
            if isinstance(block, Mapping):
                _upsert_memory_evidence_block(
                    memory,
                    _memory_evidence_block_from_block(
                        block,
                        seen_by=[tool],
                        outcome=outcome,
                    ),
                )
        for block in data.get("inspected_crops", []) or []:
            if isinstance(block, Mapping):
                _upsert_memory_evidence_block(
                    memory,
                    _memory_evidence_block_from_block(
                        block,
                        seen_by=["crops"],
                        outcome=outcome,
                    ),
                )
                for edge_id in _string_list(block.get("linked_hyperedge_ids", [])):
                    _upsert_memory_hyperedge(
                        memory,
                        {
                            "hyperedge_id": edge_id,
                            "linked_evidence_block_ids": [_evidence_block_id(block)],
                            "seen_by": ["linked_from_evidence_block"],
                            "outcome": outcome,
                        },
                    )
        _fold_crop_interpretation_into_memory(memory, observation)

    for query in _working_semantic_queries(state.get("semantic_queries", [])):
        query_text = str(query.get("query", "") or "").strip()
        status = str(query.get("status", "") or "").strip()
        source_notes = str(query.get("source_notes", "") or "").strip()
        outcome = "useful" if status == "complete" else "partial"
        for source in query.get("sources", []) or []:
            if not isinstance(source, Mapping):
                continue
            kind, source_id = _semantic_query_source_identity(source)
            source_note = str(
                source.get("support")
                or source.get("note")
                or source_notes
                or ""
            ).strip()
            if kind == "hyperedge":
                _upsert_memory_hyperedge(
                    memory,
                    {
                        "hyperedge_id": source_id,
                        "seen_by": ["semantic_query"],
                        "outcome": outcome,
                        "note": source_note,
                    },
                )
            elif kind == "evidence_block":
                projection = _memory_projection_from_source(
                    target_query=query_text,
                    source=source,
                )
                _upsert_memory_evidence_block(
                    memory,
                    {
                        "evidence_block_id": source_id,
                        "seen_by": ["semantic_query"],
                        "outcome": outcome,
                        "projection_text": [projection] if projection else [],
                    },
                )
    memory["hyperedges"] = dict(list(memory["hyperedges"].items())[:80])
    memory["evidence_blocks"] = dict(list(memory["evidence_blocks"].items())[:80])
    return memory


def _memory_hyperedge_from_edge(
    edge: Mapping[str, Any],
    *,
    seen_by: Sequence[str],
    outcome: str,
    note: str = "",
) -> dict[str, Any]:
    return {
        "hyperedge_id": _edge_id(edge),
        "type": edge.get("type", ""),
        "description": _compact_inline(
            str(edge.get("description", "") or ""),
            ORCHESTRATOR_SOURCE_DESCRIPTION_LIMIT,
        ),
        "pages": _edge_pages(edge),
        "linked_evidence_block_ids": _edge_evidence_ids(edge),
        "node_names": [
            _compact_inline(str(node.get("name", "") or ""), 120)
            for node in edge.get("nodes", []) or []
            if isinstance(node, Mapping) and str(node.get("name", "") or "").strip()
        ][:8],
        "seen_by": list(seen_by),
        "outcome": outcome,
        "note": note,
    }


def _memory_evidence_block_from_block(
    block: Mapping[str, Any],
    *,
    seen_by: Sequence[str],
    outcome: str,
) -> dict[str, Any]:
    return {
        "evidence_block_id": _evidence_block_id(block),
        "type": block.get("type", ""),
        "page": block.get("page", ""),
        "linked_hyperedge_ids": _string_list(block.get("linked_hyperedge_ids", [])),
        "inspected": "crops" in seen_by,
        "projection_text": [],
        "seen_by": list(seen_by),
        "outcome": outcome,
    }


def _upsert_memory_hyperedge(memory: dict[str, Any], entry: Mapping[str, Any]) -> None:
    edge_id = str(entry.get("hyperedge_id") or entry.get("id") or "").strip()
    if not edge_id:
        return
    hyperedges = memory.setdefault("hyperedges", {})
    current = dict(hyperedges.get(edge_id, {}))
    current["type"] = current.get("type") or entry.get("type", "")
    current["description"] = current.get("description") or entry.get("description", "")
    current["pages"] = _unique([*current.get("pages", []), *entry.get("pages", [])])[:8]
    current["linked_evidence_block_ids"] = _unique(
        [
            *current.get("linked_evidence_block_ids", []),
            *_string_list(entry.get("linked_evidence_block_ids", [])),
        ]
    )[:12]
    current["node_names"] = _unique(
        [*current.get("node_names", []), *_string_list(entry.get("node_names", []))]
    )[:12]
    current["seen_by"] = _unique(
        [*current.get("seen_by", []), *_string_list(entry.get("seen_by", []))]
    )
    current["outcome"] = _stronger_outcome(
        str(current.get("outcome", "") or ""),
        str(entry.get("outcome", "") or ""),
    )
    note = str(entry.get("note", "") or "").strip()
    if note:
        current["note"] = _compact_inline(note, 220)
    hyperedges[edge_id] = _drop_empty_dict(current)


def _upsert_memory_evidence_block(memory: dict[str, Any], entry: Mapping[str, Any]) -> None:
    evidence_id = str(entry.get("evidence_block_id") or entry.get("id") or "").strip()
    if not evidence_id:
        return
    blocks = memory.setdefault("evidence_blocks", {})
    current = dict(blocks.get(evidence_id, {}))
    current["type"] = current.get("type") or entry.get("type", "")
    current["page"] = current.get("page") or entry.get("page", "")
    current["linked_hyperedge_ids"] = _unique(
        [
            *current.get("linked_hyperedge_ids", []),
            *_string_list(entry.get("linked_hyperedge_ids", [])),
        ]
    )[:12]
    current["inspected"] = bool(current.get("inspected")) or bool(entry.get("inspected"))
    current["seen_by"] = _unique(
        [*current.get("seen_by", []), *_string_list(entry.get("seen_by", []))]
    )
    current["outcome"] = _stronger_outcome(
        str(current.get("outcome", "") or ""),
        str(entry.get("outcome", "") or ""),
    )
    projections = list(current.get("projection_text", []) or [])
    for projection in entry.get("projection_text", []) or []:
        if isinstance(projection, Mapping):
            projections = _upsert_projection(projections, projection)
    current["projection_text"] = projections[:12]
    blocks[evidence_id] = _drop_empty_dict(current)


def _fold_crop_interpretation_into_memory(
    memory: dict[str, Any],
    observation: Mapping[str, Any],
) -> None:
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        return
    request = data.get("request", {})
    if not isinstance(request, Mapping):
        request = {}
    target_query = str(request.get("target_query") or "").strip()
    interpretation = data.get("crop_interpretation", {})
    if not isinstance(interpretation, Mapping):
        return
    items = interpretation.get("items", [])
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return
    block_by_id = {
        _evidence_block_id(block): block
        for block in data.get("inspected_crops", []) or []
        if isinstance(block, Mapping) and _evidence_block_id(block)
    }
    for item in items:
        if not isinstance(item, Mapping):
            continue
        evidence_id = str(item.get("evidence_block_id") or "").strip()
        if not evidence_id:
            continue
        block = block_by_id.get(evidence_id, {})
        relevant = bool(item.get("relevant"))
        _upsert_memory_evidence_block(
            memory,
            {
                **_memory_evidence_block_from_block(
                    block or {"evidence_block_id": evidence_id},
                    seen_by=["crops"],
                    outcome="useful" if relevant else "insufficient",
                ),
                "projection_text": [
                    _drop_empty_dict(
                        {
                            "target_query": target_query,
                            "relevant": relevant,
                            "answer": _nullable_compact_text(item.get("answer"), 320),
                            "support": _nullable_compact_text(item.get("support"), 420),
                            "note": _compact_inline(
                                str(item.get("note", "") or ""),
                                260,
                            ),
                        }
                    )
                ],
            },
        )


def _memory_projection_from_source(
    *,
    target_query: str,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    answer = _nullable_compact_text(source.get("answer"), 320)
    support = _nullable_compact_text(source.get("support"), 420)
    note = _compact_inline(str(source.get("note", "") or ""), 260)
    return _drop_empty_dict(
        {
            "target_query": target_query,
            "relevant": bool(answer or support or note),
            "answer": answer,
            "support": support,
            "note": note,
        }
    )


def _upsert_projection(
    projections: Sequence[Any],
    projection: Mapping[str, Any],
) -> list[dict[str, Any]]:
    target_query = _normalize_target_query(projection.get("target_query", ""))
    output: list[dict[str, Any]] = []
    replaced = False
    for raw in projections:
        if not isinstance(raw, Mapping):
            continue
        if _normalize_target_query(raw.get("target_query", "")) == target_query:
            merged = {**dict(raw), **dict(projection)}
            output.append(_drop_empty_dict(merged))
            replaced = True
        else:
            output.append(dict(raw))
    if not replaced:
        output.append(_drop_empty_dict(projection))
    return output


def _build_tool_results(
    raw_calls: Any,
    raw_observations: Any,
) -> list[dict[str, Any]]:
    calls = [call for call in raw_calls or [] if isinstance(call, Mapping)]
    observations = [
        observation
        for observation in raw_observations or []
        if isinstance(observation, Mapping)
    ]
    observation_by_call_id = {
        str(observation.get("call_id", "") or ""): observation
        for observation in observations
    }
    results: list[dict[str, Any]] = []
    previous_retrieve_results: list[set[str]] = []
    for call in calls[-ORCHESTRATOR_TOOL_HISTORY_LIMIT:]:
        tool = str(call.get("tool", "") or "").strip()
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            arguments = {}
        observation = observation_by_call_id.get(str(call.get("id", "") or ""))
        result_ids = _tool_result_ids(observation) if observation else []
        outcome = _classify_tool_outcome(observation)
        if tool == "retrieve" and _retrieve_result_duplicate_risk(
            result_ids,
            previous_retrieve_results,
        ):
            outcome = "duplicate_risk"
        if tool == "retrieve" and result_ids:
            previous_retrieve_results.append(set(result_ids))
        results.append(
            _drop_empty_dict(
                {
                    "tool": tool,
                    "target_query": _compact_inline(
                        str(arguments.get("target_query") or ""),
                        180,
                    ),
                    "target": _tool_target_values(tool, arguments),
                    "grounded_by": _string_list(arguments.get("grounded_by", []))[:8],
                    "result_ids": result_ids,
                    "outcome": outcome,
                    "note": _tool_result_note(call, observation),
                }
            )
        )
    return results


def _retrieve_result_duplicate_risk(
    result_ids: Sequence[str],
    previous_retrieve_results: Sequence[set[str]],
    *,
    threshold: float = 0.8,
) -> bool:
    current = set(_string_list(result_ids))
    if not current:
        return False
    for previous in previous_retrieve_results:
        if not previous:
            continue
        overlap = len(current & previous) / max(1, len(current))
        if overlap >= threshold and not (current - previous):
            return True
    return False


def _classify_tool_outcome(observation: Mapping[str, Any] | None) -> str:
    if not observation:
        return "failed"
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        data = {}
    explicit = str(data.get("outcome") or "").strip()
    if explicit in {"useful", "partial", "insufficient", "failed", "duplicate_risk"}:
        return explicit
    if str(observation.get("error", "") or "").strip() == "duplicate_risk":
        return "duplicate_risk"
    if observation.get("error"):
        return "failed"
    tool = str(observation.get("tool", "") or "").strip()
    if tool in {"retrieve", "expand"}:
        return "partial" if _tool_result_ids(observation) else "insufficient"
    if tool == "crops":
        interpretation = data.get("crop_interpretation", {})
        items = interpretation.get("items", []) if isinstance(interpretation, Mapping) else []
        if any(isinstance(item, Mapping) and item.get("relevant") for item in items):
            return "useful"
        inspected = data.get("inspected_crops", []) or []
        return "insufficient" if inspected else "failed"
    return "failed"


def _tool_result_ids(observation: Mapping[str, Any] | None) -> list[str]:
    if not observation:
        return []
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        return []
    tool = str(observation.get("tool", "") or "").strip()
    ids: list[str] = []
    if tool == "retrieve":
        for edge in data.get("hyperedges", []) or []:
            if isinstance(edge, Mapping):
                ids.append(_edge_id(edge))
                ids.extend(_edge_evidence_ids(edge))
    elif tool == "expand":
        for edge in data.get("hyperedges", []) or []:
            if isinstance(edge, Mapping):
                ids.append(_edge_id(edge))
                ids.extend(_edge_evidence_ids(edge))
        for block in data.get("evidence_blocks", []) or []:
            if isinstance(block, Mapping):
                ids.append(_evidence_block_id(block))
    elif tool == "crops":
        for block in data.get("inspected_crops", []) or []:
            if isinstance(block, Mapping):
                ids.append(_evidence_block_id(block))
    else:
        ids.extend(_string_list(data.get("result_ids", [])))
    return _unique([item for item in ids if item])[:24]


def _tool_target_values(tool: str, arguments: Mapping[str, Any]) -> list[str]:
    if tool == "expand":
        return _string_list(arguments.get("target", []))[:12]
    if tool == "crops":
        return _string_list(arguments.get("evidence_block_ids", []))[:12]
    return []


def _tool_result_note(
    call: Mapping[str, Any],
    observation: Mapping[str, Any] | None,
) -> str:
    if observation:
        if observation.get("summary"):
            return _compact_inline(str(observation.get("summary", "") or ""), 220)
        if observation.get("error"):
            return _compact_inline(str(observation.get("error", "") or ""), 220)
    reason = str(call.get("reason", "") or "").strip()
    return _compact_inline(reason, 220) if reason else ""


def _same_tool_target_signature(call: Mapping[str, Any]) -> tuple[Any, ...] | None:
    tool = str(call.get("tool", "") or "").strip()
    arguments = call.get("arguments", {})
    if not isinstance(arguments, Mapping):
        return None
    target_query = _normalize_target_query(arguments.get("target_query", ""))
    if tool == "retrieve":
        grounded_by = tuple(sorted(_string_list(arguments.get("grounded_by", []))))
        return ("retrieve", target_query, grounded_by) if target_query else None
    if tool == "expand":
        expand_type = str(arguments.get("type") or "").strip()
        targets = tuple(sorted(_string_list(arguments.get("target", []))))
        if target_query and expand_type and targets:
            return ("expand", target_query, expand_type, targets)
        return None
    if tool == "crops":
        evidence_ids = tuple(sorted(_string_list(arguments.get("evidence_block_ids", []))))
        if target_query and evidence_ids:
            return ("crops", target_query, evidence_ids)
        return None
    return None


def _is_duplicate_tool_call(
    call: Mapping[str, Any],
    state: Mapping[str, Any],
) -> bool:
    if _is_ungrounded_retrieve_loop(call, state):
        return True
    signature = _same_tool_target_signature(call)
    if signature is None:
        return False
    for previous in state.get("tool_calls", []) or []:
        if not isinstance(previous, Mapping):
            continue
        if _same_tool_target_signature(previous) == signature:
            return True
    return False


def _is_ungrounded_retrieve_loop(
    call: Mapping[str, Any],
    state: Mapping[str, Any],
) -> bool:
    if str(call.get("tool", "") or "").strip() != "retrieve":
        return False
    arguments = call.get("arguments", {})
    if not isinstance(arguments, Mapping):
        return False
    if _string_list(arguments.get("grounded_by", [])):
        return False
    target_query = str(arguments.get("target_query") or "").strip()
    previous_retrieves = [
        previous
        for previous in state.get("tool_calls", []) or []
        if isinstance(previous, Mapping)
        and str(previous.get("tool", "") or "").strip() == "retrieve"
        and not previous.get("skipped")
    ]
    for previous in previous_retrieves:
        previous_arguments = previous.get("arguments", {})
        if not isinstance(previous_arguments, Mapping):
            continue
        previous_query = str(previous_arguments.get("target_query") or "").strip()
        if _query_similarity(target_query, previous_query) >= 0.45:
            return True
    return False


def _alternative_tool_call_for_duplicate(
    call: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    allowed_tools: Sequence[str],
) -> dict[str, Any]:
    if not _is_duplicate_tool_call(call, state):
        return {}
    arguments = call.get("arguments", {})
    if not isinstance(arguments, Mapping):
        return {}
    target_query = str(arguments.get("target_query") or "").strip()
    if not target_query:
        return {}
    candidate_evidence = _candidate_evidence_for_query(state, target_query)
    for lead in candidate_evidence.get("open_leads", []) or []:
        if not isinstance(lead, Mapping):
            continue
        tool = str(lead.get("tool") or "").strip()
        targets = _string_list(lead.get("target", []))
        grounded_by = _string_list(lead.get("grounded_by", []))
        reason = (
            "The requested tool target was a duplicate; following the next "
            "untried candidate evidence lead for this semantic query."
        )
        if tool == "crops":
            alternative = _crops_followup_call(
                state=state,
                query_text=target_query,
                evidence_ids=targets,
                grounded_by=grounded_by,
                reason=reason,
                allowed_tools=allowed_tools,
            )
        elif tool == "expand":
            alternative = _expand_followup_call(
                state=state,
                query_text=target_query,
                targets=targets,
                grounded_by=grounded_by,
                reason=reason,
                allowed_tools=allowed_tools,
            )
        else:
            alternative = {}
        if alternative:
            return alternative
    return {}


def _repair_duplicate_tool_call(
    call: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    if not _is_duplicate_tool_call(call, state):
        return {}
    tool = str(call.get("tool", "") or "").strip()
    arguments = call.get("arguments", {})
    if not isinstance(arguments, Mapping):
        arguments = {}
    signature = _same_tool_target_signature(call)
    return {
        "tool": tool,
        "summary": f"Skipped duplicate {tool} target.",
        "error": "duplicate_risk",
        "data": {
            "request": dict(arguments),
            "target_query": str(arguments.get("target_query") or "").strip(),
            "target": _tool_target_values(tool, arguments),
            "grounded_by": _string_list(arguments.get("grounded_by", [])),
            "result_ids": [],
            "outcome": "duplicate_risk",
            "duplicate_signature": list(signature or ()),
            "duplicate_reason": (
                "ungrounded_retrieve_after_previous_retrieve"
                if _is_ungrounded_retrieve_loop(call, state)
                else "same_tool_target_signature"
            ),
        },
    }


def _normalize_target_query(raw: Any) -> str:
    return " ".join(str(raw or "").casefold().split())


def _query_similarity(left: str, right: str) -> float:
    left_tokens = set(_query_tokens(left))
    right_tokens = set(_query_tokens(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _query_tokens(text: str) -> list[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "or",
        "the",
        "to",
        "for",
        "of",
        "in",
        "on",
        "with",
        "by",
        "from",
        "about",
        "specific",
        "details",
    }
    output: list[str] = []
    for raw in _normalize_target_query(text).replace("-", " ").split():
        token = "".join(ch for ch in raw if ch.isalnum())
        if not token or token in stopwords:
            continue
        if len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        output.append(token)
    return output


def _stronger_outcome(current: str, incoming: str) -> str:
    rank = {
        "": 0,
        "duplicate_risk": 1,
        "failed": 2,
        "insufficient": 3,
        "partial": 4,
        "useful": 5,
    }
    return incoming if rank.get(incoming, 0) >= rank.get(current, 0) else current


def _nullable_compact_text(raw: Any, limit: int) -> str | None:
    if raw in (None, "", [], {}):
        return None
    text = _compact_inline(str(raw), limit)
    return text if text else None


def _format_semantic_queries_for_orchestrator(raw_queries: Any) -> str:
    if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
        raw_queries = []
    compact_queries: list[dict[str, Any]] = []
    for item in raw_queries:
        if not isinstance(item, Mapping):
            continue
        query = str(item.get("query", "") or "").strip()
        if not query:
            continue
        compact_queries.append(
            {
                "query": query,
                "status": str(item.get("status", "") or "").strip(),
                "completion_type": str(item.get("completion_type", "") or "").strip(),
                "sources": [
                    _compact_semantic_query_source(source)
                    for source in item.get("sources", []) or []
                    if isinstance(source, Mapping)
                ][:8],
                "search_leads": _normalize_search_leads(
                    item.get("search_leads", [])
                )[:8],
                "source_notes": _compact_inline(
                    str(item.get("source_notes", "") or ""),
                    ORCHESTRATOR_SEMANTIC_QUERY_NOTE_LIMIT,
                ),
            }
        )
    if not compact_queries:
        return "- none"
    return _json_preview(
        compact_queries,
        limit=ORCHESTRATOR_SEMANTIC_QUERY_PREVIEW_LIMIT,
    )


def _drop_empty_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in raw.items()
        if value not in (None, "", [], {})
    }


def _build_crop_prompt(
    *,
    question: str,
    focus: str,
    crops: Sequence[Mapping[str, Any]],
    linked_hyperedges: Sequence[Mapping[str, Any]],
) -> str:
    return "\n".join(
        [
            "---Question---",
            question,
            "",
            "---Inspection focus---",
            focus or "Inspect the native crop evidence needed to answer the question.",
            "",
            "---Linked hyperedges---",
            _json_preview(linked_hyperedges, limit=5000),
            "",
            "---Crop metadata---",
            _json_preview(crops, limit=5000),
            "",
            "---Instructions---",
            "Inspect the attached crop images from the question's perspective.",
            "Use the linked visual evidence representation to identify the crop's organized information structure.",
            "Verify that structure in the crop, then decide whether it answers the target semantic query.",
            "Do not mark a crop relevant only because it is broadly about the same topic.",
            "Return one JSON item for every attached crop.",
            "For relevant=true, answer must be the complete answer to the target semantic query supported by that crop.",
            "For relevant=true, support must name the visible structure, entity/concept, value, label, region, or relationship that supports the answer.",
            "For relevant=false, answer and support must be null, and note should name the missing information-structure path.",
            "Do not include markdown or explanations outside JSON.",
        ]
    )


def _normalize_crop_interpretation(
    payload: Any,
    *,
    candidates: Sequence[str],
    target_query: str,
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
        answer = _nullable_compact_text(raw.get("answer"), 320) if relevant else None
        support = _nullable_compact_text(raw.get("support"), 420) if relevant else None
        by_id[evidence_id] = {
            "evidence_block_id": evidence_id,
            "relevant": relevant,
            "answer": answer,
            "support": support,
            "note": _compact_inline(str(raw.get("note", "") or ""), 260),
        }
    items: list[dict[str, Any]] = []
    for evidence_id in candidate_ids:
        items.append(
            by_id.get(
                evidence_id,
                {
                    "evidence_block_id": evidence_id,
                    "relevant": False,
                    "answer": None,
                    "support": None,
                    "note": "No structured crop interpretation was returned for this target query.",
                },
            )
        )
    return {"target_query": target_query, "items": items}


def _crop_interpretation_summary(interpretation: Mapping[str, Any]) -> str:
    items = interpretation.get("items", [])
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        items = []
    relevant = [
        item
        for item in items
        if isinstance(item, Mapping) and bool(item.get("relevant"))
    ]
    if not items:
        return "No crop interpretation items were returned."
    if not relevant:
        return "No inspected crop was relevant to the target semantic query."
    summaries: list[str] = []
    for item in relevant[:4]:
        evidence_id = str(item.get("evidence_block_id") or "").strip()
        answer = str(item.get("answer") or "").strip()
        support = str(item.get("support") or "").strip()
        summaries.append(
            _compact_inline(
                f"{evidence_id}: answer={answer}; support={support}",
                320,
            )
        )
    return " | ".join(summaries)


def _format_latest_observation(raw_observations: Sequence[Mapping[str, Any]]) -> str:
    observations = [
        observation for observation in raw_observations or [] if isinstance(observation, Mapping)
    ]
    if not observations:
        return "- none"
    observation = observations[-1]
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        data = {}
    tool = str(observation.get("tool", "") or "").strip()
    payload: dict[str, Any] = {
        "id": observation.get("id", ""),
        "tool": tool,
        "summary": observation.get("summary", ""),
    }
    if tool == "retrieve":
        payload["query"] = data.get("query", "")
        payload["hyperedges"] = [
            _orchestrator_observation_hyperedge(edge)
            for edge in data.get("hyperedges", []) or []
            if isinstance(edge, Mapping)
        ]
        payload["nodes"] = [
            _orchestrator_observation_node(node)
            for node in data.get("nodes", []) or []
            if isinstance(node, Mapping)
        ]
    elif tool == "expand":
        payload["request"] = data.get("request", {})
        payload["hyperedges"] = [
            _orchestrator_observation_hyperedge(edge)
            for edge in data.get("hyperedges", []) or []
            if isinstance(edge, Mapping)
        ]
        payload["evidence_blocks"] = [
            _orchestrator_observation_evidence(block)
            for block in data.get("evidence_blocks", []) or []
            if isinstance(block, Mapping)
        ]
    elif tool == "crops":
        payload["request"] = data.get("request", {})
        payload["inspected_crops"] = [
            _orchestrator_observation_evidence(block)
            for block in data.get("inspected_crops", []) or []
            if isinstance(block, Mapping)
        ]
        payload["analysis"] = data.get("analysis", "")
        if data.get("error"):
            payload["error"] = data.get("error", "")
    else:
        payload["data"] = data
    return _json_preview(payload, limit=ORCHESTRATOR_LATEST_OBSERVATION_PREVIEW_LIMIT)


def _orchestrator_observation_hyperedge(edge: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "hyperedge_id": _edge_id(edge),
        "type": edge.get("type", ""),
        "description": _compact_inline(str(edge.get("description", "") or ""), 420),
        "pages": edge.get("pages", []),
        "linked_evidence_block_ids": _edge_evidence_ids(edge),
        "nodes": [
            _orchestrator_observation_node(node)
            for node in edge.get("nodes", []) or []
            if isinstance(node, Mapping)
        ][:5],
    }


def _orchestrator_observation_node(node: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "node_id": str(node.get("node_id") or node.get("id") or "").strip(),
        "name": node.get("name", ""),
        "type": node.get("entity_type", node.get("type", "")),
        "description": _compact_inline(str(node.get("description", "") or ""), 220),
    }


def _orchestrator_observation_evidence(block: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evidence_block_id": _evidence_block_id(block),
        "type": block.get("type", ""),
        "page": block.get("page", ""),
        "projection_text": _compact_inline(
            str(block.get("projection_text", block.get("text", "")) or ""),
            420,
        ),
        "linked_hyperedge_ids": block.get("linked_hyperedge_ids", []),
    }


def _format_observations(raw_observations: Sequence[Mapping[str, Any]]) -> str:
    if not raw_observations:
        return "- none"
    lines: list[str] = []
    for observation in raw_observations[-10:]:
        lines.append(
            f"## {observation.get('id', '?')} tool={observation.get('tool', '')}\n"
            f"summary={observation.get('summary', '')}\n"
            f"data={_json_preview(observation.get('data', {}), limit=12000)}"
        )
    return "\n\n".join(lines)


def _accumulate_known_ids(state: dict[str, Any], observation: Mapping[str, Any]) -> None:
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        return
    hyperedge_ids: list[str] = []
    node_ids: list[str] = []
    evidence_ids: list[str] = []

    for edge in data.get("hyperedges", []) or []:
        if isinstance(edge, Mapping):
            hyperedge_ids.append(str(edge.get("hyperedge_id", "")).strip())
            evidence_ids.extend(_string_list(edge.get("linked_evidence_block_ids", [])))
    for node in data.get("nodes", []) or []:
        if isinstance(node, Mapping):
            node_ids.append(str(node.get("node_id", "")).strip())
    for block in data.get("evidence_blocks", []) or data.get("inspected_crops", []) or []:
        if isinstance(block, Mapping):
            evidence_ids.append(str(block.get("evidence_block_id", "")).strip())
            hyperedge_ids.extend(_string_list(block.get("linked_hyperedge_ids", [])))
    if data.get("inspected_crops"):
        state["used_multimodal"] = True
        state["inspected_crops"] = _unique_dicts(
            [*state.get("inspected_crops", []), *data.get("inspected_crops", [])],
            key="evidence_block_id",
        )

    state["known_hyperedge_ids"] = _unique(
        [*state.get("known_hyperedge_ids", []), *hyperedge_ids]
    )[:80]
    state["known_node_ids"] = _unique([*state.get("known_node_ids", []), *node_ids])[:120]
    state["known_evidence_block_ids"] = _unique(
        [*state.get("known_evidence_block_ids", []), *evidence_ids]
    )[:80]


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
    shown_crop_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    flow = [*state.get("flow", []), "end"]
    shown_crops = _select_inspected_crops(
        state.get("inspected_crops", []),
        shown_crop_ids or [],
    )
    _emit(
        progress_callback,
        node="end",
        stage="complete",
        message="Generate orchestration complete",
        details=[route],
    )
    return {
        "question": question,
        "answer": answer.strip(),
        "route": route,
        "answer_mode": state.get("answer_mode", ANSWER_MODE_DEFAULT),
        "graph_engine": "dynamic_mcp_orchestrator",
        "flow": flow,
        "tool_calls": state.get("tool_calls", []),
        "observations": state.get("observations", []),
        "semantic_queries": state.get("semantic_queries", []),
        "semantic_query_history": state.get("semantic_query_history", []),
        "working_state": state.get("working_state", {}),
        "evidence_memory": state.get("evidence_memory", {}),
        "tool_results": state.get("tool_results", []),
        "known_hyperedge_ids": state.get("known_hyperedge_ids", []),
        "known_node_ids": state.get("known_node_ids", []),
        "known_evidence_block_ids": state.get("known_evidence_block_ids", []),
        "answer_source_selection": state.get("answer_source_selection", {}),
        "used_multimodal": bool(state.get("used_multimodal", False)),
        "inspected_crops": state.get("inspected_crops", []),
        "shown_crops": shown_crops,
        "graph_path": str(graph_path),
        "evidence_blocks_path": str(evidence_blocks_path),
        "vdb_manifest_path": str(vdb_manifest_path),
    }


def _tool_call_message(call: Mapping[str, Any]) -> str:
    tool = str(call.get("tool", "")).strip()
    if tool == "retrieve":
        return "retrieve 사용 중"
    if tool == "expand":
        return "expand 사용 중"
    if tool == "crops":
        return "crop 확인 중"
    return f"{tool or 'tool'} 사용 중"


def _tool_call_progress_details(call: Mapping[str, Any]) -> list[str]:
    tool = str(call.get("tool", "")).strip()
    arguments = call.get("arguments", {})
    if not isinstance(arguments, Mapping):
        arguments = {}
    details: list[str] = []
    target_query = str(arguments.get("target_query") or "").strip()
    if target_query:
        details.append(f"target_query={_compact_inline(target_query, 160)}")
    if tool == "retrieve":
        if arguments.get("limit") is not None:
            details.append(f"limit={arguments.get('limit')}")
    elif tool == "expand":
        expand_type = str(arguments.get("type") or "").strip()
        if expand_type:
            details.append(f"type={expand_type}")
        _append_ids_detail(details, "target", arguments.get("target"))
        if arguments.get("limit") is not None:
            details.append(f"limit={arguments.get('limit')}")
    elif tool == "crops":
        _append_ids_detail(
            details,
            "evidence_block_ids",
            arguments.get("evidence_block_ids"),
        )
    _append_ids_detail(details, "grounded_by", arguments.get("grounded_by"))
    reason = str(call.get("reason", "") or "").strip()
    if reason:
        details.append(f"reason={_compact_inline(reason, 180)}")
    repair_notes = _string_list(call.get("repair_notes", []))
    for note in repair_notes:
        details.append(f"auto_repair={_compact_inline(note, 180)}")
    return details


def _tool_result_message(observation: Mapping[str, Any]) -> str:
    tool = str(observation.get("tool", "")).strip()
    if tool == "retrieve":
        return "retrieve 완료"
    if tool == "expand":
        return "expand 완료"
    if tool == "crops":
        return "crop 확인 완료"
    return f"{tool or 'tool'} 완료"


def _tool_result_progress_details(observation: Mapping[str, Any]) -> list[str]:
    data = observation.get("data", {})
    if not isinstance(data, Mapping):
        data = {}
    tool = str(observation.get("tool", "")).strip()
    details: list[str] = []
    summary = str(observation.get("summary", "") or "").strip()
    if summary:
        details.append(_compact_inline(summary, 220))
    if tool == "retrieve":
        query = str(data.get("query", "") or "").strip()
        if query:
            details.append(f"query={_compact_inline(query, 160)}")
        hyperedges = [
            edge
            for edge in data.get("hyperedges", []) or []
            if isinstance(edge, Mapping)
        ]
        nodes = [
            node
            for node in data.get("nodes", []) or []
            if isinstance(node, Mapping)
        ]
        details.append(f"retrieved hyperedges={len(hyperedges)}, nodes={len(nodes)}")
        _append_ids_detail(
            details,
            "hyperedge_ids",
            [edge.get("hyperedge_id", "") for edge in hyperedges],
        )
        _append_ids_detail(
            details,
            "node_ids",
            [node.get("node_id", "") for node in nodes],
        )
    elif tool == "expand":
        request = data.get("request", {})
        if isinstance(request, Mapping):
            _append_ids_detail(details, "expanded_from_nodes", request.get("node_ids"))
            _append_ids_detail(details, "expanded_from_hyperedges", request.get("hyperedge_ids"))
            _append_ids_detail(details, "expanded_from_evidence", request.get("evidence_block_ids"))
            _append_ids_detail(details, "pages", request.get("page_numbers"))
        hyperedges = [
            edge
            for edge in data.get("hyperedges", []) or []
            if isinstance(edge, Mapping)
        ]
        nodes = [
            node
            for node in data.get("nodes", []) or []
            if isinstance(node, Mapping)
        ]
        evidence_blocks = [
            block for block in data.get("evidence_blocks", []) or [] if isinstance(block, Mapping)
        ]
        details.append(
            "expanded "
            f"hyperedges={len(hyperedges)}, "
            f"nodes={len(nodes)}, "
            f"evidence_blocks={len(evidence_blocks)}"
        )
        _append_ids_detail(
            details,
            "hyperedge_ids",
            [edge.get("hyperedge_id", "") for edge in hyperedges],
        )
        _append_ids_detail(details, "node_ids", [node.get("node_id", "") for node in nodes])
        _append_ids_detail(
            details,
            "evidence_block_ids",
            [block.get("evidence_block_id", "") for block in evidence_blocks],
        )
    elif tool == "crops":
        request = data.get("request", {})
        if isinstance(request, Mapping):
            _append_ids_detail(details, "requested_hyperedges", request.get("hyperedge_ids"))
            _append_ids_detail(details, "requested_crops", request.get("evidence_block_ids"))
            focus = str(request.get("focus", "") or "").strip()
            if focus:
                details.append(f"focus={_compact_inline(focus, 160)}")
        inspected = [
            block for block in data.get("inspected_crops", []) or [] if isinstance(block, Mapping)
        ]
        details.append(f"inspected_crops={len(inspected)}")
        _append_ids_detail(
            details,
            "crop_ids",
            [block.get("evidence_block_id", "") for block in inspected],
        )
    return [detail for detail in details if detail]


def _append_ids_detail(details: list[str], label: str, values: Any) -> None:
    ids = _string_list(values)
    if ids:
        details.append(f"{label}={_format_id_list(ids)}")


def _format_id_list(values: Sequence[Any], *, max_items: int = 8) -> str:
    ids = [str(value).strip() for value in values if str(value).strip()]
    if not ids:
        return ""
    visible = ids[:max_items]
    suffix = f", +{len(ids) - max_items} more" if len(ids) > max_items else ""
    return ", ".join(visible) + suffix


def _compact_inline(text: str, limit: int) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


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
                "text": f"Native crop [EB:{block.id}] type={block.type} page={block.page}",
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


def _build_node_to_edge_ids(hyperedges: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    for edge in hyperedges:
        edge_id = _edge_id(edge)
        for node_id in _edge_node_ids(edge):
            output.setdefault(node_id, []).append(edge_id)
    return output


def _build_page_to_edge_ids(hyperedges: Sequence[Mapping[str, Any]]) -> dict[int, list[str]]:
    output: dict[int, list[str]] = {}
    for edge in hyperedges:
        edge_id = _edge_id(edge)
        for page in _edge_pages(edge):
            output.setdefault(page, []).append(edge_id)
    return output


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
    return [
        str(node.get("node_id") or node.get("id") if isinstance(node, Mapping) else node).strip()
        for node in edge.get("nodes", []) or []
        if str(node.get("node_id") or node.get("id") if isinstance(node, Mapping) else node).strip()
    ]


def _edge_pages(edge: Mapping[str, Any]) -> list[int]:
    pages: list[int] = []
    for item in edge.get("pages", []) or []:
        try:
            pages.append(int(item))
        except (TypeError, ValueError):
            continue
    return _unique(pages)


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Sequence):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _has_previous_tool_call(state: Mapping[str, Any], tool_name: str) -> bool:
    for call in state.get("tool_calls", []) or []:
        if isinstance(call, Mapping) and str(call.get("tool", "")).strip() == tool_name:
            return True
    return False


def _expand_policy_name(*, used_ppr: bool, used_pages: bool) -> str:
    if used_ppr and used_pages:
        return "personalized_pagerank_node_set_expand+page_expand"
    if used_pages:
        return "page_expand"
    return "personalized_pagerank_node_set_expand"


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, parsed)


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


def _unique_dicts(values: Sequence[Mapping[str, Any]], *, key: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in values:
        item_key = str(value.get(key, "")).strip()
        if not item_key or item_key in seen:
            continue
        seen.add(item_key)
        output.append(dict(value))
    return output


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
        crop_id = str(crop.get("evidence_block_id", "")).strip()
        if not crop_id or crop_id not in selected or crop_id in seen:
            continue
        seen.add(crop_id)
        output.append(dict(crop))
    return output


def _json_preview(value: Any, *, limit: int | None) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2)
    if limit is None:
        return text
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return (PROJECT_ROOT / raw).resolve()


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
