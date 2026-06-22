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
DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_TOOL_CALLS_PER_STEP = 2
DEFAULT_RETRIEVE_TOP_K = 10
DEFAULT_INITIAL_RETRIEVE_TOP_K = 10
DEFAULT_EXPAND_LIMIT = 12
DEFAULT_CROP_LIMIT = 4
VISUAL_HYPEREDGE_TYPES = {"figure", "picture", "table", "formula", "code"}
ProgressCallback = Callable[[Mapping[str, Any]], None]


ORCHESTRATOR_SYSTEM_PROMPT = """\
---Role---
You are an MCP-style orchestration controller for Multimodal Hypergraph RAG.

---Goal---
Decide the next action needed to answer the user's query. You do not execute
tools yourself. You either request tool calls or return the final answer when
the accumulated observations are sufficient.

---Available tools---
1. retrieve
   Finds hyperedges similar to a retrieval query that you write. Do not simply
   copy the user's question unless that is the best search query. Write the
   query for the specific information you need to find in the document.
   You may decompose a complex question into multiple focused retrieve calls,
   search for each missing piece separately, and merge the retrieved evidence
   before deciding the next step or final answer.
   After each retrieve, use the returned hyperedges as clues for writing the
   next retrieval query: their descriptions, node names, page numbers, linked
   evidence IDs, and relation wording may reveal what information is nearby or
   what more specific query should be searched next.
   Choose the retrieval arguments, including top_k. If the result is too
   narrow, call retrieve again with a broader query or larger top_k. If it is
   noisy, call retrieve again with a sharper query or smaller top_k. For the
   first retrieve call, use top_k at least 10 so the initial evidence pool is
   not too narrow. Later retrieve calls may use smaller or larger top_k.
   Retrieval is rank-sliced only by top_k; there is no separate image or crop
   cap during retrieve. Native crop selection happens later through crops.

2. expand
   Expands context from a seed node set. Use it when retrieved evidence is
   relevant but incomplete and nearby hyperedges could clarify it.
   You choose the IDs and expansion limit. If you provide one hyperedge_id,
   expand first converts that hyperedge into all of its member nodes. If you
   provide node_ids, all selected nodes become the seed node set. Evidence block
   IDs are also converted into their associated nodes before expansion. If you
   provide page numbers, expand returns all hyperedges on those pages directly.
   Always include concrete seed IDs or page numbers; never call expand with
   only a limit.
   Expansion ranks hyperedges with Personalized PageRank over the bipartite
   node-hyperedge graph, personalized to the seed node set. Use one focused
   hyperedge or a small set of concept-matching nodes per expand call.
   After retrieve, read the returned hyperedges, nodes, pages, and linked
   evidence IDs before choosing the next tool. If the user asks about a chart,
   relation, trend, or relationship, identify the retrieved node or hyperedge
   that best matches that requested concept and expand around it. Use expansion
   to discover linked or same-page evidence before inspecting crops. Do not
   inspect the first available visual crop only because it ranked highly if a
   more specific retrieved relation points elsewhere.
   Keep expand focused. Choose a small set of concept-matching seed IDs, page
   numbers, or evidence IDs instead of dumping every known ID into one expand
   call. If the first focused expansion still does not expose the needed native
   evidence, expand a different retrieved candidate or same-page clue before
   falling back to crops.

3. crops
   Inspects native visual crop evidence for hyperedges whose type is picture, table,
   formula, or code. Use it when relational projections or text are insufficient and
   the original visual/table/formula/code crop must be read directly.
   For these visual or structural hyperedges, the description is a relational
   projection, not a final conceptual interpretation. Treat it as a hint about
   what the crop may contain and why it may be relevant. If the projection
   suggests that directly reading the native crop would help answer the user's
   query, call crops; otherwise continue with text and relational context.
   You choose hyperedge_ids, evidence_block_ids, focus, and max_crops. Inspect
   crops only when native visual/structural evidence is useful, and adjust
   max_crops if you need fewer or more crops.
   Prefer evidence_block_ids when they are known. If you use hyperedge_ids,
   choose visual/table/formula/code hyperedges or same-page evidence-bearing
   hyperedges, not unrelated text-only relation hyperedges.

---Decision policy---
- Do not follow a fixed sequence. Choose tools dynamically from the query,
  accumulated observations, and available evidence.
- When you receive a question, first identify the semantic units that must be
  resolved to answer it. Treat each unit as a possible focused retrieval query.
  Search for those units one by one when needed, then merge the observations
  before deciding whether to expand, inspect crops, or answer.
- Do not treat retrieved hyperedges only as answer text. Also use them as
  navigation hints. If a hyperedge suggests a related concept, a better query
  phrase, a page where relevant information appears, a node set to expand, or a
  linked evidence block to inspect, choose the next retrieve, expand, page
  expand, or crops call from those clues.
- Prefer retrieve for missing or weak initial evidence.
- Prefer expand when you have relevant IDs but need nearby graph context.
- After retrieve, prefer expand over crops when the retrieved text relation is
  semantically closer to the query than the top visual crop. This is especially
  important for chart questions where the chart is described by nearby nodes or
  relation hyperedges.
- When multiple retrieved candidates are plausible, reason from descriptions,
  node names, pages, and linked evidence IDs. Use focused expand calls to test
  those candidates; do not let a broad visual description override a narrower
  relation that directly matches the query.
- Prefer crops when a visual/table/formula/code projection is relevant but the
  native evidence is needed to answer accurately.
- If a relational projection suggests that a visual/table/formula/code crop
  contains the information needed to decide the user's query, inspect that crop
  with crops. Use the projection as a routing hint: ask whether the native
  artifact can determine the requested relationship, comparison, value pattern,
  structure, or evidence before deciding to inspect it.
- Return final_answer only when the observations contain enough support.
- If a tool call repeats a previous call without adding a new focus, avoid it.
- Tool arguments are part of your reasoning. Dynamically change query, top_k,
  limit, max_crops, and target IDs across turns based on what observations show.

Return a JSON object with:
{
  "action": "tool_calls" | "final_answer",
  "tool_calls": [
    {
      "tool": "retrieve" | "expand" | "crops",
      "arguments": {...},
      "reason": "why this call is needed"
    }
  ],
  "final_answer": "answer text if action is final_answer, otherwise empty",
  "reason": "brief decision rationale"
}
"""


CROP_SYSTEM_PROMPT = """\
You inspect native crop images for Multimodal Hypergraph RAG. Use the crop image
as primary evidence for visual, table, formula, or code details. Use linked
hyperedges and relational projections only to understand why the crop was
retrieved. If the crop does not contain enough information, say that explicitly.
"""


FINAL_SYNTHESIS_SYSTEM_PROMPT = """\
You answer user questions using accumulated Multimodal Hypergraph RAG tool
observations. Answer only from the observations. If evidence is insufficient,
say what is missing. Do not invent unsupported facts.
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
    vdb_manifest_path: str | Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run dynamic MCP-style generation over retrieve/expand/crops tools."""
    model = model or generation_llm_model()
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
    )
    state: dict[str, Any] = {
        "question": question,
        "model": model,
        "flow": ["start"],
        "steps": [],
        "observations": [],
        "tool_calls": [],
        "orchestrator_decisions": [],
        "known_hyperedge_ids": [],
        "known_node_ids": [],
        "known_evidence_block_ids": [],
        "inspected_crops": [],
        "shown_crops": [],
        "used_multimodal": False,
    }
    _emit(
        progress_callback,
        node="start",
        stage="start",
        message="Generate orchestration started",
    )

    for step_index in range(1, DEFAULT_MAX_STEPS + 1):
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
        )
        state["flow"].append("orchestrator")
        state["orchestrator_decisions"].append(decision)
        state["steps"].append(
            {
                "step": step_index,
                "node": "orchestrator",
                "decision": decision,
            }
        )

        if decision.get("action") == "final_answer":
            draft_answer = str(decision.get("final_answer", "")).strip()
            if not draft_answer:
                draft_answer = _synthesize_final_answer(question=question, state=state, model=model)
            finalized = _finalize_answer(
                question=question,
                draft_answer=draft_answer,
                state=state,
                model=model,
            )
            return _final_result(
                question=question,
                answer=finalized["answer"],
                state=state,
                graph_path=graph_file,
                evidence_blocks_path=evidence_file,
                vdb_manifest_path=manifest_path,
                route="orchestrator_final_answer",
                progress_callback=progress_callback,
                shown_crop_ids=finalized["show_crop_ids"],
            )

        tool_calls = _normalize_tool_calls(
            decision.get("tool_calls", []),
            max_calls=DEFAULT_MAX_TOOL_CALLS_PER_STEP,
        )
        if not tool_calls:
            tool_calls = _fallback_tool_calls(state)
        if not tool_calls:
            draft_answer = _synthesize_final_answer(question=question, state=state, model=model)
            finalized = _finalize_answer(
                question=question,
                draft_answer=draft_answer,
                state=state,
                model=model,
            )
            return _final_result(
                question=question,
                answer=finalized["answer"],
                state=state,
                graph_path=graph_file,
                evidence_blocks_path=evidence_file,
                vdb_manifest_path=manifest_path,
                route="fallback_final_answer",
                progress_callback=progress_callback,
                shown_crop_ids=finalized["show_crop_ids"],
            )

        for call in tool_calls:
            call_id = f"call_{len(state['tool_calls']) + 1:03d}"
            call = {**call, "id": call_id}
            call = tools.repair_call(call, state=state, question=question)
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
            state["steps"].append(
                {
                    "step": step_index,
                    "node": f"tool:{call['tool']}",
                    "call": call,
                    "observation": observation,
                }
            )
            _accumulate_known_ids(state, observation)
            _emit(
                progress_callback,
                node=f"tool:{call['tool']}",
                stage="tool_result",
                message=_tool_result_message(observation),
                details=_tool_result_progress_details(observation),
            )

    draft_answer = _synthesize_final_answer(question=question, state=state, model=model)
    finalized = _finalize_answer(
        question=question,
        draft_answer=draft_answer,
        state=state,
        model=model,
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
    ) -> None:
        self.graph = dict(graph)
        self.graph_path = graph_path
        self.evidence_blocks_path = evidence_blocks_path
        self.vdb_manifest_path = vdb_manifest_path
        self.model = model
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
            return self.crops_tool(arguments)
        return {
            "tool": tool or "unknown",
            "summary": f"Unknown tool: {tool}",
            "error": "unknown_tool",
            "data": {},
        }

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
            if not str(args.get("query") or args.get("focused_query") or "").strip():
                args["query"] = question
                notes.append("filled retrieve query from user question")
            if not _has_previous_tool_call(state, "retrieve"):
                requested_top_k = _positive_int(args.get("top_k"), DEFAULT_INITIAL_RETRIEVE_TOP_K)
                if requested_top_k < DEFAULT_INITIAL_RETRIEVE_TOP_K:
                    args["top_k"] = DEFAULT_INITIAL_RETRIEVE_TOP_K
                    notes.append(
                        f"increased first retrieve top_k to {DEFAULT_INITIAL_RETRIEVE_TOP_K}"
                    )
                elif args.get("top_k") is None:
                    args["top_k"] = DEFAULT_INITIAL_RETRIEVE_TOP_K

        elif tool == "expand":
            if not _has_expand_seed(args):
                known_edges = _string_list(state.get("known_hyperedge_ids", []))
                known_nodes = _string_list(state.get("known_node_ids", []))
                known_evidence = _string_list(state.get("known_evidence_block_ids", []))
                if known_edges:
                    args["hyperedge_ids"] = known_edges[:DEFAULT_EXPAND_LIMIT]
                    notes.append("filled expand hyperedge_ids from retrieved context")
                elif known_nodes:
                    args["node_ids"] = known_nodes[:DEFAULT_EXPAND_LIMIT]
                    notes.append("filled expand node_ids from retrieved context")
                elif known_evidence:
                    args["evidence_block_ids"] = known_evidence[:DEFAULT_EXPAND_LIMIT]
                    notes.append("filled expand evidence_block_ids from retrieved context")

        elif tool == "crops":
            if not str(args.get("query") or args.get("question") or "").strip():
                args["query"] = question
                notes.append("filled crop query from user question")

        repaired["arguments"] = args
        if notes:
            repaired["repair_notes"] = _unique(
                [*list(repaired.get("repair_notes", []) or []), *notes]
            )
        return repaired

    def retrieve_tool(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query") or arguments.get("focused_query") or "").strip()
        if not query:
            query = str(arguments.get("question") or "").strip()
        if not query:
            return {
                "tool": "retrieve",
                "summary": "Retrieve skipped because no query was provided.",
                "data": {"hyperedges": [], "nodes": []},
            }
        top_k = _positive_int(arguments.get("top_k"), DEFAULT_RETRIEVE_TOP_K)
        result = retrieve(
            query=query,
            graph_path=self.graph_path,
            graph=self.graph,
            vdb_manifest_path=self.vdb_manifest_path,
            top_hyperedges=max(top_k, DEFAULT_RETRIEVE_TOP_K),
            max_expanded_hyperedges=max(top_k, DEFAULT_RETRIEVE_TOP_K),
            max_expanded_nodes=max(top_k, DEFAULT_RETRIEVE_TOP_K),
            query_extraction_model=self.model,
        )
        hyperedges = [
            self._public_hyperedge(edge)
            for edge in result.get("hyperedges", [])[:top_k]
            if isinstance(edge, Mapping)
        ]
        nodes = [
            self._public_node(node)
            for node in result.get("nodes", [])[:top_k]
            if isinstance(node, Mapping)
        ]
        return {
            "tool": "retrieve",
            "summary": f"Retrieved {len(hyperedges)} hyperedges for focused query: {query}",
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
        requested_edge_ids = _string_list(
            arguments.get("hyperedge_ids")
            or arguments.get("edge_ids")
            or arguments.get("hyperedges")
            or []
        )
        seed_edge_ids = requested_edge_ids[:1]
        ignored_edge_ids = requested_edge_ids[1:]
        seed_node_ids = _string_list(arguments.get("node_ids") or arguments.get("nodes") or [])
        seed_evidence_ids = _string_list(
            arguments.get("evidence_block_ids")
            or arguments.get("evidence_ids")
            or arguments.get("crops")
            or []
        )
        page_numbers = [
            int(item)
            for item in _string_list(arguments.get("page_numbers") or arguments.get("pages") or [])
            if str(item).isdigit()
        ]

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
                    next_scores[vertex] = next_scores.get(vertex, 0.0) + damping * dangling_mass * weight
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
        question = str(arguments.get("question") or arguments.get("query") or "").strip()
        focus = str(arguments.get("focus") or arguments.get("reason") or "").strip()
        max_crops = _positive_int(arguments.get("max_crops"), DEFAULT_CROP_LIMIT)
        requested_edge_ids = _string_list(
            arguments.get("hyperedge_ids")
            or arguments.get("edge_ids")
            or arguments.get("hyperedges")
            or []
        )
        requested_evidence_ids = _string_list(
            arguments.get("evidence_block_ids")
            or arguments.get("evidence_ids")
            or arguments.get("crop_ids")
            or []
        )
        candidates = self._crop_candidates(
            hyperedge_ids=requested_edge_ids,
            evidence_block_ids=requested_evidence_ids,
            max_crops=max_crops,
        )
        if not candidates:
            return {
                "tool": "crops",
                "summary": "No inspectable visual crop was available for the requested IDs.",
                "data": {
                    "request": {
                        "hyperedge_ids": requested_edge_ids,
                        "evidence_block_ids": requested_evidence_ids,
                    },
                    "inspected_crops": [],
                },
            }

        prompt = _build_crop_prompt(
            question=question,
            focus=focus,
            crops=[self._public_evidence_block(block) for block in candidates],
            linked_hyperedges=[
                self._public_hyperedge(self.hyperedge_by_id[edge_id])
                for block in candidates
                for edge_id in self.evidence_to_edge_ids.get(block.id, [])
                if edge_id in self.hyperedge_by_id
            ],
        )
        try:
            analysis = call_llm_text(
                _llm_request(
                    model=self.model,
                    system_prompt=CROP_SYSTEM_PROMPT,
                    content=_multimodal_content(prompt, candidates),
                ),
                stage="generate_crops_tool",
                context={
                    "question": question,
                    "crop_ids": [block.id for block in candidates],
                },
            )
            error = ""
        except Exception as exc:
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
                    "hyperedge_ids": requested_edge_ids,
                    "evidence_block_ids": requested_evidence_ids,
                    "focus": focus,
                },
                "inspected_crops": inspected,
                "analysis": analysis,
                "error": error,
            },
        }

    def _crop_candidates(
        self,
        *,
        hyperedge_ids: Sequence[str],
        evidence_block_ids: Sequence[str],
        max_crops: int,
    ) -> list[EvidenceBlock]:
        ids: list[str] = []
        for evidence_id in evidence_block_ids:
            if evidence_id not in ids:
                ids.append(evidence_id)
        for edge_id in hyperedge_ids:
            edge = self.hyperedge_by_id.get(edge_id, {})
            edge_type = str(edge.get("type", "")).casefold()
            if edge_type and edge_type not in VISUAL_HYPEREDGE_TYPES:
                continue
            for evidence_id in self.edge_to_evidence_ids.get(edge_id, []):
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
            if len(output) >= max_crops:
                break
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


def _orchestrator_decision(
    *,
    question: str,
    state: Mapping[str, Any],
    model: str,
    max_steps: int,
    step_index: int,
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
    except Exception as exc:
        decision = _fallback_orchestrator_decision(state, error=str(exc))
    return _normalize_orchestrator_decision(decision)


def _fallback_orchestrator_decision(state: Mapping[str, Any], *, error: str) -> dict[str, Any]:
    if not state.get("observations"):
        return {
            "action": "tool_calls",
            "tool_calls": [
                {
                    "tool": "retrieve",
                    "arguments": {"query": state.get("question", ""), "top_k": DEFAULT_RETRIEVE_TOP_K},
                    "reason": f"Fallback after orchestrator error: {error}",
                }
            ],
            "final_answer": "",
            "reason": "Fallback retrieve because no observations exist.",
        }
    return {
        "action": "final_answer",
        "tool_calls": [],
        "final_answer": "",
        "reason": f"Fallback final synthesis after orchestrator error: {error}",
    }


def _normalize_orchestrator_decision(decision: Mapping[str, Any]) -> dict[str, Any]:
    action = str(decision.get("action", "")).strip()
    if action not in {"tool_calls", "final_answer"}:
        action = "tool_calls"
    return {
        "action": action,
        "tool_calls": list(decision.get("tool_calls", []) or []),
        "final_answer": str(decision.get("final_answer", "") or "").strip(),
        "reason": str(decision.get("reason", "") or "").strip(),
    }


def _normalize_tool_calls(raw_calls: Any, *, max_calls: int) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
        return []
    output: list[dict[str, Any]] = []
    for raw in raw_calls:
        if not isinstance(raw, Mapping):
            continue
        tool = str(raw.get("tool", "")).strip()
        if tool not in {"retrieve", "expand", "crops"}:
            continue
        arguments = raw.get("arguments", {})
        if not isinstance(arguments, Mapping):
            arguments = {}
        output.append(
            {
                "tool": tool,
                "arguments": dict(arguments),
                "reason": str(raw.get("reason", "") or "").strip(),
            }
        )
        if len(output) >= max(1, int(max_calls)):
            break
    return output


def _fallback_tool_calls(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not state.get("observations"):
        return [
            {
                "tool": "retrieve",
                "arguments": {"query": state.get("question", ""), "top_k": DEFAULT_RETRIEVE_TOP_K},
                "reason": "No observations are available yet.",
            }
        ]
    return []


def _synthesize_final_answer(
    *,
    question: str,
    state: Mapping[str, Any],
    model: str,
) -> str:
    prompt = "\n".join(
        [
            "---Question---",
            question,
            "",
            "---Accumulated Observations---",
            _format_observations(state.get("observations", [])),
            "",
            "---Instructions---",
            "Answer from the observations only. If evidence is insufficient, say what is missing.",
        ]
    )
    try:
        return call_llm_text(
            _llm_request(
                model=model,
                system_prompt=FINAL_SYNTHESIS_SYSTEM_PROMPT,
                content=prompt,
            ),
            stage="generate_final_synthesis",
            context={"question": question},
        ).strip()
    except Exception as exc:
        if not state.get("observations"):
            return f"Unable to answer because no evidence was gathered: {exc}"
        return "The gathered evidence is insufficient to answer confidently."


def _finalize_answer(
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
            crop_id for crop_id in _string_list(payload.get("show_crop_ids", [])) if crop_id in allowed_ids
        ]
    except Exception:
        answer = draft_answer.strip()
        selected_ids = [crop_id for crop_id in draft_ids if crop_id in allowed_ids]

    marker_ids = [crop_id for crop_id in _show_crop_ids_from_text(answer) if crop_id in allowed_ids]
    selected_ids = _unique([*selected_ids, *marker_ids])
    answer = _ensure_selected_crop_markers(answer, selected_ids)
    selected_ids = [crop_id for crop_id in selected_ids if crop_id in _show_crop_ids_from_text(answer)]
    return {"answer": answer.strip(), "show_crop_ids": selected_ids}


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
    return "\n".join(
        [
            "---User query---",
            question,
            "",
            "---Loop state---",
            f"step={step_index}/{max_steps}",
            f"known_hyperedge_ids={state.get('known_hyperedge_ids', [])}",
            f"known_node_ids={state.get('known_node_ids', [])}",
            f"known_evidence_block_ids={state.get('known_evidence_block_ids', [])}",
            "",
            "---Previous tool calls---",
            _format_tool_call_history(state.get("tool_calls", [])),
            "",
            "---Accumulated observations---",
            _format_observations(state.get("observations", [])),
            "",
            "---Return JSON only---",
        ]
    )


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
            "Inspect the attached crop images. Return a concise observation grounded in the crops.",
        ]
    )


def _format_tool_call_history(raw_calls: Sequence[Mapping[str, Any]]) -> str:
    if not raw_calls:
        return "- none"
    lines = []
    for call in raw_calls[-12:]:
        lines.append(
            f"- {call.get('id', '?')} {call.get('tool', '')} "
            f"args={_json_preview(call.get('arguments', {}), limit=500)}"
        )
    return "\n".join(lines)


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
        "graph_engine": "dynamic_mcp_orchestrator",
        "flow": flow,
        "steps": state.get("steps", []),
        "orchestrator_decisions": state.get("orchestrator_decisions", []),
        "tool_calls": state.get("tool_calls", []),
        "observations": state.get("observations", []),
        "known_hyperedge_ids": state.get("known_hyperedge_ids", []),
        "known_node_ids": state.get("known_node_ids", []),
        "known_evidence_block_ids": state.get("known_evidence_block_ids", []),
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
    if tool == "retrieve":
        query = str(
            arguments.get("query")
            or arguments.get("focused_query")
            or arguments.get("question")
            or ""
        ).strip()
        if query:
            details.append(f"query={_compact_inline(query, 180)}")
        if arguments.get("top_k") is not None:
            details.append(f"top_k={arguments.get('top_k')}")
    elif tool == "expand":
        _append_ids_detail(details, "node_ids", arguments.get("node_ids") or arguments.get("nodes"))
        _append_ids_detail(
            details,
            "hyperedge_ids",
            arguments.get("hyperedge_ids")
            or arguments.get("edge_ids")
            or arguments.get("hyperedges"),
        )
        _append_ids_detail(
            details,
            "evidence_block_ids",
            arguments.get("evidence_block_ids")
            or arguments.get("evidence_ids")
            or arguments.get("crops"),
        )
        _append_ids_detail(details, "pages", arguments.get("page_numbers") or arguments.get("pages"))
        if arguments.get("limit") is not None:
            details.append(f"limit={arguments.get('limit')}")
    elif tool == "crops":
        _append_ids_detail(
            details,
            "evidence_block_ids",
            arguments.get("evidence_block_ids")
            or arguments.get("evidence_ids")
            or arguments.get("crop_ids"),
        )
        _append_ids_detail(
            details,
            "hyperedge_ids",
            arguments.get("hyperedge_ids")
            or arguments.get("edge_ids")
            or arguments.get("hyperedges"),
        )
        focus = str(arguments.get("focus") or arguments.get("reason") or "").strip()
        if focus:
            details.append(f"focus={_compact_inline(focus, 180)}")
        if arguments.get("max_crops") is not None:
            details.append(f"max_crops={arguments.get('max_crops')}")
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
        hyperedges = [edge for edge in data.get("hyperedges", []) or [] if isinstance(edge, Mapping)]
        nodes = [node for node in data.get("nodes", []) or [] if isinstance(node, Mapping)]
        details.append(f"retrieved hyperedges={len(hyperedges)}, nodes={len(nodes)}")
        _append_ids_detail(
            details,
            "hyperedge_ids",
            [edge.get("hyperedge_id", "") for edge in hyperedges],
        )
        _append_ids_detail(details, "node_ids", [node.get("node_id", "") for node in nodes])
    elif tool == "expand":
        request = data.get("request", {})
        if isinstance(request, Mapping):
            _append_ids_detail(details, "expanded_from_nodes", request.get("node_ids"))
            _append_ids_detail(details, "expanded_from_hyperedges", request.get("hyperedge_ids"))
            _append_ids_detail(details, "expanded_from_evidence", request.get("evidence_block_ids"))
            _append_ids_detail(details, "pages", request.get("page_numbers"))
        hyperedges = [edge for edge in data.get("hyperedges", []) or [] if isinstance(edge, Mapping)]
        nodes = [node for node in data.get("nodes", []) or [] if isinstance(node, Mapping)]
        evidence_blocks = [
            block for block in data.get("evidence_blocks", []) or [] if isinstance(block, Mapping)
        ]
        details.append(
            f"expanded hyperedges={len(hyperedges)}, nodes={len(nodes)}, evidence_blocks={len(evidence_blocks)}"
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


def _has_expand_seed(arguments: Mapping[str, Any]) -> bool:
    seed_keys = [
        "hyperedge_ids",
        "edge_ids",
        "hyperedges",
        "node_ids",
        "nodes",
        "evidence_block_ids",
        "evidence_ids",
        "crops",
        "page_numbers",
        "pages",
    ]
    return any(_string_list(arguments.get(key)) for key in seed_keys)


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


def _json_preview(value: Any, *, limit: int) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2)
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
