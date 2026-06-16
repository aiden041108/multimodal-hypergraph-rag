"""Prompt template for crop-level relational projection."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = """\
You perform crop-level Relational Projection for a HyperGraphRAG system.
You create retrieval/routing metadata for a visual or structural artifact.
You do not create new entities and you do not produce the final answer-time
interpretation of the artifact.
"""


PROMPT_TEMPLATE = """\
-Goal-
Given a {dla_label} crop, same-page existing entities, and same-page hyperedges, produce two things in one pass:
1. A compact representational projection: the low-cost hyperedge description that makes this crop retrievable.
2. Entity extraction by selection: choose only the existing entity IDs that are directly supported by the crop.

This stage must not create new entities. It must only reuse existing same-page entities.

-Evidence Priority-
1. IMAGE 1 is the crop and primary evidence source.
2. IMAGE 2 is the full page and context only. Use it only to disambiguate where the crop belongs.
3. Same-page graph context is only for choosing existing entities and understanding nearby hyperedges.

-Same-Page Context-
entity list:
{candidate_nodes}

hyperedge list:
{candidate_edges}

-Steps-
1. Inspect IMAGE 1. Identify its visible role: picture, table, formula, code fragment, schematic, leaderboard cell, diagram element, value, rank, symbol, label, row, column, or table region.
2. Select existing entities from the entity list. This is entity extraction by reuse, not entity generation.
3. Write a representational projection description for the crop. It should be compact retrieval metadata, not final interpretation.
4. For each projection, list entity_ids using only IDs from the entity list.
5. Assign score from 0.0 to 1.0 for direct visual support and relation clarity.

-Rules-
- Use ONLY entity IDs from entity list.
- Do NOT invent, rename, normalize, or generate entities.
- If a visible concept has no matching existing entity ID, describe the crop role but leave entity_ids empty.
- Do NOT link every same-page entity. Link only entities directly supported by IMAGE 1.
- Do NOT reconstruct rows, columns, values, labels, topology, or relations that are visible only in IMAGE 2.
- Do NOT infer final meaning from surrounding text. Query-time VLM reasoning will do that later if needed.
- If the artifact is decorative, blank, or unrelated to document evidence, set skip to true.

-Output-
Respond as JSON:
{{
  "skip": false,
  "hyperedges": [
    {{
      "description": "Compact representational projection of what the crop directly shows",
      "entity_ids": ["n_000001"],
      "node_ids": ["n_000001"],
      "score": 0.85
    }}
  ]
}}

If the artifact is decorative, blank, or has no document evidence role, respond:
{{"skip": true, "hyperedges": []}}
"""


def build_visual_evidence_prompt(
    *,
    candidate_nodes: Sequence[Mapping[str, Any]],
    candidate_edges: Sequence[Mapping[str, Any]],
    dla_label: str,
) -> str:
    return PROMPT_TEMPLATE.format(
        candidate_nodes=_format_candidate_nodes(candidate_nodes),
        candidate_edges=_format_candidate_edges(candidate_edges, candidate_nodes),
        dla_label=dla_label,
    )


def _format_candidate_nodes(nodes: Sequence[Mapping[str, Any]]) -> str:
    if not nodes:
        return "- none"
    lines = []
    for node in nodes:
        aliases = node.get("aliases") or []
        alias_text = f"; aliases={aliases}" if aliases else ""
        lines.append(
            f"- {node.get('id', '')}) {node.get('name', '')}"
            f"{alias_text}; type={node.get('entity_type', '')}; "
            f"description={node.get('description', '')}"
        )
    return "\n".join(lines)


def _format_candidate_edges(
    edges: Sequence[Mapping[str, Any]],
    nodes: Sequence[Mapping[str, Any]],
) -> str:
    if not edges:
        return "- none"
    node_by_id = {str(node.get("id")): node for node in nodes}
    lines = []
    for index, edge in enumerate(edges, start=1):
        connected = []
        for node_id in edge.get("nodes", []) or []:
            node = node_by_id.get(str(node_id))
            if node is None:
                connected.append(str(node_id))
            else:
                connected.append(f"{node_id} ({node.get('name', '')})")
        lines.append(
            f"he{index}) {edge.get('id', '')}: {edge.get('description', '')} "
            f"- connected nodes: {'; '.join(connected) if connected else 'none'}"
        )
    return "\n".join(lines)
