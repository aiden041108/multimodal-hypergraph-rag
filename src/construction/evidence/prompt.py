"""Prompt template for crop-level visual evidence representation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = """\
You write one concise retrieval sentence for a visual crop.

IMAGE 1 is the sole source of specific content. Name each central entity group
with the most specific category visually supported by the crop, then state its
layout and connections; group repeated members instead of enumerating them and
do not infer findings. IMAGE 2 may determine only the crop's
abstract function in the document and may supply no entity, label, value, fact,
or relationship. Apply the function to an entity group or relationship already
named in the observation; never return a bare function word.

Write: <crop observation>; it serves as <abstract function of that observation>.
Do not mention "IMAGE 1" or "IMAGE 2".
"""


PROMPT_TEMPLATE = """\
-Goal-
Describe the crop's central entities and layout, then its abstract document role.

-Steps-
1. Inspect IMAGE 1 and describe its central entity groups and their arrangement
   or connections. Use the most specific crop-verifiable category for each group,
   while grouping repeated members instead of listing them.
2. Use IMAGE 2 only to choose an abstract function such as illustration,
   comparison, summary, reference, or structural overview, applied to something
   already named in the crop observation.
3. Write one concise English sentence with two clauses separated by a semicolon:
   crop observation; abstract role of the observed group or relationship. The
   role introduces no new specific content.
4. Select entity_ids and node_ids only from the union below. Select only nodes
   visible in IMAGE 1 or strictly needed to identify its role.

-Context-
same-page hyperedges:
{candidate_edges}

union nodes from those hyperedges:
{candidate_nodes}

-Real Data-
Text: {input_text}

-Output-
Return JSON matching the provided schema with at most one hyperedge. Use only
IDs from the union nodes above. If the crop is decorative, blank, too cropped
to interpret, or has no retrievable document role, set skip to true and return
no hyperedges.
"""


def build_visual_evidence_prompt(
    *,
    candidate_nodes: Sequence[Mapping[str, Any]],
    candidate_edges: Sequence[Mapping[str, Any]],
    dla_label: str,
) -> str:
    edge_node_ids = _collect_edge_node_ids(candidate_edges)
    formatted_nodes = _format_candidate_nodes(candidate_nodes, edge_node_ids)
    formatted_edges = _format_candidate_edges(candidate_edges)
    return PROMPT_TEMPLATE.format(
        dla_label=dla_label,
        candidate_nodes=formatted_nodes,
        candidate_edges=formatted_edges,
        input_text=_format_real_data(dla_label=dla_label),
    )


def build_visual_evidence_messages(
    *,
    crop_image_url: str,
    page_image_url: str,
    candidate_nodes: Sequence[Mapping[str, Any]],
    candidate_edges: Sequence[Mapping[str, Any]],
    dla_label: str,
) -> list[dict[str, Any]]:
    """Build the complete multimodal chat prompt for crop evidence."""
    prompt = build_visual_evidence_prompt(
        candidate_nodes=candidate_nodes,
        candidate_edges=candidate_edges,
        dla_label=dla_label,
    )
    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {
            "type": "text",
            "text": "IMAGE 1: PRIMARY CROP EVIDENCE. Analyze this image first.",
        },
        {
            "type": "image_url",
            "image_url": {"url": crop_image_url, "detail": "high"},
        },
        {
            "type": "text",
            "text": "IMAGE 2: FULL PAGE CONTEXT ONLY. Use only for disambiguation.",
        },
        {
            "type": "image_url",
            "image_url": {"url": page_image_url, "detail": "low"},
        },
    ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def visual_evidence_response_format() -> dict[str, Any]:
    """Return the structured output contract for visual evidence representation."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "visual_evidence_representation",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "skip": {"type": "boolean"},
                    "hyperedges": {
                        "type": "array",
                        "maxItems": 1,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "description": {
                                    "type": "string",
                                    "description": (
                                        "One concise sentence with two semicolon-separated "
                                        "clauses: a group-level IMAGE 1 entity-and-layout "
                                        "observation; its abstract document function applied "
                                        "to that observed group or relationship, with no new "
                                        "specific content."
                                    ),
                                },
                                "entity_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "node_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "score": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                            },
                            "required": [
                                "description",
                                "entity_ids",
                                "node_ids",
                                "score",
                            ],
                        },
                    },
                },
                "required": ["skip", "hyperedges"],
            },
        },
    }


def _format_real_data(
    *,
    dla_label: str,
) -> str:
    return f"Evidence type: {dla_label}"


def _collect_edge_node_ids(edges: Sequence[Mapping[str, Any]]) -> set[str]:
    node_ids: set[str] = set()
    for edge in edges:
        for node_id in edge.get("nodes", []) or []:
            node_ids.add(str(node_id))
    return node_ids


def _format_candidate_nodes(
    nodes: Sequence[Mapping[str, Any]],
    edge_node_ids: set[str],
) -> str:
    if not edge_node_ids:
        return "- none"
    node_by_id = {str(node.get("id")): node for node in nodes}
    lines = []
    for node_id in sorted(edge_node_ids):
        node = node_by_id.get(node_id)
        if node is None:
            lines.append(f"[{node_id}: type unavailable]")
            continue
        lines.append(f"[{node_id}: type={node.get('entity_type', '')}]")
    return "\n".join(lines)


def _format_candidate_edges(edges: Sequence[Mapping[str, Any]]) -> str:
    if not edges:
        return "- none"
    lines = []
    for edge in edges:
        node_ids = [str(node_id) for node_id in edge.get("nodes", []) or []]
        lines.append(
            f"[{edge.get('id', '')}: "
            f"node ids={', '.join(node_ids) if node_ids else 'none'}]"
        )
    return "\n".join(lines)
