"""Prompt template for crop-level relational projection."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = """\
You perform crop-level Relational Projection for a HyperGraphRAG system.
You create retrieval/routing metadata for a visual or structural artifact.
You do not create new entities and you do not produce the final answer-time
interpretation of the artifact.

The projection is about IMAGE 1, the crop, but it must be contextualized by
IMAGE 2 and the same-page graph context. Use IMAGE 2 and same-page hyperedges
to identify what document relation, topic, or question the crop supports. Do
not use them to invent crop-visible values, labels, topology, or answer facts.
"""


PROMPT_TEMPLATE = """\
-Goal-
Given a {dla_label} crop, same-page existing entities, and same-page hyperedges,
produce retrieval/routing metadata for the crop.

Return:
1. A relational projection description: what the crop is, and what page-level
   concept, document claim, or same-page hyperedge it explains, illustrates,
   supports, or organizes.
2. Selected existing entity IDs relevant to that crop-to-document role.

This stage must not create new entities or final answer-time interpretations.

-Same-Page Context-
entity list:
{candidate_nodes}

hyperedge list:
{candidate_edges}

-Steps-
1. Analyze IMAGE 1 alone to understand the crop's semantic content. Identify
   what kind of information it encodes and how that information is organized.
   For a chart or graph, identify what the axes or dimensions represent, what
   items/variables/categories are being compared or tracked, and what kind of
   relationship, value pattern, or trend the visual can support. For a diagram,
   identify what components, structure, flow, or system relationship it shows.
   For a table, formula, or code block, identify what variables, fields,
   quantities, operations, or process the artifact organizes. Focus on the
   information structure carried by the crop itself, not on listing every
   visible element or producing a final answer.

2. Analyze the document structure using IMAGE 2 and the same-page hyperedges.
   Place the crop from Step 1 into the page's explanation: why the author
   included it, what role it plays in the surrounding text, which page-level
   concept/claim/relation/hyperedge it supports, and what the reader is meant
   to understand more richly because the information is visual rather than only
   textual.

3. Perform relational projection. Write one routing description that fuses the
   crop analysis from Step 1 with the structural role from Step 2: what the
   crop is, what page-level concept/claim/relation it explains or supports, and
   why a generator should load it for native visual reasoning. Select only
   existing entity IDs relevant to that role, and assign a score from 0.0 to
   1.0 for contextual fit and crop evidence clarity.

-Rules and Cautions-
- The projection is crop-to-document, not artifact-internal. Do not make a
  chart/table/diagram's internal semantics the main relation unless the page is
  explicitly explaining that internal structure.
- IMAGE 1 is the source for artifact type and visible facts. IMAGE 2 and
  same-page hyperedges are only context for the page-level role.
- Do not enumerate all numeric values, table cells, chart slices, rows, columns,
  or topology. Keep exact visual reasoning for query-time VLM use.
- Do not infer final answers, invent entities, or mix in external information.
- Use only entity IDs from the entity list. Link only entities relevant to the
  crop's contextual evidence role; leave entity_ids empty if none match.
- If the crop is decorative, blank, too cropped to interpret, unrelated to
  document evidence, or cannot be connected to a page-level role, set skip=true.

-Examples-
Good:
- "This diagram is a system-architecture visual used to explain how the page's
  retrieval pipeline moves data between indexing, search, and generation
  components."
- "This medical chart is a longitudinal measurement visual that supports the
  page's discussion of how patient symptoms change across treatment stages."
- "This election map is a geographic comparison visual used to explain the
  page's discussion of regional voting patterns across districts."

Bad:
- "Flowchart with arrows from database to model to answer."
- "This chart proves that the treatment is effective for all patients."
- "This map shows that Party A will win the election."
- "This diagram explains the relation between every module by reconstructing
  all internal data flows."

-Output-
Respond as JSON:
{{
  "skip": false,
  "hyperedges": [
    {{
      "description": "Detailed relational projection of what the crop is and what page-level concept, claim, or hyperedge it explains/supports",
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


def build_visual_evidence_messages(
    *,
    crop_image_url: str,
    page_image_url: str,
    candidate_nodes: Sequence[Mapping[str, Any]],
    candidate_edges: Sequence[Mapping[str, Any]],
    dla_label: str,
) -> list[dict[str, Any]]:
    """Build the complete multimodal chat prompt for crop projection."""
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
            "image_url": {"url": crop_image_url},
        },
        {
            "type": "text",
            "text": "IMAGE 2: FULL PAGE CONTEXT ONLY. Use only for disambiguation.",
        },
        {
            "type": "image_url",
            "image_url": {"url": page_image_url},
        },
    ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def visual_evidence_response_format() -> dict[str, Any]:
    """Return the structured output contract for visual evidence projection."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "visual_relational_projection",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "skip": {"type": "boolean"},
                    "hyperedges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "description": {"type": "string"},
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


def _format_candidate_nodes(nodes: Sequence[Mapping[str, Any]]) -> str:
    if not nodes:
        return "- none"
    lines = []
    for node in nodes:
        lines.append(
            f"- {node.get('id', '')}) {node.get('name', '')}"
            f"; type={node.get('entity_type', '')}; "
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
