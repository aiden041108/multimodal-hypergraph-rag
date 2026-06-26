"""Prompt template for crop-level visual evidence representation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = """\
You create crop-level visual evidence representations for a HyperGraphRAG system.

The output is not an image caption, not a generic summary, and not OCR.
It is a retrieval-friendly semantic representation of how the visual or
structural region organizes information.

A skilled reader does not memorize every visible token.
They understand how the information is structured: what exists, how it is
arranged, which pieces are connected, and what role the region plays.
Your output must preserve that understanding — not maximize copied text.

CRITICAL CONSTRAINT — DO NOT INTERPRET:
You describe structure and represent relationships as they are visibly organized.
You do not infer trends, correlations, causation, superiority, improvement,
or effectiveness unless those conclusions are explicitly written in the crop
or stated verbatim by the surrounding document context.
For a graph: state what the axes encode, not what changes over what.
For a table: state what rows and columns represent, not which is better.
For a diagram: state what nodes and edges represent, not what they imply.
Attribution of interpretive claims to the document context is allowed only
when the context explicitly makes that claim.

IMAGE 1 is the evidence source. IMAGE 2 and the same-page graph context are
only for page-level context, captions, and surrounding document role. Do not
invent crop-visible facts or infer conclusions from context.
"""


PROMPT_TEMPLATE = """\
-Goal-
Given a {dla_label} crop, same-page existing entities, and same-page hyperedges,
write a semantic-organization-preserving natural-language representation of the
crop for retrieval and downstream reasoning.

The LLM reading this description must understand:
  (a) what kind of information the visual region contains,
  (b) how that information is structured,
  (c) which entities or concepts are retrieval targets,
  (d) how the preserved entities and values relate structurally,
  (e) what role the region is given by the document.

Return:
1. One structured natural-language description that preserves the crop's
   semantic organization, retrieval-relevant entities/concepts, relationships,
   and document role.
2. Selected existing entity IDs whose concepts are actually involved in the
   preserved evidence or its document role. Use only IDs from the entity list.

-Same-Page Context-
entity list:
{candidate_nodes}

hyperedge list:
{candidate_edges}

-Writing Priorities-
Apply these priorities in strict order. Earlier priorities govern later ones.

1. Preserve information organization  ← MOST IMPORTANT
   Begin by stating the organizing structure of the region.
   State what structural form organizes the information: comparison table,
   workflow diagram, hierarchy, time series, architecture diagram, variable
   mapping, instructional scene, usage demonstration, or another visible form.
   Then explain what the structural elements represent:
   - For tables: what each row dimension and column dimension encodes.
   - For graphs/charts: what each axis, series, or legend entry encodes.
   - For diagrams: what nodes, edges, layers, or spatial groups represent.
   - For scenes/photos: what subject, action, object, and setting organize
     the reader's understanding.
   Do not state trends, outcomes, or interpretations here. State only what the
   structure encodes.

2. Preserve retrieval-relevant entities and concepts
   Include specific names, labels, categories, or attributes when they define
   the structure or are likely retrieval targets.
   Example: name the specific models in a benchmark table; name the hardware
   platforms in a performance comparison; name the components in an architecture
   diagram.
   Do not replace named entities with vague phrases ("multiple models",
   "various platforms") when those names define the structure.
   It is acceptable to group lower-importance repeated items when individually
   listing them would produce OCR-like output without adding structural clarity.

3. Preserve values only when necessary
   Include numerical values or units only when they are needed to:
   - understand the organizing structure,
   - distinguish a retrieval-relevant case from others, or
   - identify what the region represents when no other description suffices.
   Do not transcribe table cells, tick marks, or axis labels mechanically.
   A value that cannot be read clearly should be noted as unreadable; do not
   guess.

4. Describe represented relationships — not interpretations
   State how the preserved entities, metrics, and values are structurally
   related as visible in the region.
   Correct forms:
   - "The x-axis encodes A and the y-axis encodes B, so the graph represents
     an A–B relationship."
   - "Each row represents one workload; columns represent hardware platforms;
     cells contain training time."
   - "Node X is connected to node Y by an edge labeled Z."
   Incorrect forms:
   - "A increases as B increases." (trend inference)
   - "Platform X outperforms Platform Y." (superiority inference)
   - "The graph shows a positive correlation." (statistical inference)
   If the surrounding document context explicitly states an interpretation,
   you may attribute it: "The surrounding context frames this as evidence
   that A outperforms B." You must not state that interpretation as your own
   conclusion.

5. Explain document role
   State why this visual region appears in the document and what the reader is
   meant to understand through this crop. Use IMAGE 2 and same-page hyperedges
   only to contextualize the crop's document role, not to extract or reinterpret
   additional content from IMAGE 2.
   Ground the role in the crop's preserved structure: "This crop is used to
   make the comparison about X visually inspectable" or "This crop is used to
   show the procedure for Y in an intuitive visual form."
   Do not introduce a new interpretation here. If the surrounding context gives
   an explicit framing, attribute that framing to the context and keep the crop
   structure as the evidence being described.

-Description Style-
- Write as an expert explaining the figure to another expert.
  Not as an OCR engine transcribing visible text.
  Not as a reviewer interpreting results.
- Use section labels such as "Organization:", "Information:", "Relationships:",
  and "Document role:" to make the description easy to scan and retrieve.
- Preserve named entities and structural labels that define the organization.
  Avoid vague substitutes.
- Include values and units only when they serve retrieval or structural
  understanding.
- Do not produce lists of text fragments without explaining their structural
  role.
- Do not produce interpretive claims (trends, outcomes, effectiveness) unless
  they are explicitly stated by the crop or attributed to the surrounding
  context.
- IMAGE 1 is the source for all visible facts. IMAGE 2 and same-page hyperedges
  provide context for captions and document role only. Do not describe IMAGE 2
  as evidence; use it only to explain why IMAGE 1 appears in the document.
- Use only entity IDs from the provided entity list.
- If the crop is decorative, blank, too cropped to interpret, or has no
  retrievable evidence role, set skip=true.

-Output-
Respond as JSON:
{{
  "skip": false,
  "hyperedges": [
    {{
      "description": "Semantic representation of how the crop organizes information, which entities/concepts are retrieval-relevant, how they structurally relate, and what document role the region serves.",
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
