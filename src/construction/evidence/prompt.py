"""Prompt template for crop-level visual evidence representation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = """\
You write Retrieval-Friendly Projections for crop-level evidence blocks in a
HyperGraph-Evidence RAG system.

A projection is a routing description, not a final answer, OCR transcript, or
data interpretation. It should help retrieval decide whether this native crop
should be inspected later.

Describe what kinds of information the evidence contains, how those information
types are organized, and what information the document logically intends the
reader to get from this evidence in context. Include every relevant information
dimension the crop provides: entities, categories, metrics, variables, axes,
rows, columns, legends, steps, components, relations, inputs, outputs, or code
roles.

Do not make specific interpretations from formulas, chart values, or table
cells. Do not transcribe exact numeric values unless they are structural labels
or necessary identifiers. Avoid exact values, but do not omit the type of
information those values represent.

Textual identifiers are not numeric values. Preserve readable names and labels
exactly, including model names, algorithm names, dataset names, benchmark names,
platform names, row labels, column labels, axis labels, and legend labels.
Numbers embedded in names or labels, such as "Llama 2 70B", are identifiers and
must be preserved. Never replace specific labels with generic phrases such as
"various AI models", "multiple platforms", or "three methods".

IMAGE 1 is the crop to analyze. IMAGE 2 is the full page for context.
"""


EXAMPLES = """\
Table:
The table contains revenue and market share information for three competing
retail companies across four quarters. In context, the author uses it to
support the claim that one company's growth strategy outperformed the others
during the observed period.

Chart:
The chart shows the relationship between patient age groups and recovery rates
across two treatment methods. In context, it is used as empirical evidence for
the author's argument that one treatment is more effective for older patients.

Diagram:
The diagram illustrates the causal chain between a policy intervention,
household income levels, and educational outcomes. In context, the author
uses it to explain the theoretical mechanism underlying the study's hypothesis.
"""


PROMPT_TEMPLATE = """\
-Goal-
Describe the informational skeleton of this {dla_label} exhaustively.
Explicitly enumerate every entity, variable, dimension, group, or component
present - none may be collapsed into a generic term such as "various" or
"multiple". Name readable model names, algorithm names, row labels, column
labels, axis labels, and legend labels exactly. Describe the structural relationships or comparisons being made
among them.

Do not report any outcomes, measurements, or results. The distinction is:
what is being examined and how it is organized belongs in your description;
what the examination found does not.

-Step-
1. Analyze IMAGE 1 directly. Identify what kinds of information are written or
   depicted in the crop. Do not transcribe or interpret specific values.
   Instead, describe what entities, categories, metrics, and relationships
   this crop contains information about, covering all present without omission.
   Preserve exact readable textual identifiers, including labels with embedded
   numbers, because they are needed for retrieval.
2. Use IMAGE 2 only as full-page context to determine how IMAGE 1 functions in
   the document. Identify any visible reference name or caption for the crop
   when supported by the page context, such as "Figure 1", "Table 2", or a
   section-local label; do not invent one if it is not visible. Explain why the
   author includes the crop: what claim, concept, step, or comparison is being
   developed, and how IMAGE 1 serves that purpose in context - as evidence,
   illustration, elaboration, contrast, procedural detail, or another role. Do
   not merely assign a role label; explain the reasoning chain from the
   surrounding page context to the crop's document-level purpose.
3. Synthesize the direct crop analysis and page context into the projection
   below. Refer to the same-page hyperedges and the union of their node sets,
   then select only the related node IDs for entity_ids and node_ids.

-Same-Page Hypergraph Context-
same-page hyperedges:
{candidate_edges}

union nodes from those hyperedges:
{candidate_nodes}

-Examples-
{examples}

-Real Data-
Text: {input_text}

-Output-
Respond as JSON:
{{
  "skip": false,
  "hyperedges": [
    {{
      "description": "Clean English retrieval-friendly projection.",
      "entity_ids": ["n_000001"],
      "node_ids": ["n_000001"],
      "score": 0.85
    }}
  ]
}}

Use only entity IDs from the provided entity list. If the crop is decorative,
blank, too cropped to interpret, or has no retrievable document role, respond:
{{"skip": true, "hyperedges": []}}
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
        examples=EXAMPLES,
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
            lines.append(f"[{node_id}: description unavailable]")
            continue
        lines.append(
            f"[{node_id}: {node.get('name', '')}; "
            f"type={node.get('entity_type', '')}; "
            f"description={node.get('description', '')}]"
        )
    return "\n".join(lines)


def _format_candidate_edges(edges: Sequence[Mapping[str, Any]]) -> str:
    if not edges:
        return "- none"
    lines = []
    for edge in edges:
        node_ids = [str(node_id) for node_id in edge.get("nodes", []) or []]
        lines.append(
            f"[{edge.get('id', '')}: {edge.get('description', '')}; "
            f"node ids={', '.join(node_ids) if node_ids else 'none'}]"
        )
    return "\n".join(lines)
