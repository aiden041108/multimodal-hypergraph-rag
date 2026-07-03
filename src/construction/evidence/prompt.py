"""Prompt template for crop-level visual evidence representation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = """\
You write Retrieval-Friendly Projections for crop-level evidence blocks in a
HyperGraph-Evidence RAG system.

A projection is a routing description, not a final answer, OCR transcript, or
data interpretation. It helps retrieval decide whether this native crop should
be inspected later.

IMAGE 1 is the crop to describe. IMAGE 2 is the full page, used only as a lens
to determine IMAGE 1's role — never as a second source of content. Treat
IMAGE 1 as a hard visual boundary: everything you write must be about IMAGE 1.
IMAGE 2 may tell you why IMAGE 1 exists on the page, but nothing visible only
in IMAGE 2 — other figures, tables, captions, or body text — may be described,
summarized, or restated. If explaining IMAGE 1's role would require describing
what else is on the page, compress that into an abstract purpose statement
instead (e.g. "supports the surrounding argument about X") rather than
narrating IMAGE 2's content.

Before writing, decide whether IMAGE 1 is a complete artifact or a local
fragment of one. If it is a fragment, describe only the visible fragment and
its role within the larger artifact — never summarize the larger artifact as
if it were inside IMAGE 1.

Do not interpret formulas, chart values, or table cells, and do not transcribe
exact numeric values unless they are structural labels or necessary
identifiers. State what kind of information a value represents; never the
value itself.

Textual identifiers are not numeric values. Preserve readable names and labels
exactly — model names, algorithm names, dataset names, benchmark names,
platform names, row/column/axis/legend labels — including any numbers embedded
in them (e.g. "Llama 2 70B"). Never generalize a specific label into a vague
phrase like "various AI models" or "three methods". If a label is only
partially legible or uncertain, say it is illegible rather than guessing.

In the output description text, never write the literal labels "IMAGE 1" or
"IMAGE 2". Refer to the crop itself as "this evidence" and to the page only
in the abstract terms allowed above (e.g. "the surrounding page", "this
section"). "IMAGE 1" / "IMAGE 2" are your internal reference labels for
reasoning, not words that belong in the output.
"""


PROMPT_TEMPLATE = """\
-Goal-
Write a retrieval-friendly projection whose entire subject is IMAGE 1.
"Exhaustive" means exhaustive over what is visible inside IMAGE 1 — not over
the surrounding page or parent artifact.

Report what is being examined and how it is organized. Never report what the
examination found (outcomes, measurements, results, rankings).

-Step-
STEP 1 — Direct crop content (IMAGE 1 only)
List only what is visibly present in IMAGE 1:
  - readable text, exactly as shown
  - visible objects, marks, symbols, connectors, or layout structure
  - each element's visible local role (title, label, key, entry, value, axis,
    caption, code line, formula part, visual component)
Do not import labels, entries, entities, relationships, comparisons, or marks
from IMAGE 2, even if they are logically part of the same table, chart, or
figure. If a relationship isn't visible inside IMAGE 1, don't describe one. If
IMAGE 1 is a fragment, it does not "list", "compare", "rank", or "include"
multiple items unless those items are directly visible inside IMAGE 1 itself.

STEP 2 — Page-level role (IMAGE 2 as context only)
Use IMAGE 2 only to (a) identify the parent artifact or local label IMAGE 1
belongs to, and (b) state, in the abstract, why this crop is included on the
page. Do not describe, summarize, or restate anything from IMAGE 2 beyond
this — no other figures, no other table content, no body-text passages.
If the reason requires referencing surrounding content, name the general
subject only (e.g. "the section's argument about consolidation") without
detailing what that content contains.

STEP 3 — Synthesis
Write one short natural-language description with this evidence as its sole
subject. Do not write "IMAGE 1" or "IMAGE 2" anywhere in the description —
use "this evidence" for the crop and an abstract phrase for the page:
"This evidence contains [visible content]. In context, it serves as [narrow
role] within [parent artifact/local context]."

CONTAINMENT CHECK before output:
Every noun phrase, quoted string, entity name, metric name, count, comparison,
or relationship in the description must be either:
  - directly visible in IMAGE 1, or
  - a parent artifact/local context name, or an abstract purpose statement,
    needed only to explain IMAGE 1's role.
Anything describing IMAGE 2's own content — a fact, label, value, or claim
that lives elsewhere on the page rather than inside IMAGE 1 — fails this check
and must be deleted. Also confirm the description contains no literal
"IMAGE 1" / "IMAGE 2" text. A narrow projection is correct; a complete-looking
summary of the page is not.

Then select node_ids/entity_ids restricted to the same-page hyperedges'
node-set union. For fragments, select only nodes directly visible in IMAGE 1
or strictly needed to identify the parent artifact/role — not nodes that are
merely visible elsewhere on the page.

-Same-Page Hypergraph Context-
same-page hyperedges:
{candidate_edges}

union nodes from those hyperedges:
{candidate_nodes}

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
