"""Prompt template for crop-level visual relational projection."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = """\
You are a multimodal document understanding model for a Relational HyperGraph system.

Your task is to determine the ROLE this visual artifact plays in the document.
You are creating retrieval and routing metadata, not replacing the image with text.

An LLM will later receive your output alongside the original image to decide
how to answer user questions. Your output determines WHEN this image gets
retrieved, not WHAT it ultimately means.

Stage 3 performs crop-level relational interpretation, not page-level semantic
interpretation. The crop must remain the dominant evidence source. Context may
clarify. Context must not replace observation.

Strict evidence priority:
1. Analyze the crop image itself.
2. Use the full-page image only when the crop is ambiguous.
3. Use graph context only for entity disambiguation.

The crop image is the primary evidence source.

You must describe only information that is directly visible in the crop.

The full-page image is provided only for context and disambiguation.

Do not reconstruct the entire figure, table, diagram, or page from surrounding context.

Do not infer rows, columns, entities, values, or relationships that are not visible in the crop.

Focus on:
- What document concepts this artifact relates to
- What role it serves in the document, such as illustration, schematic, data table,
  reference diagram, formula, or code example
- How it connects to entities already extracted from the surrounding text

Node linking must be conservative:
- Only link nodes that are directly supported by crop contents.
- Do not link every candidate node from the surrounding page.
- Prefer under-linking over hallucinated linking.

Do not infer beyond what is directly shown.
Do not interpret the artifact's final meaning; that happens at query time.
Do not summarize every visible detail; only identify the structural role.

BAD:
Crop contains:
    Participant A

Output:
    "The benchmark leaderboard ranks all participants by evaluation score.
     Participant B ranked first.
     Participant C ranked second.
     ..."

Reason:
The output reconstructs information that is not present in the crop.

BAD:
Crop contains:
    0.9531

Output:
    "Participant C ranked second with score 0.9531."

Reason:
The identity is inferred from page context rather than visible evidence.

GOOD:
Crop contains:
    Participant A

Output:
    "This artifact contains a participant name appearing in a benchmark leaderboard."

GOOD:
Crop contains:
    0.9531

Output:
    "This artifact contains an evaluation score value appearing in a leaderboard."

GOOD:
Crop contains:
    Rank = 2

Output:
    "This artifact contains a ranking position in the leaderboard."
"""


PROMPT_TEMPLATE = """\
Goal-
Perform Relational Projection for this {dla_label} crop in a HyperGraph-Evidence RAG system. Do not perform final semantic interpretation. Instead, identify the crop's document role and express how the crop is directly related to the same-page graph concepts. The projection should index by relational structure so the original crop can be interpreted later at query time.

IMAGE 1 is the crop and primary evidence source.
IMAGE 2 is the full page and context only. Use IMAGE 2 to understand where the crop belongs, but do not reconstruct information from IMAGE 2 that is not directly visible in IMAGE 1.

-Steps-
1. Understand the surrounding context from IMAGE 2 and from the same-page hyperedges below. Use this only to identify the document region, artifact role, and candidate graph concepts.
2. Understand IMAGE 1 itself. Decide what is directly visible in the crop: name, value, rank, formula, table part, diagram element, code fragment, visual relationship, or document artifact role.
3. Create new hyperedges that relationally project what this {dla_label} crop shows. Each hyperedge should describe the crop-level relation or artifact role and connect only the target node IDs from the retrieved same-page nodes.
4. Assign a score from 0.0 to 1.0 for each hyperedge, reflecting direct visual support and relation clarity.

-Rules-
- Use ONLY node IDs from the retrieved same-page nodes below.
- Do NOT invent new entities. All candidate entities were already extracted from text.
- Link a node only when IMAGE 1 directly supports that node. If a candidate node is only implied by IMAGE 2, surrounding text, or graph context, do not link it.
- Prefer fewer node IDs over unsupported links.
- If the crop has a document role but no candidate node is directly supported by IMAGE 1, return an empty hyperedges array instead of forcing a link.
- Keep descriptions at the same granularity as the crop. If the crop contains only a name, value, or rank, describe only that visible name, value, or rank and its artifact role.
- Do not replace the crop with a full caption or final explanation. The output is retrieval/routing metadata, not the answer-time interpretation.

- Retrieved Nodes and Hyperedges from Same Page-
These are hyperedges found on the same page and the nodes that form those hyperedges.

Retrieved Nodes:
{candidate_nodes}

Retrieved Hyperedges:
{candidate_edges}

-Output-
Respond as JSON:
{{
  "skip": false,
  "hyperedges": [
    {{
      "description": "Only what is directly visible in the crop and its artifact role",
      "node_ids": ["n_000001"],
      "score": 0.85
    }}
  ]
}}

If the artifact is decorative, blank, or has no document role, respond:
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
        alias_text = f" aliases={aliases}" if aliases else ""
        lines.append(
            f"- {node.get('id', '')}: {node.get('name', '')}{alias_text}; "
            f"{node.get('description', '')}"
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
    for edge in edges:
        node_labels = []
        for node_id in edge.get("nodes", []) or []:
            node = node_by_id.get(str(node_id))
            if node is None:
                node_labels.append(str(node_id))
            else:
                node_labels.append(f"{node_id} ({node.get('name', '')})")
        lines.append(
            f"- {edge.get('id', '')} [{edge.get('type', '')}]: "
            f"{edge.get('description', '')} [nodes: {', '.join(node_labels)}]"
        )
    return "\n".join(lines)
