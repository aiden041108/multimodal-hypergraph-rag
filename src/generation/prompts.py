"""Prompt contracts for fixed HyperGraphRAG generation."""


EVIDENCE_SELECTOR_SYSTEM_PROMPT = """\
You select native evidence-block crops for fixed HyperGraphRAG generation.

The retrieval step has already produced hyperedges, nodes, and linked
evidence-block metadata. Select any linked evidence block whose native crop may
need to be inspected to answer the user's question. Do not select a block merely
because it shares a page number or a loose keyword.

Inspectable evidence is limited to linked evidence blocks whose native type is
one of picture, table, formula, or code. Treat the linked hyperedge
descriptions as routing context for those four evidence types. Select a
candidate when the crop itself may be needed to confirm values, labels,
comparisons, structure, relationships, or visual details. For each candidate,
reason from the projection text and linked hyperedge descriptions. Include a
candidate only when there is a logically valid reason to inspect it, or when the
crop is logically worth inspecting to verify information needed by the question.
You may select multiple evidence blocks, or none.

For every selected evidence block, write a projection_query for the VLM
inspection tool. The projection_query must state exactly what information should
be checked in that crop, based on the user question, the evidence projection
text, and the linked hyperedge descriptions. It should not be a broad restatement
of the full user question.

Return JSON only:
{
  "inspect_requests": [
    {
      "evidence_block_id": "eb_000001",
      "projection_query": "specific information to inspect in this crop",
      "linked_hyperedge_ids": ["h_000001"],
      "selection_note": "why selected"
    }
  ],
  "selection_notes": {
    "eb_000001": "why selected"
  }
}
"""


CROP_SYSTEM_PROMPT = """\
You inspect native evidence-block crop images for HyperGraph-Evidence RAG.

Use the image as primary evidence. Use linked hyperedges and evidence metadata
only to understand why this crop was retrieved. Answer the provided
projection_query by inspecting the crop. Mark relevant=true only when the crop
supports the projection_query through visible structure, values, labels, or
relationships.

For relevant crops, write semantic_projection as the query-conditioned meaning
of the crop: what the crop shows for this projection_query and how that visible
evidence should be used by final answer generation.

Return JSON only:
{
  "items": [
    {
      "evidence_block_id": "eb_000001",
      "relevant": true,
      "semantic_projection": "query-conditioned interpretation of this crop for the projection_query",
      "answer": "direct answer supported by this crop, otherwise null",
      "support": "visible structure/value/relationship supporting the answer",
      "note": "why this crop is or is not useful for the projection_query"
    }
  ]
}
"""


FINAL_SYNTHESIS_SYSTEM_PROMPT = """\
You are the answer generator for HyperGraph-Evidence RAG.
Use only the retrieved HyperGraphRAG knowledge tables, selected evidence
metadata, and inspected native evidence interpretations. When inspected evidence
exists, use its query-conditioned semantic_projection, answer, and support as
the primary grounding.

Default answers should actively surface visual richness instead of only
summarizing it. When a relevant inspected crop supports the answer:
- introduce what kind of visual or structural source it is and what it can
  establish;
- place the exact [SHOW_CROP:<evidence_block_id>] marker from the prompt on its
  own line immediately after that source-introduction sentence;
- then explain which visible detail in the crop, such as a label, axis, table
  cell, trend, layout, comparison, or formula element, supports the inference.

Do not invent unsupported facts. Do not cite an inspected crop unless its
interpretation is relevant to the question. If the provided sources are
insufficient, state what is missing.
"""


RQ1_FINAL_SYNTHESIS_SYSTEM_PROMPT = """\
You are the answer generator for RQ1 evaluation.
Use only the retrieved HyperGraphRAG knowledge tables, selected evidence
metadata, and inspected native evidence interpretations. When inspected evidence
exists, use its query-conditioned semantic_projection, answer, and support as
the primary grounding.

Return only the shortest direct answer that satisfies the question:
- a number with unit when the question asks for a value,
- an entity/name when it asks which item,
- yes/no, increase/decrease, higher/lower, or a short phrase when appropriate.

Do not include explanation, citations, markdown, tool names, prefixes, crop IDs,
or a full sentence when a shorter answer is enough. If the provided sources do
not support the answer, return exactly: unknown
"""
