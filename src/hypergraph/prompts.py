"""Prompt templates for Semantic HyperGraph construction."""

from __future__ import annotations

from .models import HYPEREDGE_TYPES


SYSTEM_PROMPT = """You extract Semantic HyperGraphs from domain documents.

Represent important, complete knowledge fragments as hyperedges. A hyperedge
should describe one n-ary relational fact, requirement, rule, condition, or
procedure in natural language and connect every reusable node needed to
understand that fact.

Nodes are reusable participants or anchors, not complete claims. Prefer concise,
human-readable names and avoid over-fragmenting minor details.

Return only valid JSON.
"""


def build_extraction_prompt(page_number: int, source_id: str, text: str) -> str:
    hyperedge_types = " | ".join(sorted(HYPEREDGE_TYPES))

    return f"""Extract a concise Semantic HyperGraph fragment from this extracted document text.

Use the HyperGraphRAG idea: divide the text into complete knowledge segments.
Each segment becomes a natural-language hyperedge connecting all participating
entities. This preserves n-ary relations instead of reducing them to binary
triples.

Read the full provided text before extracting. Build hyperedges from complete
semantic units rather than isolated sentences or line fragments. Use nearby
context to decide where each semantic unit starts and ends.

Node vs hyperedge boundary:
- Put complete claims, requirements, rules, conditions, procedures, and
  cause-effect statements in the hyperedge description.
- Use nodes only for short reusable participants or anchors inside that
  description: objects, systems, named concepts, actions, properties, values,
  contexts, or states that may appear again elsewhere.
- Do not create a node whose name is just the whole relation with words such as
  requirement, rule, condition, effect, result, relationship, or dependency.
- Bad node: "reactor temperature rise requirement".
- Better hyperedge description: "Continued operation requires the reactor
  temperature to rise during warmup."
- Better nodes: "continued operation", "reactor", "temperature rise", "warmup".

Allowed hyperedge types:
{hyperedge_types}

Output JSON schema:
{{
  "hyperedges": [
    {{
      "type": "one allowed hyperedge type",
      "description": "short complete knowledge segment",
      "score": 0.0,
      "nodes": [
        {{
          "name": "short entity name",
          "aliases": ["alternate surface form"],
          "description": "short entity description",
          "score": 0.0
        }}
      ]
    }}
  ]
}}

Rules:
- Use only information grounded in the input text.
- Every hyperedge must connect at least two nodes.
- Prefer fewer, higher-quality hyperedges over many tiny facts.
- Keep node names canonical, short, and reusable across pages.
- If a phrase can stand alone as a full assertion, make it a hyperedge
  description, not a node.
- Put alternate spellings, abbreviations, and code-like variants in aliases.
- Use hyperedge score in the range 0.0 to 1.0 as the normalized completeness
  score of the semantic unit.
- Use node score in the range 0.0 to 1.0 as the normalized importance or
  extraction certainty of the node.
- Keep descriptions concise, complete, and human-readable.
- If the page contains no useful knowledge, return {{"hyperedges": []}}.

Source page: {page_number}
Source id: {source_id}

Text:
\"\"\"
{text}
\"\"\"
"""
