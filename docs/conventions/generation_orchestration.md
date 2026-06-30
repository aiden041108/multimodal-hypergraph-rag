# Generation Orchestration Convention

The active generation implementation is `src/generation/generate.py`.

All entry points reuse this pipeline:

- UI: `ui/app.py` -> `src.generation.answer.answer_question()`
- CLI: `python -m src.generation <corpus> <question>`
- RQ1: `src.evaluation.rq1.run` -> `generate_answer(..., answer_mode="rq1")`

## Loop Shape

Generation is a static semantic-query loop:

```text
query analyzer once -> retrieve/invest fixed semantic queries -> answer
```

The query analyzer runs once at the start. It creates a fixed list of semantic
queries. The loop must not split, merge, delete, or retarget those query texts.

Each semantic query has this shape:

```json
{
  "id": "q_001",
  "query": "conceptual evidence target",
  "state": "missing | dealing | complete",
  "completion_reason": "supported | exhausted | unresolved",
  "note": "logic-focused source support used by final answer",
  "retrieve_log": [],
  "crop_log": []
}
```

`retrieve_log` and `crop_log` are LLM-facing working memory only. When a query
becomes `complete`, those logs are cleared and the useful source logic is
compressed into `note`. Debug traces remain available in top-level
`tool_calls` and `observations`.

## Completion

`supported` means a hyperedge or inspected evidence block logically supports the
semantic query. The note must name the source IDs and explain why those sources
support the query.

`exhausted` means there is no remaining source-grounded retrieve query and no
retrieved inspectable evidence block left to inspect. The note must say what was
searched or inspected and why no grounded path remains.

Additional retrieve queries while `dealing` must be grounded in the fixed
semantic query or in observed hyperedge, node, evidence description, or crop
projection text. Ungrounded exploratory search is invalid.

## Tools

The source tools are:

`retrieve_hyperedge`:

```json
{
  "tool": "retrieve_hyperedge",
  "arguments": {
    "query_id": "q_001",
    "query": "source-grounded search query"
  }
}
```

The effective retrieve limit is always 20. The first retrieve for a semantic
query must use the fixed semantic query text.

`invest_evidence_block`:

```json
{
  "tool": "invest_evidence_block",
  "arguments": {
    "query_id": "q_001",
    "evidence_block_ids": ["eb_000123"],
    "projection_query": "short VLM interpretation perspective"
  }
}
```

Evidence block inspection is allowed only for evidence blocks that were linked
from a retrieved hyperedge, have an inspectable EvidenceBlock type, and have not
already been inspected for that semantic query.

`answer`:

```json
{"tool": "answer", "arguments": {}}
```

`answer` is terminal and is allowed only when every semantic query is
`complete`. Final synthesis uses the completed query notes as the primary
grounding.

## Answer Modes

`answer_mode="default"` and `answer_mode="rq1"` share the same query analyzer,
retrieve, evidence inspection, state updates, and completion policy.

They differ only at final synthesis:

- default: concise explanatory answer for UI display.
- rq1: direct answer only; return `unknown` when completed notes do not support
  the requested answer.

