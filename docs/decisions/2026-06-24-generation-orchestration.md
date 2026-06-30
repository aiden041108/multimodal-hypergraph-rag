# Decision: Semantic Query Orchestration and RQ1 Answer Mode

Date: 2026-06-24

## Context

UI answers were often good, but RQ1 evaluation sometimes returned `unknown` or
looped through repeated retrieval. The goal was to make evaluation use the same
generation behavior as the UI while changing only the final answer format.

## Decisions

### 1. Use semantic queries as the orchestrator state

The orchestrator maintains dynamic `semantic_queries` with `missing`,
`partial`, or `complete` status. Query text is the unit of state; there are no
stable semantic query IDs.

The orchestrator may split, merge, or retarget semantic queries as evidence is
observed.

### 2. Choose one tool per step

The orchestrator returns a single `tool_call`, not a list. This keeps traces
easier to inspect and makes harness failures easier to isolate.

### 3. Tool arguments are explicit

- `retrieve`: `target_query`, `limit`
- `expand`: `target_query`, `type`, `target`, `limit`
- `crops`: `target_query`, `evidence_block_ids`
- `answer`: empty arguments

Legacy aliases should not be reintroduced unless there is a concrete migration
need.

### 4. Fail fast on invalid orchestrator output

Invalid JSON shape, unsupported tool names, malformed arguments, unknown target
IDs, and invalid crop targets should raise an error. Do not silently repair
invalid decisions into an answer.

### 5. RQ1 shares the generation pipeline

RQ1 uses the same orchestrator, retrieval, expansion, crop inspection, source
mapping, and observations as default generation. RQ1 changes only final answer
synthesis prompt:

- default prompt: explanatory answer;
- RQ1 prompt: direct answer only.

Extra RQ1 formatter LLM calls should not decide support independently from the
normal answer tool.

### 6. Keep compact tool/result history

The orchestrator needs more than the latest observation. Repeated retrieval
loops happened when an earlier expansion found a relevant visual/table evidence
block but later retrieval replaced the visible context.

The prompt now includes compact history plus detailed latest observation.

### 7. Be more willing to inspect crops

Evidence hyperedge descriptions are routing projections. If a visual/table
hyperedge says a crop compares, tracks, organizes, or illustrates information
that matches a partial query, inspect the linked crop instead of repeating
similar retrieval.

Limit overhead by selecting only the most relevant one or two evidence blocks.

## Non-Goals

- Do not build a separate evaluation-only generation pipeline.
- Do not disable crops for RQ1.
- Do not force crop inspection with hard-coded rules for every visual result.
- Do not make QA generation text-only or caption-only.
