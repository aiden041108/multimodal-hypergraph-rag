# Decision: Static Semantic Query Generation

Date: 2026-06-26

## Context

The previous dynamic orchestrator could split, retarget, and repeatedly search
semantic queries. That made traces hard to reason about and created loop risk
when a model kept trying loosely related search queries instead of explaining
which retrieved hyperedge or evidence block supported the current query.

## Decisions

### 1. Analyze semantic queries once

Generation now creates a fixed semantic-query list at the start. Query text is
not changed during tool use. The loop updates only state, note, retrieve log,
and crop log.

### 2. Use a smaller source tool surface

The source tools are `retrieve_hyperedge` and `invest_evidence_block`. `expand`
is removed from active generation because its role was not sufficiently clear
for the current research harness.

### 3. Complete by support or exhaustion

A query becomes complete when a hyperedge or evidence block logically supports
it, or when no source-grounded retrieve query and no retrieved inspectable
evidence block remain. Complete queries keep only the compressed note in
LLM-facing memory.

### 4. Keep RQ1 on the same loop

RQ1 uses the same query analyzer, retrieve, evidence inspection, and completion
logic as default generation. Only final answer style differs.

