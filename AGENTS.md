# Agent Guide

This repository is a research prototype for HyperGraph-Evidence RAG over
technical PDFs. The code is optimized for method development, harnessing, and
debuggable evaluation rather than product deployment.

## Research Intent

The paper frames this project as an experiment in preserving representational
richness in multimodal RAG. The core claim is that visual, tabular, diagrammatic,
and layout-based document regions lose query-time interpretability when they are
collapsed into fixed VLM captions or linearized text. HyperGraph-Evidence RAG is
designed to test a different principle: **index by relational structure,
interpret at query time**.

The system separates two roles:

- **Relational HyperGraph:** a text-derived relational scaffold that captures
  entities and n-ary relations without trying to make every visual artifact into
  a final semantic answer.
- **Grounded Evidence Blocks:** native crop-level evidence for figures, tables,
  formulas, code, and other structural artifacts, linked into the graph through
  relational projection hyperedges.

The experiments are meant to validate whether this dual structure preserves
more of a source artifact's answerability than text-only or projection-only
approaches. RQ1 specifically checks whether deferring interpretation to query
time lets one visual/table/diagram source support more distinct reasoning paths.
Later RQs test evidence-graph linking quality, retrieval quality, dual-structure
retrieval against graph-only/evidence-only/chunk baselines, answer grounding,
and cost-quality tradeoffs. When changing code, preserve this experimental
intent: relational projection should route to evidence by naming the entities
and relation a crop supports, while generation should inspect native crops only
when that relation can plausibly answer the current semantic query.

## Project Shape

- Construction builds a text-derived Relational HyperGraph and links visual or
  structural Evidence Blocks into that graph.
- Generation uses a dynamic MCP-style orchestrator over four tools:
  `retrieve`, `expand`, `crops`, and `answer`.
- Evaluation lives under `src/evaluation/rq1` and reuses the same generation
  pipeline. RQ1 changes only the final answer prompt so the output is the direct
  answer, not an explanation.

Read these docs before changing generation or evaluation behavior:

- `docs/conventions/generation_orchestration.md`
- `docs/domain/rq1_evaluation.md`
- `docs/decisions/2026-06-24-generation-orchestration.md`
- `docs/failures/repeated-retrieve-without-crop.md`

## Environment

Use Python 3.10+ or the local `mhgrag` conda environment.

```bash
conda activate mhgrag
python -m pip install -r requirements.txt
```

The embedding model is fixed as `text-embedding-3-small`. Generation uses
`GENERATION_LLM_MODEL` unless a caller passes a model explicitly.

## Common Commands

Run the local UI:

```bash
python ui/app.py --host 127.0.0.1 --port 7860
```

Answer one question from a constructed corpus:

```bash
python -m src.generation nvidia "What is the training time difference between NVIDIA Blackwell NVL72 and the nearest alternative for Llama 2 70B LoRA?"
python -m src.generation nvidia "..." --answer-mode rq1 --json
```

Generate an RQ1 QA set from raw data:

```bash
python -m src.evaluation.rq1.generate_qa_set nvidia
```

Run RQ1 evaluation over an existing QA set:

```bash
python -m src.evaluation.rq1 nvidia
python -m src.evaluation rq1 nvidia
```

Run focused tests after generation or evaluation changes:

```bash
python -m py_compile src/generation/generate.py tests/test_rq1_generation_mode.py
python -m unittest tests.test_rq1_generation_mode tests.test_rq1_validation tests.test_rq1_run_summary
```

## Current Generation Contract

Do not fork evaluation generation logic. UI, CLI, and RQ1 should all call the
same generation module.

The orchestrator maintains `semantic_queries`. Each query has:

- `query`: current semantic target text.
- `status`: `missing`, `partial`, or `complete`.
- `sources`: hyperedge or crop sources that support the query.
- `source_notes`: why sources support the query or what remains missing.

Use `complete` only when the exact answer requested by the query can be
produced from the selected sources. Related evidence is `partial` if it answers
a different metric, unit, entity, benchmark/model, visual panel, aggregation
level, or comparison operation.

The orchestrator chooses exactly one tool per step:

- `retrieve`: requires `target_query` and `limit`.
- `expand`: requires `target_query`, `type`, `target`, and `limit`.
- `crops`: requires `target_query` and exact `evidence_block_ids`.
- `answer`: uses current `semantic_queries`; arguments should be empty.

Invalid tool schemas or invalid runtime targets should fail fast. Do not add
fallback answers that silently hide bad orchestrator output.

## Crop Policy

Evidence hyperedges of type `picture`, `table`, `formula`, `code`, or `figure`
are routing projections for native artifacts. Their descriptions are not final
answers. They explain what the crop is, what page-level claim or relation it
supports, and why a generator may need to load the original crop.

For visual/table questions, if a partial semantic query already has a relevant
visual hyperedge with linked evidence, prefer inspecting the crop over repeating
similar retrieval. Keep overhead bounded by selecting only the one or two most
relevant `evidence_block_ids`; do not inspect the same crop twice.

## RQ1 Contract

RQ1 evaluates representational richness preservation. It is not generic
document QA. QA pairs should require the visual artifact itself.

RQ1 answer generation uses normal `retrieve` / `expand` / `crops`
orchestration. Only the final `answer` prompt changes:

- default mode: explanatory answer for UI.
- rq1 mode: direct answer only, for example `7.87 minutes`.

Do not disable crops in RQ1. "Crop display disabled" only means the evaluation
runner does not render crop images in the UI.

## Editing Guidance

- Think before coding. State assumptions when they matter, surface tradeoffs,
  and ask when the request is genuinely ambiguous.
- Prefer the minimum code that solves the problem. Do not add speculative
  features, abstractions, configurability, or broad error handling that was not
  requested.
- Make surgical changes. Touch only the files and lines required by the task,
  match existing style, and avoid unrelated cleanup.
- Keep work goal-driven. Define what success means, make it verifiable, and
  loop until the focused check passes.
- Keep changes scoped and debuggable.
- Preserve existing user changes.
- Prefer explicit logs and inspectable JSON outputs over hidden behavior.
- Use `rg` for search.
- Use `apply_patch` for manual edits.
- Avoid broad refactors unless they directly support the research harness.

## Behavioral Guidelines

These guidelines reduce common LLM coding mistakes. They bias toward caution
over speed; for trivial tasks, use judgment.

### 1. Think Before Coding

Do not assume or hide confusion. Before implementing:

- State assumptions explicitly when they affect the implementation.
- If multiple interpretations exist, present them rather than silently choosing.
- If a simpler approach exists, say so and push back when warranted.
- If something is unclear, stop, name what is confusing, and ask.

### 2. Simplicity First

Write the minimum code that solves the requested problem.

- Do not add features beyond what was asked.
- Do not add abstractions for single-use code.
- Do not add flexibility or configurability that was not requested.
- Do not add error handling for impossible scenarios.
- If a 200-line implementation could be 50 lines, rewrite it.

Ask: would a senior engineer say this is overcomplicated? If yes, simplify.

### 3. Surgical Changes

Touch only what the task requires, and clean up only changes you introduced.

- Do not improve adjacent code, comments, or formatting.
- Do not refactor things that are not broken.
- Match existing style, even if you would choose a different style.
- If you notice unrelated dead code, mention it instead of deleting it.
- Remove imports, variables, or functions that your changes made unused.
- Do not remove pre-existing dead code unless asked.

Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

Turn tasks into verifiable goals:

- "Add validation" means write tests for invalid inputs, then make them pass.
- "Fix the bug" means reproduce it, then make the reproduction pass.
- "Refactor X" means ensure the relevant checks pass before and after.

For multi-step tasks, use a brief plan:

```text
1. [Step] -> verify: [check]
2. [Step] -> verify: [check]
3. [Step] -> verify: [check]
```

These guidelines are working if diffs contain fewer unnecessary changes, fewer
rewrites happen due to overcomplication, and clarifying questions happen before
implementation mistakes rather than after.
