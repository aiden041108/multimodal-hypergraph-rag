# Documentation Index

This directory records the current harness assumptions for HyperGraph-Evidence
RAG. Treat these files as the working contract for future agent runs.

## Start Here

- `../AGENTS.md`: root agent guide and command summary.
- `AGENTS.md`: broader research context and architecture notes.

## Current Harness Docs

- `conventions/generation_orchestration.md`
  Current generation loop, semantic-query state, tool schemas, crop policy, and
  fail-fast behavior.
- `domain/rq1_evaluation.md`
  RQ1 dataset/evaluation workflow, commands, outputs, and invariants.
- `decisions/2026-06-24-generation-orchestration.md`
  Decisions made while aligning UI generation and evaluation generation.
- `failures/repeated-retrieve-without-crop.md`
  Failure pattern where the orchestrator repeatedly retrieved instead of
  inspecting a relevant crop.

## Working Principle

The implementation should make retrieval/generation behavior easy to replay
from logs. If a harness result is bad, the trace should show whether the failure
was retrieval, expansion, crop selection, crop interpretation, answer synthesis,
or judge scoring.
