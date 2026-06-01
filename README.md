# HyperGraph-Evidence RAG: A Dual-Structure Framework for Multimodal Retrieval-Augmented Generation

HyperGraph-Evidence RAG is a research prototype for studying dual-structure
retrieval-augmented generation over technical PDF manuals.

The project investigates how two complementary representations can support
better retrieval and grounded answer generation:

- Semantic HyperGraph: entities, components, actions, procedures, warnings,
  causes, conditions, and high-level relations.
- Evidence Blocks: layout-grounded evidence from PDF pages, such as text
  regions, tables, figures, captions, warnings, callouts, and procedures.

This repository is intentionally organized for small, inspectable experiments,
not production service development.

## Research Question

RQ1. Can multimodal document information be effectively represented through semantic hypergraph structures?
RQ2. Does a dual-structure representation outperform graph-only representations for multimodal document understanding?
RQ3. Does the proposed representation improve retrieval quality and evidence-grounded question answering?

## Architecture

See [Dual-Structure Architecture](docs/architecture/dual-structured_multimodal_architecture.md).

## Project Structure

```text
data/
  raw_pdfs/          # Input PDFs. Large/manual files should not be committed.
  parsed_pages/      # Page-level parsed text or layout exports.
  evidence_blocks/   # Evidence Block JSON artifacts.
  hypergraphs/       # Semantic HyperGraph JSON artifacts.
  qa/                # Manually written QA pairs for evaluation.

src/
  parsing/           # PDF/page parsing utilities.
  hypergraph/        # HyperGraph schema and construction logic.
  evidence/          # Evidence Block schema and construction logic.
  enrichment/        # Mutual enrichment between HyperGraphs and Evidence Blocks.
  retrieval/         # Retrieval baselines and dual-structure retrieval methods.
  generation/        # Evidence-grounded answer generation experiments.
  evaluation/        # Metrics, QA evaluation, and comparison scripts.

notebooks/           # Small exploratory notebooks.
experiments/         # Reproducible experiment entry points and configs.
outputs/             # Generated reports, predictions, and temporary outputs.
```

Empty directories are tracked with `.gitkeep` files so the intended research
layout is visible on GitHub.
