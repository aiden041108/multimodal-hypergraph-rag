# AGENTS.md

## Project Context

This repository is a research prototype for **HyperGraph-Evidence RAG**, a
multimodal retrieval-augmented generation framework for technical PDF
documents.

The project has moved from a **Semantic HyperGraph** framing to a
**Relational HyperGraph** framing. The graph is not a fixed semantic
interpretation of the document. It is a shared relational scaffold: reusable
entities are connected by natural-language n-ary hyperedges that preserve
document relations, retrieval cues, and source provenance.

HyperGraph-Evidence RAG should be understood as a follow-up to
[LHRLAB/HyperGraphRAG](https://github.com/LHRLAB/HyperGraphRAG). It adopts the
HyperGraphRAG idea that complete knowledge fragments are better represented as
n-ary hyperedges than as binary triples, then extends that backbone to
multimodal documents by linking graph relations to native visual evidence.

The core representation is dual-layered:

1. **Relational HyperGraph**
   - Built first from extracted page text.
   - Captures reusable entities and n-ary relations as the document's
     text-derived relational backbone.
   - Provides the retrieval and routing layer used to discover relevant source
     context.

2. **Grounded Evidence Blocks**
   - Built from visual and structural document crops such as figures, tables,
     formulas, and code.
   - Preserve localized native evidence with page, bounding box, crop path, and
     source provenance.
   - Are linked into the Relational HyperGraph through relational projection
     hyperedges that reuse existing graph entities.

The guiding principle is:

> Index by relational structure; interpret native evidence at query time.

## Research Motivation

Conventional text-only RAG benefits from representational homogeneity: chunks,
indexes, retrieved context, and generation inputs all live in the same
linguistic representation space. This breaks down for technical PDFs because
figures, tables, formulas, code blocks, diagrams, and layout regions encode
meaning through modality-native structures that text cannot fully preserve.

The paper frames this failure as **representational richness loss**. When a
visual or structural artifact is converted into a fixed textual description,
the projection may be useful for indexing, but it inevitably discards
modality-native information such as spatial layout, table structure, diagram
topology, visual salience, and alternative query-time readings.

This project therefore avoids treating VLM-generated descriptions as final
semantic truth. Instead, it uses **relational projection**: a low-cost textual
representation that records what document concepts a crop relates to, what role
the crop plays, and when it may need to be retrieved. The original crop remains
available as native evidence, so a multimodal model can inspect it later only
when the query actually requires modality-native reasoning.

The central research question is whether this dual structure improves
retrieval and grounded generation for multimodal technical documents by:

- preserving the relational strengths of HyperGraphRAG;
- reducing premature semantic commitment during visual indexing;
- keeping native crop evidence available for query-dependent interpretation;
- avoiding the cost of injecting every crop into every prompt;
- escalating to multimodal reasoning only when relational projections are
  insufficient.

## Intended Architecture

The intended architecture is a sequential, text-first dual-structure pipeline:

```text
PDF
  -> Page-Level Parsing
       -> extracted page text
       -> visual/structural crops with DLA metadata

  -> Relational HyperGraph Construction
       -> text-derived entity extraction
       -> n-ary relational hyperedge extraction
       -> local graph merge into a Relational HyperGraph

  -> Evidence Construction + Graph Linking
       -> for each picture/table/formula/code crop:
            -> provide same-page entity list
            -> provide same-page hyperedge list with connected nodes
            -> VLM performs relational projection
            -> VLM selects only existing entity IDs
            -> linked evidence hyperedges are added to the graph
            -> original crop is preserved as a Grounded Evidence Block

  -> HyperGraphRAG-Style Retrieval
       -> query entity / hyper-relation extraction
       -> entity vector search
       -> hyperedge vector search
       -> expansion from retrieved entities to hyperedges
       -> expansion from retrieved hyperedges to entities
       -> fused relational context with linked evidence IDs

  -> Static Semantic-Query Generation
       -> query analyzer creates fixed semantic_queries once
       -> retrieve_hyperedge finds relevant hyperedges
       -> invest_evidence_block loads selected original evidence blocks when
          native visual, table, formula, or code reasoning is needed
       -> answer synthesizes from completed semantic-query notes
```

The retrieval and generation architecture treats relational projections as
cheap routing representations and native crops as expensive interpretation
resources. Native evidence should be loaded only when the retrieved relational
context is insufficient for the user's question.

The current implementation is a static semantic-query loop in
`src/generation/generate.py`: semantic queries are fixed after initial analysis,
then filled with `retrieve_hyperedge` and `invest_evidence_block`. RQ1
evaluation uses the same loop and changes only the final answer prompt.

## Python Environment

Use the `mhgrag` conda environment for project commands, parsing, pipeline runs,
and validation. The default system or pyenv Python may not include required
research dependencies such as Docling.

Preferred command form:

```bash
conda run -n mhgrag python -m src.construction.parsing.cli gnn
conda run -n mhgrag python -m src.construction gnn
```

When running Python directly by path, use:

```bash
/opt/anaconda3/envs/mhgrag/bin/python
```

## Core Design Principle

Do not treat this as a normal software product.

The goal is to help the researcher incrementally build, inspect, and evaluate
the method.

Prioritize:

- clear intermediate artifacts;
- debuggable outputs;
- human-readable run diagnostics for LLM failures;
- JSON schemas that are easy to inspect;
- experiment reproducibility;
- small controlled examples before scaling;
- explicit assumptions;
- evidence-grounded reasoning;
- modular scripts and notebooks.

Avoid:

- over-engineered service architecture;
- premature UI/API development;
- unnecessary web app structure;
- complicated deployment;
- hidden side effects;
- large irreversible refactors.
