# AGENTS.md

## Project Context

This repository is for research prototyping, not production service development.

The research topic is:

Dual-Structure Multimodal HyperGraph RAG

The core idea is to represent technical PDF manuals using two complementary data structures:

1. Semantic HyperGraph
   - Captures high-level semantic structure from document text.
   - Represents broad semantic nodes and n-ary relations extracted from text.
   - Hyperedges can connect multiple nodes and describe complete semantic units in natural language.
   - Keep the schema intentionally simple so ablation studies can show which factors matter.

2. Evidence Blocks
   - Generated from layout-aware document parsing such as Docling DLA.
   - Preserve grounded evidence from the original PDF page.
   - Can include text blocks, table cells, figures, captions, warning boxes, procedures, image regions, callouts, and layout-based relations.
   - Each Evidence Block should describe how it can be used during retrieval and answer generation.

The final goal is to build a research pipeline where the HyperGraph and Evidence Blocks mutually enrich each other.

## Research Motivation

Conventional RAG often relies on flat text chunks and vector search. This can fail in technical manuals because:

- text extraction loses layout, table, figure, and spatial information;
- relevant evidence may be split across multiple regions;
- simple chunks do not explicitly represent procedures, causes, conditions, or component relationships;
- visual/manual-specific information such as switch locations, warning boxes, table references, and figure callouts is difficult to retrieve.

This project investigates whether a dual-structure representation can improve retrieval and grounded generation for multimodal technical documents.

## Intended Architecture

The intended pipeline is:

PDF
 -> Page-level decomposition
 -> Per-page processing
      ├─ Branch A: Text Extraction
      │    -> LLM-based coarse Semantic HyperGraph construction
      │    -> Nodes and natural-language n-ary hyperedges
      │
      └─ Branch B: Docling/DLA Parsing
           -> Layout-aware Evidence Block construction
           -> Text blocks, tables, figures, captions, warning boxes, callouts, and layout regions

 -> HyperGraph and Evidence Block mutual enrichment
      ├─ HyperGraph -> Evidence Blocks
      │    -> annotate evidence with related entities, actions, procedures, and usage metadata
      │
      └─ Evidence Blocks -> HyperGraph
           -> refine hyperedges with grounded evidence, spatial relations, table relations, figure-callout relations, and procedural details

 -> Retrieval
 -> Evidence-grounded generation

The current preferred design is not a production-grade system. It is a research prototype for testing representation, retrieval, and generation quality.

## Core Design Principle

Do not treat this as a normal software product.

The goal is to help the researcher incrementally build, inspect, and evaluate the method.

Prioritize:

- clear intermediate artifacts;
- debuggable outputs;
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

## Key Data Structures

### Semantic HyperGraph

A HyperGraph should include:

```json
{
  "document_id": "document_id",
  "nodes": [
    {
      "id": "n_000001",
      "name": "canonical node name",
      "type": "entity | concept | event | property | value | context",
      "aliases": ["alternate spelling or abbreviation"],
      "description": "short node description",
      "pages": [1],
      "score": 0.0
    }
  ],
  "hyperedges": [
    {
      "id": "h_000001",
      "type": "relation | definition | causal | conditional | procedural | comparative | temporal | spatial | reference | evidence",
      "description": "complete semantic unit expressed as a natural-language n-ary relation",
      "nodes": ["n_000001", "n_000002"],
      "pages": [1],
      "score": 0.0
    }
  ]
}
```

Keep the HyperGraph schema minimal. Avoid adding procedural subfields such as
`conditions`, `actions`, `expected_result`, detailed metadata, or Evidence Block
links during the text-only HyperGraph construction stage. Add Evidence Block
links only after the Evidence Block construction/enrichment stage exists.

### Current HyperGraph Construction State

The current implementation in `src/hypergraph` builds a text-only Semantic
HyperGraph from `data/parsed_pages/{document_dir}/page_*/text.txt`.

Current AS-IS behavior:

- processes each page text with one LLM call;
- extracts semantic hyperedges and their participating nodes;
- writes raw page-level LLM outputs under `raw_extractions/`;
- merges nodes deterministically using normalized names and aliases;
- writes a simple `semantic_hypergraph.json`, a bipartite incidence view,
  vector-record inputs, and a readable Markdown file.

Important current limitation:

- Page-level extraction is still mostly independent. The builder does not yet
  retrieve existing graph nodes/hyperedges before prompting the LLM.
- This can produce duplicated nodes when the same real-world entity is written
  differently across pages, for example `Line01`, `Line 01`, and `L01`.
- The current deterministic alias/name merge handles simple surface variants,
  but it is not a full cross-page node canonicalization method.
- `entity_vector_records.json` and `hyperedge_vector_records.json` are only
  prepared embedding inputs. They do not mean vector search is already being
  performed.

Next intended TODO:

- Build retrieval-guided incremental HyperGraph construction.
- Before extracting a new page, search existing graph nodes and hyperedges using
  BAAI/bge-m3 embeddings plus lexical/code matching.
- Provide candidate existing nodes to the LLM prompt.
- Let the LLM choose whether each extracted node reuses an existing candidate
  or creates a new node.
- Validate that any reused node id came from the candidate set.
- Keep this as a one-pass-per-page construction method. Do not add a second LLM
  canonicalization pass as the default pipeline.

Useful ablation settings:

- page-independent extraction with exact name/type merge;
- plus deterministic alias/code merge;
- plus retrieval-guided candidate nodes;
- plus retrieval-guided candidate nodes and hyperedges;
- optional LLM-based canonicalization as an oracle or upper-bound experiment.

### Evidence Block

An Evidence Block should include:

json {   "id": "evidence_block_id",   "page": 1,   "type": "text | table | figure | caption | warning | procedure | callout | layout_region",   "content": "",   "bbox": null,   "related_entities": [],   "related_hyperedges": [],   "usage": {     "retrieval_role": "",     "generation_role": "",     "can_answer": [],     "limitations": []   },   "metadata": {     "parser": "docling",     "confidence": 0.0   } } 

## Mutual Enrichment Logic

The HyperGraph and Evidence Blocks should reinforce each other.

### HyperGraph -> Evidence Block

Use HyperGraph entities and hyperedges to annotate Evidence Blocks with:

- related entities;
- related actions;
- related procedures;
- related warnings;
- related errors;
- possible answer usage.

### Evidence Block -> HyperGraph

Use Evidence Blocks to refine the HyperGraph with:

- missing component relationships;
- spatial relations;
- table-derived relations;
- figure-callout relations;
- warnings and constraints;
- procedural order;
- grounding evidence for each hyperedge.

Examples:

text SwitchA is located above SwitchB. Warning box applies before opening the cover. Table row links Error E01 to Reset Procedure P3. Figure callout 3 refers to Sensor B. 

## Expected Research Questions

Possible research questions include:

1. Does a dual-structure representation improve retrieval quality compared with flat chunk-based RAG?
2. Does Evidence Block-based refinement improve HyperGraph quality?
3. Does HyperGraph-guided retrieval improve answer grounding in technical manual QA?
4. Which types of Evidence Blocks contribute most to retrieval and generation performance?

## Experimental Direction

Start with small experiments.

Recommended stages:

1. Parse a small number of PDF pages.
2. Generate text-only coarse HyperGraph.
3. Generate Evidence Blocks using Docling/DLA.
4. Link Evidence Blocks to HyperGraph nodes and hyperedges.
5. Manually inspect the outputs.
6. Build simple retrieval baselines:
   - flat chunk vector search;
   - HyperGraph-only retrieval;
   - Evidence Block-only retrieval;
   - HyperGraph + Evidence Block retrieval.
7. Compare retrieval and answer quality using manually written QA pairs.

## Coding Style

Prefer Python.

Recommended project structure:

text project/   data/     raw_pdfs/     parsed_pages/     evidence_blocks/     hypergraphs/     qa/   src/     parsing/     hypergraph/     evidence/     enrichment/     retrieval/     generation/     evaluation/   notebooks/   experiments/   outputs/   AGENTS.md   README.md 

Write code that is:

- simple;
- modular;
- inspectable;
- research-friendly;
- easy to run on a small sample.

Do not optimize for production unless explicitly requested.

### Environment Assumptions

Keep research code simple by assuming the intended environment described in
README.md is installed.

Do not add complex dependency fallbacks, hidden optional modes, or wrapper
functions whose main purpose is to soften missing-environment errors.

If a required package, file, parser, or runtime condition is missing, let the
normal Python error surface clearly. Document the required environment instead
of encoding broad defensive behavior in the research code.

## Interaction Style

When helping the researcher:

- explain the purpose of each step before writing code;
- propose minimal next steps;
- do not execute large changes without confirmation;
- prefer small patches;
- ask before changing architecture;
- when uncertain, state assumptions clearly;
- help compare design alternatives;
- prioritize research validity over engineering polish.

The researcher wants to proceed step by step and remain the main driver of the project.

## Current Priority

The current priority is to define and prototype the research architecture, not to build a deployable service.

Focus on:

1. representation design;
2. schemas;
3. parsing pipeline;
4. HyperGraph construction;
5. Evidence Block construction;
6. mutual enrichment;
7. retrieval strategy;
8. evaluation plan.

## Do Not Do

Do not assume this is a chatbot service.

Do not build:

- full web backend;
- frontend UI;
- authentication;
- deployment scripts;
- production database;
- Docker orchestration;
- unnecessary API endpoints.

Only add these later if explicitly requested.

## Preferred Working Mode

Use the following pattern:

text 1. Understand current goal. 2. Identify the smallest useful next step. 3. Propose the file/function/schema to modify. 4. Wait for the researcher’s direction if the change is large. 5. Implement only the agreed part. 6. Summarize what changed and what should be checked next. 

## Research Framing

Possible paper title direction:

Dual-Structured Multimodal HyperGraph RAG: Integrating Semantic HyperGraphs and Evidence Blocks for Document Understanding

Alternative short name:

HyperGraph-Evidence RAG

The core contribution is the dual representation:

text Semantic HyperGraph Layer + Grounded Evidence Block Layer 

This representation is intended to support structure-aware retrieval and evidence-grounded generation for complex multimodal technical documents.
