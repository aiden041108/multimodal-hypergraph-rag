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

## Environment

The parsing pipeline assumes the intended research environment is installed.
Missing dependencies should fail directly instead of using fallback behavior.

`requirements.txt` will be added after the prototype dependencies settle. Current
candidate packages are:

```text
litellm               # Required for LiteLLM-backed LLM extraction.
pymupdf               # Required for PDF text and page PNG extraction.
docling               # Required for DLA/layout parsing.
torch                 # Recommended for Docling runtime and local embedding.
sentence-transformers # Required for local BAAI/bge-m3 dense embeddings.
FlagEmbedding         # Optional for BGE-M3 dense+sparse+multi-vector retrieval.
```

Environment assumptions:

- Python 3.10 or newer is recommended.
- A Conda environment is recommended for reproducible local experiments.
- CPU execution is acceptable for small PDF samples; large manuals or layout-heavy
  parsing may be slow on CPU.
- The parsing pipeline uses CUDA if available, otherwise CPU. Apple MPS is
  intentionally avoided because MPS can fail on float64 operations.
- Raw PDFs are stored locally under `data/raw_pdfs/`.
- `text.txt` is extracted from embedded PDF text only. OCR is not used for text extraction.
- DLA/layout parsing is required for crop generation.
- LLM-based HyperGraph construction is a later pipeline stage and is not required
  for `src/parsing`.
- LLM provider, API keys, and model names should be recorded in experiment configs,
  not hard-coded in source files.
- The parser intentionally does not provide fallback parsers or a no-DLA mode.
- Generated parsing outputs are local research artifacts and should not be committed.

## Model Routing

The local `.env` file is intentionally git-ignored and stores the LiteLLM proxy
settings plus the single main LLM used by the prototype.

```text
LITELLM_API_KEY=...
LITELLM_BASE_URL=http://10.253.9.117:4000/
LITELLM_MODEL=openai/gpt-5.4
HF_TOKEN=...
EMBEDDING_MODEL=BAAI/bge-m3
```

Use `openai/gpt-5.4` as the single GPT-5 generalist backbone for
ConceptHyperedge construction, EvidenceBlock usefulness classification, visual
evidence interpretation, schema repair, and final answer generation. It is a
stable non-preview GPT-5 option in the current LiteLLM model list and avoids the
older GPT-5 snapshots, `chat-latest` drift, and separate mini/nano routing. Use
`BAAI/bge-m3` from Hugging Face as the shared multilingual embedding model for
Chunk RAG, GraphRAG, and HyperGraph-Evidence RAG. Use the same reranker and
final answer model across all compared methods.

Avoid mixing answer generators, embedding models, or rerankers across Chunk RAG,
GraphRAG, and HyperGraph-Evidence RAG unless the experiment explicitly studies
model routing.

## HyperGraph Construction

Run a small page subset first:

```bash
python -m src.hypergraph.cli \
  --parsed-dir data/parsed_pages/19810010135_979f998ca78b \
  --pages 1-2
```

The command reads `page_*/text.txt`, calls LiteLLM through the `.env` proxy
settings, and writes:

```text
data/hypergraphs/<document_id>/semantic_hypergraph.json
data/hypergraphs/<document_id>/bipartite_hypergraph.json
data/hypergraphs/<document_id>/raw_extractions/*.json
```

To keep the single-LLM policy intact, do not override `--model` during reported
experiments.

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
