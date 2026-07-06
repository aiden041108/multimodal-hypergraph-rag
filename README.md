# HyperGraph-Evidence RAG

Research prototype for Relational HyperGraph based multimodal RAG over
technical PDFs.

## Environment Setup

### 1. Virtual Environment Setting

Use Python 3.10+ and install the project dependencies from
`requirements.txt`.

The runtime dependencies are intentionally small and are listed in
`requirements.txt`:

- `docling` for document layout analysis during parsing.
- `PyMuPDF` for PDF text extraction, page rendering, and crop rendering.
- `openai` for chat completions and `text-embedding-3-small` embeddings.
- `nano-vectordb` for the local vector stores used by retrieval.
- `numpy` for embedding vector handling.

The UI under `ui/` uses only the Python standard library plus the project
modules above. `torch` is not a direct requirement; if installed, parsing can
use CUDA through Docling, otherwise it falls back to CPU.

With `venv`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

With conda:

```bash
conda create -n mhgrag python=3.11
conda activate mhgrag
python -m pip install -r requirements.txt
```

If you already use the local `mhgrag` conda environment:

```bash
conda activate mhgrag
python -m pip install -r requirements.txt
```

### 2. .env Setting

Create a local `.env` from the example:

```bash
cp .env.example .env
```

Set the API key and stage model variables:

```bash
OPENAI_API_KEY=...
HYPERGRAPH_LLM_MODEL=gpt-4o
EVIDENCE_VLM_MODEL=gpt-4o
GENERATION_LLM_MODEL=gpt-4o
EVALUATION_MODEL=gpt-4o
```

`OPENAI_API_KEY` is required before building VDBs or running
retrieval/generation over a VDB.

RQ1 evaluation also accepts `REFERENCE_MODEL` when you want the direct-answer
reference model to differ from the judge model.

The embedding model is fixed in code as `text-embedding-3-small`.

`HYPERGRAPH_LLM_MODEL` is used for text-derived Relational HyperGraph
construction.

`EVIDENCE_VLM_MODEL` is used only for Evidence Block relational projection and
graph linking.

`GENERATION_LLM_MODEL` is used for answer generation when a CLI/UI call does
not pass an explicit model.

## Commands

After activating the environment:

```bash
python -m src.construction.parsing.cli gnn
python -m src.construction gnn
python ui/app.py --host 127.0.0.1 --port 7860
```
