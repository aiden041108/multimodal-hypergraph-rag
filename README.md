# HyperGraph-Evidence RAG

Research prototype for Relational HyperGraph based multimodal RAG over
technical PDFs.

## Environment Setup

Use Python 3.10+.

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

## Runtime Configuration

Select the provider explicitly:

```bash
# TRUE  -> use the OpenAI API directly.
# FALSE -> use the temporary LiteLLM proxy.
LOCAL_LLM=TRUE
```

For direct OpenAI:

```bash
OPENAI_API_KEY=...
OPENAI_BASE_URL=
```

For the temporary LiteLLM proxy, set `LOCAL_LLM=FALSE` and provide:

```bash
LOCAL_LLM=FALSE
LITELLM_API_KEY=...
LITELLM_BASE_URL=http://your-litellm-proxy:4000/
LITELLM_MODEL=openai/gpt-5.4
```

The LiteLLM block is temporary for local cost control. Before publishing, remove
the LiteLLM branch and use direct OpenAI only.

Stage-specific model variables are optional. In LiteLLM mode, `LITELLM_MODEL`
takes precedence when set:

```bash
HYPERGRAPH_LLM_MODEL=gpt-4o
EVIDENCE_VLM_MODEL=gpt-4o
GENERATION_LLM_MODEL=gpt-4o
```

The embedding model is fixed in code as `text-embedding-3-small`.

## Stage Model Variables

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
