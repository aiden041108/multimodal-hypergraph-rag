# HyperGraph Evidence RAG UI

Run from the project root:

```bash
python ui/app.py --host 127.0.0.1 --port 7860
```

Open:

```text
http://127.0.0.1:7860
```

The UI lets you select a corpus, run generation, inspect the prompt structure,
inspect retrieval output, and view source crops plus their original page images.

## Generation

Generation uses the fixed HyperGraphRAG flow in `src.generation.generate`:

1. `retrieve_hyperedge` retrieves HyperGraphRAG hyperedges for the original question.
2. The evidence selector returns a list of evidence blocks plus per-block
   `projection_query` values.
3. `invest_evidence_block` inspects each selected native crop from its
   `projection_query` perspective.
4. Final synthesis answers from retrieved knowledge and inspected evidence
   semantic projections.

The UI does not expose generation hyperparameters. It shows the live
generation/tool loop in the Answer tab and keeps raw debug payloads in the
Retrieval tab.
