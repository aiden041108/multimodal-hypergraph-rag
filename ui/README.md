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

Generation uses the dynamic orchestrator in `src.generation.generate`:

1. The orchestrator decides whether to call `retrieve`, `expand`, or `crops`.
2. It chooses tool arguments such as retrieval query, `top_k`, expansion IDs,
   expansion limits, crop IDs, and crop count.
3. It can call tools repeatedly before returning the final answer.
4. Native crop images are loaded only when the orchestrator calls `crops`.

The UI does not expose generation hyperparameters. It shows the live
orchestrator/tool loop in the Answer tab and keeps raw debug payloads in the
Retrieval tab.
