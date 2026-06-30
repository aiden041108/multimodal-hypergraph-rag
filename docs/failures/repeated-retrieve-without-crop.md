# Failure Pattern: Repeated Retrieve Without Crop Inspection

## Symptom

The orchestrator repeatedly calls `retrieve` with nearly the same query and
increasing limits, even after it has found a relevant visual/table hyperedge
with linked evidence.

Example question:

```text
What is the training time difference between NVIDIA Blackwell NVL72 and the nearest alternative for Llama 2 70B LoRA?
```

Observed trace pattern:

```text
retrieve target_query=training time difference ...
retrieve target_query=training time difference ... limit=15
expand target=h_000043
retrieve target_query=training time difference ...
retrieve target_query=training time difference ... limit=20
...
```

The relevant source had already appeared:

```text
h_000043 -> linked evidence block eb_000003
```

But crop inspection did not happen.

## Root Cause

The orchestrator prompt showed the latest observation in detail but did not
show enough compact history. After later retrieval calls, the earlier expansion
that exposed the relevant evidence block became weak context. The model kept
searching for a textual relation instead of loading the native crop.

## Current Mitigation

The orchestrator prompt now includes:

- current semantic query state;
- compact tool/result history;
- latest observation in detail.

The crop tool description now explicitly says that if a partial semantic query
already has a relevant visual/table/formula/code/figure hyperedge with linked
evidence, the orchestrator should prefer crop inspection over another similar
retrieve.

## Debug Checklist

When this failure appears again:

1. Check `tool_trace` for repeated retrieve calls with similar `target_query`.
2. Check whether any retrieved or expanded hyperedge has type `picture`,
   `table`, `formula`, `code`, or `figure`.
3. Check `linked_evidence_block_ids`.
4. If a relevant evidence block exists but `crops` was not called, inspect the
   orchestrator prompt sections:
   - `Current semantic queries`
   - `Compact tool/result history`
   - `Latest tool observation`
5. If `crops` was called but the answer is wrong, inspect crop analysis and
   `answer_source_selection`.
6. If the UI is right but RQ1 is wrong, verify that RQ1 only changes final
   synthesis style and does not fork retrieval or crop behavior.

## Expected Behavior

For visual/table questions, once a relevant table or chart crop is found, the
next step should often be:

```json
{
  "tool": "crops",
  "arguments": {
    "target_query": "training time difference for Llama 2 70B LoRA",
    "evidence_block_ids": ["eb_000003"]
  }
}
```

The final answer for RQ1 should then be the direct answer only:

```text
7.87 minutes
```
