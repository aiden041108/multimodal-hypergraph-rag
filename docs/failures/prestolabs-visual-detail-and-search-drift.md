# Failure Pattern: Visual Detail Misread and Search Drift

## Context

This note records wrong-answer and high-risk traces from the `prestolabs` RQ1
evaluation. The failures are useful for prompt tuning because the retrieval
pipeline often finds the correct native evidence block, but the orchestrator or
crop interpretation still fails at the final detail.

The dominant evidence block in the observed failures is Figure 1:

```text
h_000044 -> eb_000001
```

That crop contains the four-panel "January price action" chart.

## Pattern 1: Source Container Found, Detail Misread

### Symptom

The system retrieves the correct figure crop, but answers a nearby or invented
visual detail instead of the exact requested detail.

Examples from the partial `prestolabs` run:

```text
Q: What is the title of Figure 1?
Gold: January price action
Prediction: SPX, USD, US 10Y Yield, and Gold
Trace: retrieve(Figure 1 title) -> crops(eb_000001)
```

```text
Q: What is the title of the upper-right subchart in Figure 1?
Gold: USD
Prediction: US 10Y Yield
Trace: retrieve(Figure 1 and its subcharts) -> crops(eb_000001)
```

```text
Q: What is the title of the lower-left subchart in Figure 1?
Gold: US 10Y Yield
Prediction: Gold
Trace: retrieve(Figure 1 and its subcharts) -> crops(eb_000001)
```

```text
Q: What is the first date labeled on the x-axis of Figure 1?
Gold: 04 Jan 2026
Prediction: January 1, 2026
Trace: retrieve(Figure 1 x-axis labeling...) -> crops(eb_000001)
```

### Likely Cause

The orchestrator behaves correctly at the source-selection level: it finds the
Figure 1 crop. The failure happens after crop inspection, where the model does
not preserve the exact spatial target:

- "figure title" is confused with the list of panel titles;
- upper-right/lower-left panel positions are swapped;
- the chart title is embellished (`Gold Performance`) instead of copied as
  shown (`Gold`);
- a visible date tick is normalized to a plausible calendar date.

This is not a retrieval failure. It is a crop-grounded detail extraction
failure.

### Prompt-Tuning Direction

For crop inspection, the prompt should make the model solve the exact visual
subtask before answering:

- identify the requested visual region first;
- state the region anchor internally, such as "upper-right panel", "lower-left
  panel", "legend", "x-axis tick";
- extract only the visible label/value from that anchored region;
- do not infer, normalize, rename, or embellish labels;
- if the target is a title/source/tick/legend entry, copy the visible text as
  the answer.

The prompt should distinguish source-container lookup from detail extraction:

```text
Step 1: locate Figure 1 / the table / the panel.
Step 2: inspect the exact requested subregion.
Step 3: answer only from that subregion.
```

## Pattern 2: Adjacent Crop Drift

### Symptom

The first crop is relevant, but a later tool call moves to a different visual
artifact that shares surface terms with the query.

Example:

```text
Q: Which two indicators are shown together in the SPX subchart?
Gold: BTC and SPX
Prediction: SPX and USD
Trace:
  retrieve(SPX subchart indicators shown together)
  crops(eb_000001)  # Figure 1, correct source
  crops(eb_000002)  # Figure 2, SPX-BTC correlation, wrong source for panel detail
```

### Likely Cause

The query contains `SPX` and `BTC`, so the orchestrator treats the Figure 2
SPX-BTC correlation crop as another plausible evidence source. But the question
is about the `SPX` panel inside Figure 1, not the separate SPX-BTC correlation
chart.

### Prompt-Tuning Direction

Once a semantic query has a source container constraint, the orchestrator should
keep it stable:

```text
source container = Figure 1
target region = SPX subchart
requested detail = indicators shown together
```

Do not inspect another crop just because it contains overlapping entities. A
new crop should be used only if it satisfies the same source-container
constraint or if the current source path is proven irrelevant.

## Pattern 3: Repeated Expand on Related Hyperedges

### Symptom

The orchestrator repeatedly expands many related hyperedges even though one
expanded source already contains enough text evidence or exposes the relevant
native evidence block.

Observed high-risk trace pattern from a `prestolabs` run:

```text
Q: What level did BTC rally toward early in January?
Gold: About $98,000

retrieve(...)
expand(h_000014)
expand(h_000018)
expand(h_000015)
expand(h_000024)
expand(h_000028)
expand(h_000035)
expand(h_000043)
expand(h_000006)
expand(h_000008)
...
```

This case eventually answered correctly, but the route is wasteful and can
become a failure when the loop reaches `final_step` without crop inspection or
without committing to the already-supported answer.

### Likely Cause

The model treats every neighboring hyperedge as a possible improvement path,
instead of asking whether the current source already supports the exact answer.
The duplicate repair logic moves to the next candidate, which prevents exact
duplicate calls but can still create a long sequence of semantically redundant
expansions.

### Prompt-Tuning Direction

The prompt should define a stopping condition for partial queries:

- if a hyperedge already directly supports the requested answer, mark the query
  complete instead of expanding neighbors;
- if an expansion returns the same evidence cluster without a new required
  crop or missing relation, stop expanding that cluster;
- expand is for missing nearby context, not for confirming an already visible
  answer repeatedly.

Useful phrasing:

```text
Do not expand a second related hyperedge only to corroborate the same fact.
If the current candidate answers the semantic query exactly, mark it complete.
If it exposes a linked crop needed for visual verification, inspect that crop.
```

## Pattern 4: Meaningless Retrieve After a Source Path Exists

### Symptom

The orchestrator performs another retrieve with a paraphrase of the original
question after it has already found a figure/table hyperedge or a same-page
source lead.

This resembles the older NVIDIA failure documented in
`docs/failures/repeated-retrieve-without-crop.md`, but the prompt-tuning point
is more general: repeated retrieve should not be used as a default uncertainty
response.

### Likely Cause

The semantic query remains framed as the raw question instead of a staged
evidence plan. When the model is uncertain about a detail, it asks the vector
index the same question again rather than following the grounded source path.

### Prompt-Tuning Direction

The orchestrator prompt should explicitly separate:

```text
semantic target: the user-requested detail
source container: figure/table/chart/page that contains the detail
next evidence step: retrieve/expand/crop action that advances the plan
```

After a source container has been found:

- same-target retrieve is usually wrong;
- expand is useful only if graph context is missing;
- crops is preferred when linked native evidence exists;
- answer is preferred when the exact detail is already supported.

## Debug Checklist

When a wrong answer appears:

1. Check whether the correct crop was inspected.
2. If the correct crop was inspected, classify it as a crop-detail extraction
   failure, not retrieval failure.
3. Check whether the `target_query` preserved the source-container constraint
   from the original question.
4. Check for drift to an adjacent figure/table with overlapping entities.
5. Check for repeated expand calls over the same evidence cluster.
6. Check for repeated retrieve calls after a linked crop candidate was already
   available.
7. For RQ1, verify that the final answer did not paraphrase, normalize, or
   embellish visible labels.

## Prompt Tuning Summary

The next prompt iteration should emphasize:

- semantic queries are evidence plans, not only meaning units;
- source-container constraints must persist across tool calls;
- crop inspection must answer from the exact visual subregion;
- exact visible labels/ticks/titles should be copied, not inferred;
- stop expanding once the exact answer is supported;
- do not repeat retrieve when a grounded figure/table/crop path exists.
