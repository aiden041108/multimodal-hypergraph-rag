# RQ1 Evaluation Harness

RQ1 evaluates representational richness preservation in multimodal retrieval.
It asks whether a system preserves the ability of a single visual or structural
source to support multiple valid interpretation paths.

RQ1 is not generic document QA.

## QA Set Generation

Command:

```bash
python -m src.evaluation.rq1.generate_qa_set <corpus>
```

The `<corpus>` argument resolves to raw data under `data/raw/<corpus>` when
possible. Outputs are written under `data/qa/<corpus>/`.

Primary output:

```text
data/qa/<corpus>/qa_set.jsonl
```

Debug outputs may include:

```text
data/qa/<corpus>/qa_set_generation_raw.json
data/qa/<corpus>/qa_set_generation_review.json
data/qa/<corpus>/qa_set_ungraded_debug.jsonl
```

The generator treats each rendered PDF page or image as a visual source. Text
context is used as a text-only baseline for rejection, not as the source of the
answer.

## QA Requirements

Questions should require the visual artifact itself:

- chart/plot trend;
- visual comparison;
- ranking or relative magnitude;
- table row/column interpretation;
- diagram or workflow structure;
- layout or spatial reasoning;
- visual evidence-based conclusion.

Categories:

- `FACT`
- `TREND`
- `COMPARISON`
- `RELATIONSHIP`
- `INTERPRETATION`

Answers must be short: number, entity name, yes/no, short phrase, or one short
sentence.

Reject QA pairs that are answerable from surrounding prose, captions, OCR,
title, or text context alone.

## Evaluation Run

Command:

```bash
python -m src.evaluation.rq1 <corpus>
```

Equivalent dispatcher form:

```bash
python -m src.evaluation rq1 <corpus>
```

Default inputs:

```text
data/evidence_blocks/<corpus>/linked_relational_hypergraph.json
data/evidence_blocks/<corpus>/evidence_blocks.json
data/qa/<corpus>/qa_set.jsonl
```

Default outputs:

```text
data/qa/<corpus>/rq1_answers.jsonl
data/qa/<corpus>/rq1_scores.json
```

Useful options:

```bash
python -m src.evaluation.rq1 nvidia --limit 2
python -m src.evaluation.rq1 nvidia --skip-judge
python -m src.evaluation.rq1 nvidia --judge-only
python -m src.evaluation.rq1 nvidia --validate-only
```

## Generation Contract

RQ1 evaluation must call the same generation module as the UI:

```python
generate_answer(..., answer_mode="rq1")
```

RQ1 does not disable native crop inspection. The available source tools remain:

```text
retrieve_hyperedge / invest_evidence_block
```

The only intended difference from UI mode is final answer style:

- UI/default: explanatory answer.
- RQ1: answer-only final synthesis, for example `7.87 minutes`.

If UI answers correctly but RQ1 returns `unknown`, inspect whether:

- the RQ1 run selected a different source than the UI;
- the static loop repeated an unhelpful retrieve instead of inspecting linked evidence;
- the completed `semantic_queries` note omitted the crop or hyperedge support;
- the final answer prompt was changed beyond answer formatting.

## Judge

The judge compares `generated_answer` against `gold_answer`. It accepts aliases,
minor wording differences, and reasonable numeric equivalence. It should not
require explanations because RQ1 expects short final answers.

Judging can be skipped during generation debugging:

```bash
python -m src.evaluation.rq1 nvidia --skip-judge
```

Then run judging later:

```bash
python -m src.evaluation.rq1 nvidia --judge-only
```
