"""Render evaluation JSON reports into compact paper-ready tables."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_REPORT_METRICS = (
    "hyperedges_recall@5",
    "hyperedges_recall@10",
    "evidence_blocks_recall@5",
    "evidence_blocks_recall@10",
    "nodes_recall@10",
    "pages_recall@10",
    "hyperedges_mrr",
    "evidence_blocks_mrr",
)


def render_markdown_report(
    payload: Mapping[str, Any],
    *,
    metrics: Sequence[str] = DEFAULT_REPORT_METRICS,
) -> str:
    """Render a normal or ablation evaluation payload as Markdown."""
    if "runs" in payload:
        return _render_ablation_markdown(payload, metrics=metrics)
    return _render_single_markdown(payload, metrics=metrics)


def render_csv_report(
    payload: Mapping[str, Any],
    *,
    metrics: Sequence[str] = DEFAULT_REPORT_METRICS,
) -> str:
    """Render a normal or ablation evaluation payload as CSV."""
    rows = _ablation_rows(payload, metrics) if "runs" in payload else _single_rows(payload, metrics)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=_csv_fieldnames(rows))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_report(
    *,
    input_path: str | Path,
    output_path: str | Path,
    metrics: Sequence[str] = DEFAULT_REPORT_METRICS,
) -> Path:
    """Read an evaluation JSON file and write a Markdown or CSV summary."""
    payload = _read_json(input_path)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.casefold() == ".csv":
        path.write_text(render_csv_report(payload, metrics=metrics), encoding="utf-8")
    else:
        path.write_text(render_markdown_report(payload, metrics=metrics), encoding="utf-8")
    return path


def _render_single_markdown(
    payload: Mapping[str, Any],
    *,
    metrics: Sequence[str],
) -> str:
    rows = _single_rows(payload, metrics)
    lines = [
        "# Evaluation Summary",
        "",
        f"- QA file: `{payload.get('qa_path', '')}`",
        f"- Items: {payload.get('item_count', 0)}",
        f"- Top-k: {payload.get('top_k', '')}",
        f"- Baselines: {', '.join(str(item) for item in payload.get('baselines', []))}",
        "",
        _markdown_table(rows, ["baseline", *metrics]),
    ]
    generation = payload.get("generation_aggregate", {})
    if isinstance(generation, Mapping) and generation:
        generation_rows = [
            {"metric": key, "value": _format_metric(value)}
            for key, value in sorted(generation.items())
        ]
        lines.extend(["", "## Generation", "", _markdown_table(generation_rows, ["metric", "value"])])
    return "\n".join(lines).rstrip() + "\n"


def _render_ablation_markdown(
    payload: Mapping[str, Any],
    *,
    metrics: Sequence[str],
) -> str:
    rows = _ablation_rows(payload, metrics)
    lines = [
        "# Ablation Summary",
        "",
        f"- QA file: `{payload.get('qa_path', '')}`",
        f"- Baselines: {', '.join(str(item) for item in payload.get('baselines', []))}",
        "",
        _markdown_table(rows, ["top_k", "node_score_threshold", "baseline", *metrics]),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _single_rows(
    payload: Mapping[str, Any],
    metrics: Sequence[str],
) -> list[dict[str, Any]]:
    aggregate = payload.get("aggregate", {})
    if not isinstance(aggregate, Mapping):
        return []
    rows = []
    for baseline in payload.get("baselines", []):
        values = aggregate.get(str(baseline), {})
        if not isinstance(values, Mapping):
            values = {}
        rows.append(_metric_row({"baseline": str(baseline)}, values, metrics))
    return rows


def _ablation_rows(
    payload: Mapping[str, Any],
    metrics: Sequence[str],
) -> list[dict[str, Any]]:
    rows = []
    for run in payload.get("runs", []) or []:
        if not isinstance(run, Mapping):
            continue
        aggregate = run.get("aggregate", {})
        if not isinstance(aggregate, Mapping):
            continue
        for baseline in payload.get("baselines", []):
            values = aggregate.get(str(baseline), {})
            if not isinstance(values, Mapping):
                values = {}
            rows.append(
                _metric_row(
                    {
                        "top_k": run.get("top_k", ""),
                        "node_score_threshold": _threshold_label(
                            run.get("node_score_threshold")
                        ),
                        "baseline": str(baseline),
                    },
                    values,
                    metrics,
                )
            )
    return rows


def _metric_row(
    prefix: Mapping[str, Any],
    values: Mapping[str, Any],
    metrics: Sequence[str],
) -> dict[str, Any]:
    row = dict(prefix)
    for metric in metrics:
        row[metric] = _format_metric(values.get(metric, ""))
    return row


def _markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    if not rows:
        return "_No rows._"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_escape_markdown_cell(row.get(column, "")) for column in columns)
            + " |"
        )
    return "\n".join(lines)


def _csv_fieldnames(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return ["baseline"]
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


def _format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, int):
        return str(value)
    return str(value)


def _threshold_label(value: Any) -> str:
    return "none" if value is None else str(value)


def _escape_markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render an evaluation JSON report as Markdown or CSV."
    )
    parser.add_argument("--input", required=True, help="Evaluation JSON report.")
    parser.add_argument("--output", required=True, help="Output .md or .csv path.")
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_REPORT_METRICS),
        help="Comma-separated metric columns to include.",
    )
    args = parser.parse_args()
    path = write_report(
        input_path=args.input,
        output_path=args.output,
        metrics=_split_csv(args.metrics),
    )
    print(f"Wrote evaluation summary: {path}")


if __name__ == "__main__":
    main()
