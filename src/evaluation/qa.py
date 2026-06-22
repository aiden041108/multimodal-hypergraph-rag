"""QA schema helpers for retrieval and generation evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class QAItem:
    """One manually annotated evaluation question."""

    id: str
    question: str
    reference_answer: str = ""
    gold_hyperedge_ids: list[str] = field(default_factory=list)
    gold_evidence_block_ids: list[str] = field(default_factory=list)
    gold_node_ids: list[str] = field(default_factory=list)
    gold_pages: list[int] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    requires_visual: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QAItem":
        return cls(
            id=str(data.get("id", "")).strip(),
            question=str(data.get("question", "")).strip(),
            reference_answer=str(data.get("reference_answer", "")).strip(),
            gold_hyperedge_ids=_strings(
                data.get("gold_hyperedge_ids", data.get("gold_hyperedges", []))
            ),
            gold_evidence_block_ids=_strings(
                data.get(
                    "gold_evidence_block_ids",
                    data.get("gold_evidence_blocks", data.get("gold_evidence_ids", [])),
                )
            ),
            gold_node_ids=_strings(data.get("gold_node_ids", data.get("gold_nodes", []))),
            gold_pages=_positive_ints(data.get("gold_pages", data.get("pages", []))),
            tags=_strings(data.get("tags", [])),
            requires_visual=bool(data.get("requires_visual", False)),
        )

    def validate(self) -> None:
        if not self.id:
            raise ValueError("QA item id must not be empty.")
        if not self.question:
            raise ValueError(f"QA item '{self.id}' question must not be empty.")
        if not (
            self.gold_hyperedge_ids
            or self.gold_evidence_block_ids
            or self.gold_node_ids
            or self.gold_pages
        ):
            raise ValueError(f"QA item '{self.id}' must include at least one gold target.")


def load_qa_jsonl(path: str | Path) -> list[QAItem]:
    """Load QA items from JSONL and validate the annotation shape."""
    items: list[QAItem] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = QAItem.from_dict(json.loads(line))
                item.validate()
            except Exception as error:
                raise ValueError(f"Invalid QA JSONL at {path}:{line_number}: {error}") from error
            items.append(item)
    if not items:
        raise ValueError(f"No QA items found in {path}")
    return items


def validate_gold_targets(
    items: list[QAItem],
    *,
    graph_path: str | Path,
    evidence_blocks_path: str | Path | None = None,
) -> None:
    """Validate that annotated gold IDs exist in the current artifacts."""
    graph = _read_json(graph_path)
    known_hyperedges = {
        str(edge.get("id"))
        for edge in graph.get("hyperedges", []) or []
        if isinstance(edge, Mapping)
    }
    known_nodes = {
        str(node.get("id"))
        for node in graph.get("nodes", []) or []
        if isinstance(node, Mapping)
    }
    known_pages = {
        int(page)
        for edge in graph.get("hyperedges", []) or []
        if isinstance(edge, Mapping)
        for page in edge.get("pages", []) or []
        if _is_positive_int(page)
    }
    known_evidence: set[str] = set()
    has_gold_evidence = any(item.gold_evidence_block_ids for item in items)
    if has_gold_evidence and not evidence_blocks_path:
        raise ValueError(
            "QA contains gold_evidence_block_ids, so evidence_blocks_path is required "
            "for gold target validation."
        )
    if evidence_blocks_path:
        evidence = _read_json(evidence_blocks_path)
        known_evidence = {
            str(block.get("id"))
            for block in evidence.get("blocks", []) or []
            if isinstance(block, Mapping)
        }
        known_pages.update(
            int(block.get("page"))
            for block in evidence.get("blocks", []) or []
            if isinstance(block, Mapping) and _is_positive_int(block.get("page"))
        )

    errors: list[str] = []
    for item in items:
        errors.extend(
            _missing_messages(
                item.id,
                "gold_hyperedge_ids",
                item.gold_hyperedge_ids,
                known_hyperedges,
            )
        )
        errors.extend(
            _missing_messages(
                item.id,
                "gold_node_ids",
                item.gold_node_ids,
                known_nodes,
            )
        )
        if known_evidence:
            errors.extend(
                _missing_messages(
                    item.id,
                    "gold_evidence_block_ids",
                    item.gold_evidence_block_ids,
                    known_evidence,
                )
            )
        for page in item.gold_pages:
            if known_pages and page not in known_pages:
                errors.append(f"{item.id}: gold_pages contains missing page {page}")

    if errors:
        preview = "\n".join(f"- {error}" for error in errors[:20])
        extra = f"\n... {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"Invalid QA gold targets:\n{preview}{extra}")


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        if text and text not in seen:
            result.append(text)
            seen.add(text)
    return result


def _positive_ints(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    result: list[int] = []
    seen: set[int] = set()
    for item in value:
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in seen:
            result.append(number)
            seen.add(number)
    return result


def _missing_messages(
    qa_id: str,
    field_name: str,
    values: list[str],
    known_values: set[str],
) -> list[str]:
    if not values or not known_values:
        return []
    return [
        f"{qa_id}: {field_name} contains missing ID {value}"
        for value in values
        if value not in known_values
    ]


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_positive_int(value: Any) -> bool:
    try:
        return int(value) > 0
    except (TypeError, ValueError):
        return False
