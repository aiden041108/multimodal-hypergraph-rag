"""Parsed page discovery and source metadata helpers.

Provides:
    PageText       — dataclass for one parsed page (text + provenance)
    load_page_texts — load non-empty page text sorted by corpus order

Shared page-resolution utilities used by both the hypergraph builder
and the evidence builder:
    iter_page_dirs, page_number_from_dir, read_source_metadata,
    manifest_order, source_ref, global_page_number
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping


@dataclass(frozen=True)
class PageText:
    """One parsed page used by the hypergraph builder."""

    page_number: int
    pdf: str
    page: int
    text: str

    @property
    def id(self) -> str:
        return f"page_{self.page_number:04d}"

    @property
    def source_id(self) -> str:
        if self.pdf:
            return f"{self.pdf}:page_{self.page:04d}"
        return self.id

    @property
    def source_key(self) -> str:
        if self.pdf:
            return f"{self.pdf}:p{self.page}"
        return f"p{self.page_number}"

    @property
    def source_location(self) -> dict[str, Any]:
        return {"pdf": self.pdf, "page": self.page}


def load_page_texts(parsed_dir: str | Path) -> List[PageText]:
    """Load non-empty page text as a list sorted by corpus page order."""
    root = Path(parsed_dir)
    if not root.exists():
        raise FileNotFoundError(f"Parsed directory not found: {root}")

    page_dirs = iter_page_dirs(root)
    order = manifest_order(root)
    pages: list[PageText] = []
    for index, page_dir in enumerate(page_dirs, start=1):
        text_path = page_dir / "text.txt"
        if not text_path.exists():
            raise FileNotFoundError(f"Missing parsed text file: {text_path}")
        text = text_path.read_text(encoding="utf-8")
        if not text.strip():
            continue

        local_page = page_number_from_dir(page_dir)
        metadata = read_source_metadata(page_dir)
        pdf, source_page = source_ref(metadata, page_dir, local_page)
        global_page = global_page_number(
            metadata,
            order.get((pdf, source_page), index),
        )
        pages.append(
            PageText(
                page_number=global_page,
                pdf=pdf,
                page=source_page,
                text=text,
            )
        )

    if not pages:
        raise ValueError(f"No non-empty page_*/text.txt files found under: {root}")
    return sorted(pages, key=lambda page: page.page_number)


# ---------------------------------------------------------------------------
# Page directory discovery
# ---------------------------------------------------------------------------


def iter_page_dirs(root: Path) -> list[Path]:
    """Return sorted page_* directories under *root*.

    Tries direct children first; falls back to nested
    ``<source_dir>/page_*`` layout.
    """
    direct = [path for path in root.glob("page_*") if path.is_dir()]
    if direct:
        return sorted(direct, key=lambda path: (_page_sort_number(path), str(path)))

    nested = [
        page_dir
        for source_dir in sorted(root.iterdir())
        if source_dir.is_dir()
        and source_dir.name != "_sources"
        and not source_dir.name.startswith(".")
        for page_dir in source_dir.glob("page_*")
        if page_dir.is_dir()
    ]
    if not nested:
        return []
    return sorted(nested, key=lambda path: (_page_sort_number(path), str(path)))


def _page_sort_number(page_dir: Path) -> int:
    """Sort key: prefer global_page_number from metadata, else dir number."""
    metadata = read_source_metadata(page_dir)
    value = metadata.get("global_page_number")
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    return page_number_from_dir(page_dir)


# ---------------------------------------------------------------------------
# Source metadata helpers
# ---------------------------------------------------------------------------


def read_source_metadata(page_dir: Path) -> dict[str, Any]:
    """Read ``source.json`` from a page directory, or return ``{}``."""
    source_path = page_dir / "source.json"
    if not source_path.exists():
        return {}
    with source_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def manifest_order(root: Path) -> dict[tuple[str, int], int]:
    """Build a ``(pdf, page) → global_page_number`` map from ``manifest.json``."""
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except Exception:
        return {}

    order: dict[tuple[str, int], int] = {}
    for index, item in enumerate(manifest.get("pages", []) or [], start=1):
        if not isinstance(item, Mapping):
            continue
        pdf, page = source_ref(item, root, index)
        order[(pdf, page)] = int(item.get("global_page_number", index))
    return order


def source_ref(
    metadata: Mapping[str, Any],
    page_dir: Path,
    fallback_page: int,
) -> tuple[str, int]:
    """Extract ``(pdf_name, page_number)`` from source metadata."""
    pdf = str(
        metadata.get("pdf")
        or metadata.get("source_pdf_name")
        or Path(str(metadata.get("source_pdf", ""))).name
        or page_dir.parent.name
    ).strip()
    page_value = (
        metadata.get("page")
        or metadata.get("source_page")
        or metadata.get("source_page_number")
        or fallback_page
    )
    return pdf, int(page_value)


def global_page_number(metadata: Mapping[str, Any], fallback: int) -> int:
    """Return the global page number from metadata, or *fallback*."""
    value = metadata.get("global_page_number")
    if value is None:
        return fallback
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def page_number_from_dir(page_dir: Path) -> int:
    """Extract the numeric page number from a ``page_NNNN`` directory name."""
    match = re.fullmatch(r"page_(\d+)", page_dir.name)
    if match is None:
        raise ValueError(f"Invalid page directory name: {page_dir.name}")
    return int(match.group(1))
