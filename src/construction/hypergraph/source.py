"""Load parsed page text produced by src/parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class PageText:
    page_number: int
    page_dir: Path
    text_path: Path
    text: str

    @property
    def id(self) -> str:
        return f"page_{self.page_number:04d}"


def load_page_texts(parsed_dir: str | Path) -> List[PageText]:
    root = Path(parsed_dir)
    if not root.exists():
        raise FileNotFoundError(f"Parsed directory not found: {root}")

    pages = []
    for page_dir in sorted(root.glob("page_*")):
        if not page_dir.is_dir():
            continue
        page_number = _page_number_from_dir(page_dir)
        text_path = page_dir / "text.txt"
        if not text_path.exists():
            raise FileNotFoundError(f"Missing parsed text file: {text_path}")
        text = text_path.read_text(encoding="utf-8")
        if not text.strip():
            continue
        pages.append(
            PageText(
                page_number=page_number,
                page_dir=page_dir,
                text_path=text_path,
                text=text,
            )
        )

    if not pages:
        raise ValueError(f"No non-empty page_*/text.txt files found under: {root}")
    return pages


def _page_number_from_dir(page_dir: Path) -> int:
    match = re.fullmatch(r"page_(\d+)", page_dir.name)
    if match is None:
        raise ValueError(f"Invalid page directory name: {page_dir.name}")
    return int(match.group(1))
