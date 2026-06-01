"""Command line entry point for page-first manual parsing."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split a PDF manual into page folders with text.txt, "
            "Docling DLA under crops/, and full-page PNGs."
        )
    )
    parser.add_argument("pdf_path", nargs="?", help="Path to the input PDF.")
    parser.add_argument(
        "--pdf-path",
        "--pdf_path",
        dest="pdf_path_option",
        help="Path to the input PDF.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/parsed_pages",
        help="Root directory for page-level parsing outputs.",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help="Optional 1-based page selection, for example: 1-3,7,10.",
    )
    parser.add_argument(
        "--png-dpi",
        type=int,
        default=150,
        help="DPI for full-page and crop PNG rendering.",
    )
    args = parser.parse_args()
    pdf_path = args.pdf_path_option or args.pdf_path
    if pdf_path is None:
        parser.error("PDF path is required.")

    load_hf_token(PROJECT_ROOT / ".env")

    process_manual_pages = import_process_manual_pages()

    result = process_manual_pages(
        pdf_path=pdf_path,
        output_dir=args.output_dir,
        page_numbers=parse_page_numbers(args.pages),
        png_dpi=args.png_dpi,
    )
    print(f"Wrote page parsing outputs under: {result.output_root}")
    print(f"Pages processed: {len(result.pages)}")
    for page in result.pages:
        print(f"- page {page.page_number}: {page.page_dir}")


def import_process_manual_pages() -> Callable:
    if __package__:
        from .page_processor import process_manual_pages
    else:
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.parsing.page_processor import process_manual_pages

    return process_manual_pages


def load_hf_token(env_path: Path) -> None:
    if "HF_TOKEN" in os.environ:
        return

    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "HF_TOKEN":
                os.environ["HF_TOKEN"] = value.strip().strip("\"'")
                return

    raise RuntimeError("HF_TOKEN is not set. Add HF_TOKEN=... to .env.")


def parse_page_numbers(value: Optional[str]) -> Optional[List[int]]:
    if value is None or not value.strip():
        return None

    pages = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if start > end:
                raise ValueError(f"Invalid page range: {part}")
            pages.update(range(start, end + 1))
        else:
            pages.add(int(part))

    if any(page < 1 for page in pages):
        raise ValueError("Page numbers are 1-based and must be positive.")
    return sorted(pages)


if __name__ == "__main__":
    main()
