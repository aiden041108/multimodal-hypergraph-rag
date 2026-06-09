"""Command line entry point for directory-first manual parsing."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Parse all PDFs in a directory into one corpus-level parsed_pages output."
        )
    )
    parser.add_argument("input_dir", nargs="?", help="Directory containing input PDFs.")
    parser.add_argument(
        "--input-dir",
        "--input_dir",
        dest="input_dir_option",
        help="Directory containing input PDFs.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/parsed_pages",
        help="Root directory for corpus-level parsing outputs.",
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
    input_dir_raw = args.input_dir_option or args.input_dir
    if input_dir_raw is None:
        parser.error("Input directory is required.")

    from .io import resolve_input_path

    input_dir = resolve_input_path(input_dir_raw, PROJECT_ROOT)
    if not input_dir.exists():
        parser.error(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        parser.error(f"Expected a directory containing PDFs, got: {input_dir}")

    load_hf_token(PROJECT_ROOT / ".env")

    from .page_processor import process_manual_directory

    result = process_manual_directory(
        input_dir=input_dir,
        output_dir=args.output_dir,
        page_numbers=parse_page_numbers(args.pages),
        png_dpi=args.png_dpi,
    )
    print(f"Wrote corpus parsing outputs under: {result.output_root}", flush=True)
    print(f"Corpus ID: {result.corpus_id}", flush=True)
    print(f"PDFs processed: {len(result.source_results)}", flush=True)
    print(f"Pages parsed: {len(result.pages)}", flush=True)
    print(f"Manifest: {result.manifest_path}", flush=True)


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
