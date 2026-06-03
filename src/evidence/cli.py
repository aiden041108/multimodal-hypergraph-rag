"""Command line entry point for raw Evidence Block construction."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from .builder import build_evidence_blocks_from_parsed_pages

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARSED_PAGES_ROOT = PROJECT_ROOT / "data" / "parsed_pages"
EVIDENCE_BLOCKS_ROOT = PROJECT_ROOT / "data" / "evidence_blocks"
DEFAULT_OCR_LANG = "eng"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build raw Evidence Blocks for one parsed document directory."
    )
    parser.add_argument(
        "document_dir",
        help="Directory name under data/parsed_pages, for example: 19810010135_979f998ca78b.",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip tesseract OCR and keep raw.ocr_text empty.",
    )
    parser.add_argument(
        "--no-vlm",
        action="store_true",
        help="Skip VLM figure descriptions and keep raw.vlm_text empty.",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help="LiteLLM model for VLM descriptions. If omitted, LITELLM_MODEL is used.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    use_vlm = not args.no_vlm
    vlm_model = args.vlm_model or os.environ.get("LITELLM_MODEL")
    if use_vlm and not vlm_model:
        parser.error("Set --vlm-model or LITELLM_MODEL, or rerun with --no-vlm.")

    parsed_dir = PARSED_PAGES_ROOT / args.document_dir
    if not parsed_dir.exists():
        parser.error(f"Parsed document directory not found: {parsed_dir}")

    output_path = build_evidence_blocks_from_parsed_pages(
        parsed_dir=parsed_dir,
        output_dir=EVIDENCE_BLOCKS_ROOT,
        use_ocr=not args.no_ocr,
        ocr_lang=DEFAULT_OCR_LANG,
        use_vlm=use_vlm,
        vlm_model=vlm_model if use_vlm else None,
    )
    print(f"Wrote Evidence Blocks: {output_path}")


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return

    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            key, value = parse_env_line(raw_line)
            if key is not None and key not in os.environ:
                os.environ[key] = value


def parse_env_line(raw_line: str) -> tuple[Optional[str], str]:
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None, ""
    key, value = line.split("=", 1)
    return key.strip(), value.strip().strip("\"'")


if __name__ == "__main__":
    main()
