"""Command line entry point for raw Evidence Block construction."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from .builder import build_evidence_blocks_from_parsed_pages

PROJECT_ROOT = Path(__file__).resolve().parents[3]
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
        "--model",
        default=None,
        help="OpenAI model for VLM descriptions. If omitted, LLM_MODEL from .env is used.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")

    model = args.model or os.environ.get("LLM_MODEL")
    if not model:
        parser.error("Set --model or LLM_MODEL.")

    parsed_dir = PARSED_PAGES_ROOT / args.document_dir
    if not parsed_dir.exists():
        parser.error(f"Parsed document directory not found: {parsed_dir}")

    output_path = build_evidence_blocks_from_parsed_pages(
        parsed_dir=parsed_dir,
        output_dir=EVIDENCE_BLOCKS_ROOT,
        use_ocr=True,
        ocr_lang=DEFAULT_OCR_LANG,
        use_vlm=True,
        vlm_model=model,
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
