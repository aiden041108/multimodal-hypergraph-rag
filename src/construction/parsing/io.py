"""Filesystem helpers for parsing artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "document"


def file_sha1(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_document_id(path: Path) -> str:
    """Create a readable ID that stays stable when the same PDF is re-parsed."""

    return f"{slugify(path.stem)}_{file_sha1(path)[:12]}"


def write_json(payload: Dict[str, Any], output_path: Path) -> Path:
    ensure_directory(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    return output_path


def write_text(text: str, output_path: Path) -> Path:
    ensure_directory(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(text.rstrip())
        handle.write("\n")
    return output_path

