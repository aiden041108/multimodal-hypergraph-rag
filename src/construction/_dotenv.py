"""Shared .env file loader for CLI entry points."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def load_dotenv(env_path: Path) -> None:
    """Load environment variables from a .env file.

    Already-set system environment variables are never overwritten.
    Blank lines, comments (starting with ``#``), and lines without ``=``
    are silently skipped.
    """
    if not env_path.exists():
        return

    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            key, value = parse_env_line(raw_line)
            if key is not None and key not in os.environ:
                os.environ[key] = value


def parse_env_line(raw_line: str) -> tuple[Optional[str], str]:
    """Parse a single line from a ``.env`` file.

    Returns ``(key, value)`` on success or ``(None, "")`` for lines that
    should be skipped (blank, comments, missing ``=``).
    """
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None, ""
    key, value = line.split("=", 1)
    return key.strip(), value.strip().strip("\"'")
