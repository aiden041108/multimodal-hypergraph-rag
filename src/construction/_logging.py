"""Minimal logging replacement for RunReport."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("construction")


class RunReport:
    """Drop-in replacement for the old RunReport using Python logging."""

    def __init__(self, output_root: str | Path, title: str) -> None:
        self.title = title
        logger.info("Run: %s", title)

    def success(self, *, stage: str, item_id: str, message: str, **details: Any) -> None:
        logger.info("[%s] %s: %s", stage, item_id, message)

    def warning(self, *, stage: str, item_id: str, message: str, **details: Any) -> None:
        logger.warning("[%s] %s: %s", stage, item_id, message)

    def error(
        self,
        *,
        stage: str,
        item_id: str,
        error: Exception,
        handled: bool,
        message: Optional[str] = None,
        **details: Any,
    ) -> None:
        logger.error("[%s] %s: %s (handled=%s)", stage, item_id, message or str(error), handled)

    def write_summary(self) -> Path:
        logger.info("Run complete: %s", self.title)
        return Path("/dev/null")
