"""Root wrapper for ``python -m src.evaluation``."""

from __future__ import annotations

import sys

from src.evaluation.cli import main


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] not in {"rq1", "-h", "--help"}:
        sys.argv.insert(1, "rq1")
        if not any(
            arg in {"--all", "--validate-only"}
            or arg == "--limit"
            or arg.startswith("--limit=")
            for arg in sys.argv[2:]
        ):
            sys.argv.append("--all")
    main()
