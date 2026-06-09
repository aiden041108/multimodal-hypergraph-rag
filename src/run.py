"""Unified CLI entry point.

Usage:
    python -m src.run <pdf_directory>
    python -m src.run data/raw/gnn --model openai/gpt-5.4
"""

from src.construction.pipeline import main

if __name__ == "__main__":
    main()
