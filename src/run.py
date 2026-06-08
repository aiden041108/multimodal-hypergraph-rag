"""Unified CLI entry point.

Usage:
    python -m src.run <pdf_or_directory>
    python -m src.run data/raw/gnn --model openai/gpt-5.4
    python -m src.run data/raw/gnn/20-gnn-1.pdf --pages 1-5
"""

from src.construction.pipeline import main

if __name__ == "__main__":
    main()
