"""Evaluation command dispatcher."""

from __future__ import annotations

import argparse
import sys

from . import rq1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run project evaluation tasks.")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("rq1", help="Run RQ1 evaluation over an existing QA set.")

    if len(sys.argv) > 1 and sys.argv[1] in {"-h", "--help"}:
        parser.print_help()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "rq1":
        rq1.main(sys.argv[2:])
        return

    parser.print_help()
    raise SystemExit(2)


if __name__ == "__main__":
    main()
