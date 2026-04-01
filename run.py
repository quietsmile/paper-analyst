#!/usr/bin/env python3
"""Entry point for Paper Deep Analysis Agent System."""

import argparse
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

def main():
    parser = argparse.ArgumentParser(
        description="Paper Deep Analysis Agent — generates high-confidence research insights"
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--arxiv", nargs="+", metavar="URL", help="arXiv URL(s)")
    input_group.add_argument("--pdf", nargs="+", metavar="FILE", help="PDF file path(s)")
    input_group.add_argument("--text", nargs="+", metavar="TEXT", help="Raw text / abstract")
    input_group.add_argument("--paper", nargs="+", metavar="FILE_OR_URL", help="Auto-detect type")

    args = parser.parse_args()

    sources = []
    if args.arxiv:
        sources = args.arxiv
    elif args.pdf:
        for p in args.pdf:
            if not Path(p).exists():
                print(f"Error: PDF not found: {p}", file=sys.stderr)
                sys.exit(1)
        sources = args.pdf
    elif args.text:
        sources = args.text
    elif args.paper:
        sources = args.paper

    if not sources:
        print("Error: No input provided", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("  Paper Deep Analysis Agent System")
    print("=" * 60)
    print(f"  Input: {sources[0][:80]}{'...' if len(sources[0]) > 80 else ''}")
    if len(sources) > 1:
        print(f"  + {len(sources)-1} more paper(s)")
    print("=" * 60)

    from main_agent import run_pipeline
    report_path, report = run_pipeline(sources)

    print("\n" + "=" * 60)
    print("  FINAL REPORT")
    print("=" * 60)
    print(report)
    print("\n" + "=" * 60)
    print(f"  Report saved to: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
