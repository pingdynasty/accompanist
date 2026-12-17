"""Evaluate a checkpoint and write a report (DEL6).

One command evaluates a checkpoint on a fixed split and writes a report comparing
it with the baseline and previous runs.

Not implemented yet.
"""

import argparse
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an accompanist checkpoint.")
    parser.add_argument("--checkpoint", help="checkpoint to evaluate")
    parser.add_argument("--split", default="test", help="data split to evaluate on")
    parser.add_argument("--out", help="report output path")
    return parser.parse_args(argv)


def main() -> int:
    parse_args()
    print("eval: not implemented yet (DEL6); see GOALS.md in the loop repo")
    return 1


if __name__ == "__main__":
    sys.exit(main())
