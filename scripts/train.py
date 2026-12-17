"""Training entry point (DEL4+).

Runs a training job with a wall-clock cap and writes a checkpoint and a metrics
file to $RUNS_DIR/<run-id>/, resumable from the latest checkpoint so a long run
can span several Worker tasks. Never run inside a gate; training runs only in
Worker tasks.

Not implemented yet.
"""

import argparse
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an accompanist model.")
    parser.add_argument("--config", help="training config file")
    parser.add_argument(
        "--max-minutes",
        type=float,
        help="wall-clock cap in minutes; stop and checkpoint before this",
    )
    parser.add_argument("--resume", help="checkpoint to resume from")
    parser.add_argument("--run-id", help="run id; output goes to $RUNS_DIR/<run-id>/")
    return parser.parse_args(argv)


def main() -> int:
    parse_args()
    print("train: not implemented yet (DEL4); see GOALS.md in the loop repo")
    return 1


if __name__ == "__main__":
    sys.exit(main())
