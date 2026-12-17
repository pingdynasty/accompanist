"""Training entry point (DEL4+).

``make train`` launches a training run detached and returns at once; the run
writes ``$RUNS_DIR/<run-id>/`` (pid, status.json, train.log, checkpoints,
metrics), enforces its own wall-clock cap and is resumable with ``--resume``.
``make train-wait RUN=<id>`` (``--wait <id>`` here) waits on that run, exiting 0
when it finished, 1 when it failed, 3 while it is still running. A GPU lock keeps
one run going at a time across tasks and cycles. Never run inside a gate;
training runs only in Worker tasks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.training.launch import launch, wait  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch or wait on an accompanist training run.")
    parser.add_argument(
        "--wait",
        metavar="RUN_ID",
        help="wait on an existing run instead of launching: exit 0/1/3 (finished/failed/running)",
    )
    parser.add_argument("--config", help="training config file (launch)")
    parser.add_argument("--run-id", help="run id; output goes to $RUNS_DIR/<run-id>/ (launch)")
    parser.add_argument(
        "--max-minutes",
        type=float,
        help="wall-clock cap in minutes; stop and checkpoint before this (launch)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from the latest checkpoint in the run directory (launch)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.wait is not None:
        return wait(args.wait)
    return launch(
        config=args.config,
        run_id=args.run_id,
        max_minutes=args.max_minutes,
        resume=args.resume,
    )


if __name__ == "__main__":
    sys.exit(main())
