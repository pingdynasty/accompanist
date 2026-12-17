"""The detached training worker, launched by ``make train``; not run by hand.

It runs in its own session and process group so it outlives the launching tool
call and the Worker's session, stopping at its wall-clock cap with a resumable
checkpoint. It takes ownership of the GPU lock while it runs and releases it on
exit, so a crash leaves a stale lock the next ``make train`` takes over.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import gpulock
from .config import TrainConfig
from .runner import FAILED, RunPaths, run_training


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detached accompanist training worker.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = RunPaths(Path(args.run_dir))
    config = TrainConfig.from_file(args.config)
    lock = gpulock.lock_path(paths.root.parent)

    gpulock.update(lock, os.getpid())
    try:
        outcome = run_training(
            paths,
            config,
            run_id=args.run_id,
            max_minutes=args.max_minutes,
            resume=args.resume,
        )
    finally:
        gpulock.release(lock, os.getpid())
    return 1 if outcome == FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
