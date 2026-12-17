"""Evaluate a checkpoint and write a report (DEL6).

Runs the model-free evaluation suite on a checkpoint over the scripted
performances and writes ``report.md`` and ``metrics.json``, comparing the run
with a baseline (if supplied) and with previous runs from the history index.

Run outputs that are not fixtures go under ``$RUNS_DIR/eval/`` and are never
committed. Pass ``--out`` to write elsewhere (the smoke test uses a temp dir).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.eval import evaluate_checkpoint  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an accompanist checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory to evaluate")
    parser.add_argument(
        "--out",
        help="output directory for the run (default: $RUNS_DIR/eval)",
    )
    parser.add_argument(
        "--history",
        help="run history index file (default: <out>/history.jsonl)",
    )
    parser.add_argument("--baseline", help="baseline file of reference values/ranges")
    parser.add_argument(
        "--context-window",
        type=int,
        default=None,
        help=(
            "trailing tokens a trained model is shown when decoding; must match "
            "the training window (seq_len) because the model learned absolute "
            "positions only over 0..seq_len (default: the seq_len recorded in the "
            "checkpoint, else max_seq_len). The documented m1-duet checkpoint "
            "predates that record and must be evaluated with --context-window 256."
        ),
    )
    return parser.parse_args(argv)


def _resolve_out(out: str | None) -> Path:
    if out:
        return Path(out)
    runs_dir = os.environ.get("RUNS_DIR")
    if not runs_dir:
        raise SystemExit(
            "no --out given and RUNS_DIR is not set; pass --out <dir> for the report"
        )
    return Path(runs_dir) / "eval"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_root = _resolve_out(args.out)
    history = Path(args.history) if args.history else out_root / "history.jsonl"

    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        out_dir=out_root,
        history_path=history,
        baseline_path=args.baseline,
        context_window=args.context_window,
    )
    print(f"eval: wrote {result.report_path}")
    for name in sorted(result.results):
        res = result.results[name]
        value = "n/a" if not res.applicable or res.value is None else f"{res.value:.4f}"
        print(f"  {name}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
