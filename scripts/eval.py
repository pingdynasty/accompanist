"""Evaluate a checkpoint and write a report (DEL6 M1, DEL5 M2).

By default this runs the M1 model-free evaluation suite (DEL6) on a checkpoint
over the scripted performances and writes ``report.md`` and ``metrics.json``,
comparing the run with a baseline (if supplied) and with previous runs.

With ``--m2`` it runs the M2 (DEL5) evaluation on a multi-part band checkpoint
and writes the three-group report: form/chord-position error over the standard
charts, per-part harmonic agreement and groove against the real rhythm-section
reference ranges, and band responsiveness over the DEL6 stimuli.

Run outputs that are not fixtures go under ``$RUNS_DIR/eval/`` and are never
committed. Pass ``--out`` to write elsewhere (the smoke test uses a temp dir).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.eval import evaluate_checkpoint, evaluate_m2_checkpoint  # noqa: E402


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
    parser.add_argument("--baseline", help="baseline file of reference values/ranges (M1 only)")
    parser.add_argument(
        "--context-window",
        type=int,
        default=None,
        help=(
            "trailing tokens a trained model is shown when decoding; must match "
            "the training window (seq_len) because the model learned absolute "
            "positions only over 0..seq_len (default: the seq_len recorded in the "
            "checkpoint, else max_seq_len). The documented m1-duet checkpoint "
            "predates that record and must be evaluated with --context-window 256. "
            "(M1 only.)"
        ),
    )
    parser.add_argument(
        "--m2",
        action="store_true",
        help="evaluate a multi-part M2 band checkpoint (DEL5) instead of M1.",
    )
    parser.add_argument(
        "--choruses",
        type=int,
        default=100,
        help="M2: choruses of each progression type to score (DEL5 target: 100).",
    )
    parser.add_argument(
        "--charts",
        help="M2: comma-separated progression types (default: all standard charts).",
    )
    parser.add_argument(
        "--keys",
        help="M2: comma-separated key pitch classes 0..11 (default: all 12).",
    )
    parser.add_argument(
        "--reference",
        help="M2: reference stats file (default: the committed reference).",
    )
    parser.add_argument(
        "--real-pairs",
        help=(
            "M2: real-source stage_c test subset directory (accompanist-idseq-v1 "
            "with records.jsonl). Measures the real rhythm-section ranges "
            "(FiloBass/JazzSAMBA/Groove) and compares the band's output against "
            "them in a separate report section."
        ),
    )
    parser.add_argument(
        "--filobass-charts",
        help=(
            "M2: FiloBass root (or its musicxml/ directory) of charted scores. "
            "Measures the real bass harmonic-agreement range from the chord "
            "symbols the aligned stems lack, folded into the real-pair section. "
            "Used with --real-pairs."
        ),
    )
    parser.add_argument(
        "--max-decode-bars",
        type=int,
        default=None,
        help=(
            "M2: cap the bars a trained band decodes per unit so the "
            "form/chord-position scan stays tractable (the realized coverage is "
            "recorded in the report). Every decoded beat is still judged."
        ),
    )
    parser.add_argument(
        "--decode-seed",
        type=int,
        default=0,
        help=(
            "M2: seed for the band's seeded sampling decode, so the score is "
            "reproducible (recorded in the report). Default 0."
        ),
    )
    parser.add_argument(
        "--greedy-decode",
        action="store_true",
        help=(
            "M2: use the original greedy (argmax) band decode instead of the "
            "de-degenerated sampling decode, for a before/after comparison."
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


def _int_list(text: str | None) -> list[int] | None:
    if not text:
        return None
    return [int(x) for x in text.split(",") if x.strip() != ""]


def _str_list(text: str | None) -> list[str] | None:
    if not text:
        return None
    return [x.strip() for x in text.split(",") if x.strip() != ""]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_root = _resolve_out(args.out)
    history = Path(args.history) if args.history else out_root / "history.jsonl"

    if args.m2:
        result = evaluate_m2_checkpoint(
            checkpoint_path=args.checkpoint,
            out_dir=out_root,
            history_path=history,
            chart_names=_str_list(args.charts),
            key_pcs=_int_list(args.keys),
            choruses=args.choruses,
            reference_path=args.reference,
            real_pairs_path=args.real_pairs,
            filobass_charts_path=args.filobass_charts,
            max_decode_bars=args.max_decode_bars,
            decode_seed=args.decode_seed,
            greedy_decode=args.greedy_decode,
        )
        print(f"eval (M2): wrote {result.report_path}")
        print(f"  form.chord_position_error_rate: {_fmt(result.form.chord_position_error_rate)}")
        print(f"  form.chord_tone_agreement: {_fmt(result.form.chord_tone_agreement)}")
        rf = result.responsiveness.get("responded_fraction")
        print(f"  responsiveness.responded_fraction: {_fmt(rf)}")
        for part in sorted(result.parts):
            print(f"  part {part}: {sorted(result.parts[part].metrics)}")
        if result.real_pairs is not None:
            rp = result.real_pairs
            print(
                f"  real-pair sources: {rp.sources} "
                f"({rp.real_sequences} real sequences)"
            )
            print(
                f"  harmonic-agreement sources: {rp.harmonic_sources or 'none'}; "
                f"groove-only: {rp.groove_only_sources or 'none'}"
            )
        return 0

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


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    sys.exit(main())
