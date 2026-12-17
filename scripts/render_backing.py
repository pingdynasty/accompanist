"""Render MMA backing tracks from the standard charts in all 12 keys.

Renders the standard charts (:mod:`accompanist.charts`) with MMA across all 12
keys and a small range of tempos, extracts the bass part, tokenizes it onto the
common grid and writes the documented ``accompanist-backing-v1`` layout under
``$RUNS_DIR`` or ``$DATA_DIR`` (never committed). See
:mod:`accompanist.mma_render` for the on-disk layout and per-unit metadata.

This launches MMA once per unit, so it runs only in a Worker task, never in a
gate. MMA must be on PATH.

Examples::

    python scripts/render_backing.py --out "$RUNS_DIR/backing"
    python scripts/render_backing.py --out "$RUNS_DIR/backing" \
        --charts blues_major --tempos 120 --keys C,F
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.charts import NOTE_NAMES, STANDARD_CHARTS, enumerate_specs  # noqa: E402
from accompanist.mma_render import DEFAULT_PART, render_backing_set  # noqa: E402

DEFAULT_TEMPOS = (120, 160)
DEFAULT_GROOVE = "Swing"
DEFAULT_CHORUSES = 2


def _default_out() -> str:
    base = os.environ.get("RUNS_DIR") or os.environ.get("DATA_DIR")
    if not base:
        raise SystemExit("set RUNS_DIR or DATA_DIR, or pass --out")
    return str(Path(base) / "backing")


def _parse_keys(value: str | None) -> list[int] | None:
    if not value:
        return None
    keys: list[int] = []
    for name in (v.strip() for v in value.split(",") if v.strip()):
        if name not in NOTE_NAMES:
            raise SystemExit(f"unknown key {name!r}; choose from {', '.join(NOTE_NAMES)}")
        keys.append(NOTE_NAMES.index(name))
    return keys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render MMA backing tracks.")
    parser.add_argument("--out", help="output directory (default: $RUNS_DIR/backing)")
    parser.add_argument(
        "--charts",
        help=f"comma-separated charts (default: all; {', '.join(STANDARD_CHARTS)})",
    )
    parser.add_argument(
        "--keys", help="comma-separated key names (default: all 12)"
    )
    parser.add_argument(
        "--tempos",
        default=",".join(str(t) for t in DEFAULT_TEMPOS),
        help=f"comma-separated tempos in BPM (default: {','.join(str(t) for t in DEFAULT_TEMPOS)})",
    )
    parser.add_argument("--groove", default=DEFAULT_GROOVE, help="MMA groove")
    parser.add_argument(
        "--choruses", type=int, default=DEFAULT_CHORUSES, help="passes through the chart"
    )
    parser.add_argument(
        "--part", default=DEFAULT_PART, help="MMA part to tokenize (default: Bass)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    charts = None
    if args.charts:
        charts = [c.strip() for c in args.charts.split(",") if c.strip()]
        for name in charts:
            if name not in STANDARD_CHARTS:
                known = ", ".join(STANDARD_CHARTS)
                raise SystemExit(f"unknown chart {name!r}; choose from {known}")
    keys = _parse_keys(args.keys)
    tempos = [int(t.strip()) for t in args.tempos.split(",") if t.strip()]

    specs = enumerate_specs(
        charts=charts,
        keys=keys,
        tempos=tempos,
        groove=args.groove,
        choruses=args.choruses,
    )
    out = Path(args.out) if args.out else Path(_default_out())
    meta = render_backing_set(out, specs, part=args.part)

    with (out / "units.jsonl").open() as fh:
        records = [json.loads(line) for line in fh]
    total_tokens = sum(r["num_tokens"] for r in records)
    total_notes = sum(r["num_notes"] for r in records)

    print(f"render_backing: wrote {out}")
    print(f"  charts: {list(meta['charts'])}")
    print(f"  keys: {len(meta['keys'])}  tempos: {meta['tempos']}  choruses: {meta['choruses']}")
    print(f"  units: {meta['num_units']}  part: {meta['part']}  groove: {meta['groove']}")
    print(f"  total notes: {total_notes}  total tokens: {total_tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
