"""Build an M1 training dataset from existing loaders (PH3 prep utility).

Converts the FiloBass basslines and the Weimar solos into the explicit
tokenized-id-sequence format the M1 trainer reads
(:mod:`accompanist.dataset`, ``accompanist-idseq-v1``): a directory with a
``meta.json`` and a ``sequences.jsonl`` of one id list per track or solo, on the
default tokenizer grid and vocabulary.

Each source line becomes one sequence. Weimar solos carry reserved ``CHORD`` and
``CHORUS`` markers that the default M1 vocabulary does not include; those markers
are dropped here (M1 neither emits nor consumes them), leaving the note and grid
tokens. Output goes under ``$RUNS_DIR`` or ``$DATA_DIR`` and is never committed.

Examples::

    python scripts/build_m1_dataset.py --out "$RUNS_DIR/m1_smoke_dataset" \
        --sources filobass --limit-filobass 8
    python scripts/build_m1_dataset.py --out "$RUNS_DIR/m1_dataset"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.dataset import write_dataset  # noqa: E402
from accompanist.filobass import load_filobass  # noqa: E402
from accompanist.tokenizer import Tokenizer, TokenizerConfig, TokenType  # noqa: E402
from accompanist.weimar import load_solos  # noqa: E402

_DROP = (TokenType.CHORD, TokenType.CHORUS)


def _default_out() -> str:
    base = os.environ.get("RUNS_DIR") or os.environ.get("DATA_DIR")
    if not base:
        raise SystemExit("set RUNS_DIR or DATA_DIR, or pass --out")
    return str(Path(base) / "m1_dataset")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an M1 id-sequence dataset.")
    parser.add_argument("--out", help="output dataset directory (default: $RUNS_DIR/m1_dataset)")
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("DATA_DIR"),
        help="dataset root holding filobass/ and wjazzd/ (default: $DATA_DIR)",
    )
    parser.add_argument(
        "--sources",
        default="filobass,weimar",
        help="comma-separated sources to include: filobass, weimar",
    )
    parser.add_argument("--limit-filobass", type=int, default=None)
    parser.add_argument("--limit-weimar", type=int, default=None)
    parser.add_argument(
        "--min-len", type=int, default=16, help="drop sequences shorter than this many ids"
    )
    return parser.parse_args(argv)


def _ids(tokenizer: Tokenizer, tokens) -> list[int]:
    kept = [t for t in tokens if t.type not in _DROP]
    return tokenizer.vocab.encode_ids(kept)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.data_dir:
        raise SystemExit("set DATA_DIR or pass --data-dir")
    data_dir = Path(args.data_dir)
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    tokenizer = Tokenizer(TokenizerConfig())

    sequences: list[list[int]] = []
    counts: dict[str, int] = {}

    if "filobass" in sources:
        kept = 0
        for track in load_filobass(data_dir, tokenizer=tokenizer, limit=args.limit_filobass):
            if not track.tokens:
                continue
            ids = _ids(tokenizer, track.tokens)
            if len(ids) >= args.min_len:
                sequences.append(ids)
                kept += 1
        counts["filobass"] = kept

    if "weimar" in sources:
        db = data_dir / "wjazzd" / "wjazzd.db"
        if not db.is_file():
            raise SystemExit(f"weimar database not found at {db}")
        kept = 0
        for i, solo in enumerate(load_solos(db)):
            if args.limit_weimar is not None and i >= args.limit_weimar:
                break
            if not solo.tokens:
                continue
            ids = _ids(tokenizer, solo.tokens)
            if len(ids) >= args.min_len:
                sequences.append(ids)
                kept += 1
        counts["weimar"] = kept

    if not sequences:
        raise SystemExit("no sequences produced; check --sources and --data-dir")

    out = Path(args.out) if args.out else Path(_default_out())
    total_tokens = sum(len(s) for s in sequences)
    write_dataset(
        out,
        sequences,
        tokenizer.config,
        extra_meta={"sources": counts},
    )
    print(f"build_m1_dataset: wrote {out}")
    print(f"  sequences: {len(sequences)} ({counts})")
    print(f"  total ids: {total_tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
