"""Check that a built duet dataset encodes a performer-dependent bass (DEL4).

Reads the token sequences of a built duet-pair split, decodes each pair back to
a performer part and a bass part, and measures how busy the bass is where the
performer is busy versus where the performer lays out -- using the dataset's own
regions, not any evaluation stimulus. A performer-independent walking bass plays
the same rate everywhere; a coupled bass plays fewer onsets per beat in busy
regions and more in sparse regions.

This is the cheap, data-level gate run before spending a training run on the
coupled data: if the built sequences do not demonstrably carry a
performer-dependent bass, the coupling needs rework and training should not
proceed. It is offline and deterministic: no MMA, subprocess, network or GPU.

Example::

    python scripts/check_coupling.py --dataset "$RUNS_DIR/m1_duet_pairs_reactive" \
        --split train --max-pairs 200
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.dataset import read_dataset  # noqa: E402
from accompanist.duet import ACCOMPANIMENT_VOICE, PERFORMER_VOICE  # noqa: E402
from accompanist.duet_coupling import (  # noqa: E402
    CouplingParams,
    performer_onset_rate,
)
from accompanist.tokenizer import Tokenizer, Vocabulary  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="built duet-pair dataset root")
    parser.add_argument("--split", default="train", help="split to check (default: train)")
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=200,
        help="check at most this many pairs, evenly spaced (default: 200)",
    )
    parser.add_argument("--out", help="optional path to also write the JSON report")
    return parser.parse_args(argv)


def _beat_of(start: float) -> int:
    return int(math.floor(start + 1e-9))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = Path(os.path.expanduser(os.path.expandvars(args.dataset)))
    loaded = read_dataset(dataset / args.split)
    config = loaded.config
    vocab = Vocabulary(config)
    tokenizer = Tokenizer(config)
    params = CouplingParams()

    n_total = len(loaded.sequences)
    if n_total == 0:
        raise SystemExit(f"split {args.split!r} has no sequences")
    step = max(1, n_total // args.max_pairs) if args.max_pairs else 1
    indices = list(range(0, n_total, step))[: args.max_pairs or n_total]

    beats = {"busy": 0, "sparse": 0, "medium": 0}
    bass_onsets = {"busy": 0, "sparse": 0, "medium": 0}
    for i in indices:
        tokens = vocab.decode_ids(list(loaded.sequences[i]))
        notes = tokenizer.decode(tokens)
        performer = [n for n in notes if n.voice == PERFORMER_VOICE]
        bass = [n for n in notes if n.voice == ACCOMPANIMENT_VOICE]
        if not bass:
            continue
        num_beats = max(_beat_of(max(n.start for n in notes)), 0) + 1
        rates = performer_onset_rate(performer, num_beats, params)

        def region(b: int, rates=rates) -> str:
            rate = rates[b] if 0 <= b < len(rates) else 0.0
            if rate >= params.busy_rate:
                return "busy"
            if rate <= params.sparse_rate:
                return "sparse"
            return "medium"

        for b in range(num_beats):
            beats[region(b)] += 1
        for n in bass:
            beats_b = _beat_of(n.start)
            bass_onsets[region(beats_b)] += 1

    per_beat = {
        r: (bass_onsets[r] / beats[r]) if beats[r] else 0.0 for r in beats
    }
    # The coupling took effect if, over the dataset's own regions, the bass plays
    # clearly fewer onsets per beat when the performer is busy than when the
    # performer is sparse.
    passed = per_beat["sparse"] > per_beat["busy"] + 0.25

    report = {
        "dataset": str(dataset),
        "split": args.split,
        "pairs_checked": len(indices),
        "pairs_total": n_total,
        "beats_by_region": beats,
        "bass_onsets_by_region": bass_onsets,
        "bass_onsets_per_beat": per_beat,
        "performer_dependent_bass": passed,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
