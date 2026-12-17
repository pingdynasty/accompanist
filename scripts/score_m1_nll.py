"""Report a trained M1 model's NLL per accompaniment token (DEL4 M1 evaluation).

Loads a trained-format checkpoint and scores its negative log-likelihood (NLL)
per accompaniment token on the validation and test splits of a duet-pair dataset
(one ``accompanist-idseq-v1`` directory per split, as written by
``scripts/build_duet_pairs.py``). The tokens scored are exactly those the
probabilistic baselines score (``scripts/score_nll_baselines.py``), so the model
and baseline numbers are over the same tokens and the same test split and can be
compared directly.

The model needs no hyperparameter selection, so it may read the test split
directly; validation and test are still reported separately for comparability
with the baselines. The dataset's tokenizer config must match the checkpoint's,
or the ids would not be valid for the model.

It is offline and deterministic: no MMA, no subprocess, no network, no GPU.

Each scored position is scored on its training-window trailing context (its
trailing ``context_window`` tokens, the trainer's ``seq_len``), evaluated in
batches so a long sequence takes a handful of forward passes rather than one per
token. A duet pair is tens of thousands of tokens, so scoring every pair in a
split is still many hours of CPU; ``--max-pairs`` scores a deterministic,
evenly-spaced subsample of pairs per split so the number can be produced within a
compute budget, at the cost of reporting over a subset of pairs (the token set
scored on each pair is unchanged).

Example::

    python scripts/score_m1_nll.py --checkpoint "$RUNS_DIR/m1-duet-001/checkpoints/step_5000.ckpt" \
        --dataset "$RUNS_DIR/m1_duet_pairs_nll" --max-pairs 60 --window 256
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.dataset import read_dataset, tokenizer_config_to_dict  # noqa: E402
from accompanist.m1_nll import M1NLLScorer  # noqa: E402
from accompanist.splits import SPLITS  # noqa: E402

_DEFAULT_DATASET = "$RUNS_DIR/m1_duet_pairs_nll"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="trained-format M1 checkpoint (a step_<n>.ckpt file)",
    )
    parser.add_argument(
        "--dataset",
        default=_DEFAULT_DATASET,
        help=(
            "duet-pair dataset root with train/validation/test subdirectories "
            f"(default: {_DEFAULT_DATASET})"
        ),
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help=(
            "score at most this many pairs per split, chosen as a deterministic, "
            "evenly-spaced subsample across the split's pairs (default: all pairs). "
            "Each scored position is still scored on its full trailing context; "
            "only the set of pairs is reduced, to fit a compute budget."
        ),
    )
    parser.add_argument(
        "--window",
        type=int,
        default=None,
        help=(
            "trailing context tokens each position is scored on; must equal the "
            "training window (seq_len) the model trained on, because the model "
            "learned absolute positions only over 0..seq_len (default: the "
            "seq_len recorded in the checkpoint, else max_seq_len). The documented "
            "m1-duet checkpoint predates that record and must be scored with "
            "--window 256."
        ),
    )
    parser.add_argument(
        "--out",
        help="optional path to write the JSON report (printed to stdout regardless)",
    )
    return parser.parse_args(argv)


def evenly_spaced_indices(n_total: int, max_pairs: int | None) -> list[int]:
    """Deterministic evenly-spaced pair indices for an optional subsample.

    Returns every index ``range(n_total)`` when ``max_pairs`` is ``None`` or is at
    least ``n_total``; otherwise ``max_pairs`` indices spread across ``[0,
    n_total)`` as ``int(i * n_total / max_pairs)``. The step is at least one, so
    the indices are strictly increasing and distinct, and the spread covers the
    whole split (the pairs are grouped by tune, so an even spread touches many
    tunes rather than one region).
    """
    if max_pairs is None or max_pairs >= n_total:
        return list(range(n_total))
    if max_pairs < 1:
        raise ValueError("max_pairs must be >= 1")
    return [int(i * n_total / max_pairs) for i in range(max_pairs)]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = Path(os.path.expanduser(os.path.expandvars(args.dataset)))

    scorer = M1NLLScorer.from_checkpoint(args.checkpoint, context_window=args.window)

    nlls: dict[str, dict[str, float | int]] = {}
    pair_counts: dict[str, int] = {}
    scored_pairs: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        loaded = read_dataset(dataset / split)
        if tokenizer_config_to_dict(loaded.config) != tokenizer_config_to_dict(
            scorer.config
        ):
            raise SystemExit(
                f"dataset split {split!r} tokenizer config does not match the "
                "checkpoint; the ids would not be valid for the model"
            )
        pair_counts[split] = len(loaded.sequences)
        if split == "train":
            # Train pairs are not scored; the model needs no selection.
            continue
        indices = evenly_spaced_indices(len(loaded.sequences), args.max_pairs)
        sequences = [loaded.sequences[i] for i in indices]
        result = scorer.nll(sequences)
        nlls[split] = {
            "nll_per_token": result.nll_per_token,
            "num_tokens": result.num_tokens,
        }
        scored_pairs[split] = {
            "pairs_scored": len(indices),
            "pairs_total": len(loaded.sequences),
            "selected_indices": indices,
        }

    report = {
        "checkpoint": args.checkpoint,
        "dataset": str(dataset),
        "vocab_size": len(scorer.vocab),
        "max_seq_len": scorer.max_seq_len,
        "context_window": scorer.context_window,
        "max_pairs": args.max_pairs,
        "pairs": pair_counts,
        "scored_pairs": scored_pairs,
        "model": {"nll_per_token": nlls},
    }

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
