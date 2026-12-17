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

Example::

    python scripts/score_m1_nll.py --checkpoint "$RUNS_DIR/m1-duet-001/checkpoints/step_5000.ckpt" \
        --dataset "$RUNS_DIR/m1_duet_pairs_nll"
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
        "--out",
        help="optional path to write the JSON report (printed to stdout regardless)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = Path(os.path.expanduser(os.path.expandvars(args.dataset)))

    scorer = M1NLLScorer.from_checkpoint(args.checkpoint)

    nlls: dict[str, dict[str, float | int]] = {}
    pair_counts: dict[str, int] = {}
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
        result = scorer.nll(loaded.sequences)
        nlls[split] = {
            "nll_per_token": result.nll_per_token,
            "num_tokens": result.num_tokens,
        }

    report = {
        "checkpoint": args.checkpoint,
        "dataset": str(dataset),
        "vocab_size": len(scorer.vocab),
        "max_seq_len": scorer.max_seq_len,
        "pairs": pair_counts,
        "model": {"nll_per_token": nlls},
    }

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
