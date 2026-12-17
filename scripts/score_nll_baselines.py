"""Report NLL per token for the two DEL4 probabilistic baselines.

The script reads a duet-pair dataset (one ``accompanist-idseq-v1`` directory per
split, as written by ``scripts/build_duet_pairs.py``), selects each baseline's
parameters on the validation split only, and reports NLL per accompaniment token
on the validation and test splits:

- the rule-based accompanist made probabilistic (reserved mass and add-k k
  selected on validation);
- an n-gram over the accompaniment voice conditioned on the performer's current
  token (order selected on validation).

The test split is read only to report the final numbers, never during selection.
It is offline and deterministic: no MMA, no subprocess, no network, no GPU.

Example::

    python scripts/score_nll_baselines.py --dataset "$RUNS_DIR/m1_duet_pairs_nll"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.dataset import read_dataset  # noqa: E402
from accompanist.nll_baselines import (  # noqa: E402
    DEFAULT_NGRAM_K,
    NGramNLL,
    RuleBasedNLL,
    select_ngram,
    select_rulebased,
)
from accompanist.splits import SPLITS  # noqa: E402
from accompanist.tokenizer import Tokenizer  # noqa: E402


def _load_split(dataset: Path, split: str):
    split_dir = dataset / split
    ds = read_dataset(split_dir)
    return ds.sequences, ds.config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        help="duet-pair dataset root with train/validation/test subdirectories",
    )
    parser.add_argument(
        "--out",
        help="optional path to write the JSON report (printed to stdout regardless)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = Path(args.dataset)

    splits: dict[str, list[list[int]]] = {}
    config = None
    for split in SPLITS:
        sequences, cfg = _load_split(dataset, split)
        splits[split] = sequences
        config = cfg
    assert config is not None
    tokenizer = Tokenizer(config)

    train, val, test = splits["train"], splits["validation"], splits["test"]

    rb_sel = select_rulebased(train, val, tokenizer)
    rb = RuleBasedNLL.fit(
        train,
        tokenizer,
        k=rb_sel.k,
        reserved_mass=rb_sel.reserved_mass,
        swing=rb_sel.swing,
    )

    ng_sel = select_ngram(train, val, tokenizer)
    ng = NGramNLL.fit(
        train, tokenizer, max_history=ng_sel.order - 1, order=ng_sel.order,
        k=DEFAULT_NGRAM_K,
    )

    report = {
        "dataset": str(dataset),
        "vocab_size": len(tokenizer.vocab),
        "pairs": {name: len(seqs) for name, seqs in splits.items()},
        "rule_based": {
            "selected": {
                "k": rb_sel.k,
                "reserved_mass": rb_sel.reserved_mass,
                "swing": rb_sel.swing,
            },
            "nll_per_token": {
                "validation": rb.nll(val, tokenizer),
                "test": rb.nll(test, tokenizer),
            },
        },
        "ngram": {
            "selected": {"order": ng_sel.order, "k": ng_sel.k},
            "nll_per_token": {
                "validation": ng.nll(val, tokenizer),
                "test": ng.nll(test, tokenizer),
            },
        },
    }

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
