"""Regenerate the tiny duet-pair fixture for the NLL-baseline tests (``nll_duet/``).

The fixture is a duet-pair dataset: one ``accompanist-idseq-v1`` directory per
split (``train``/``validation``/``test``) with a ``records.jsonl`` sidecar, as
written by :func:`accompanist.duet.write_duet_dataset`. Each pair is a short
performer melody over a bass line on the default tokenizer grid; a handful of
distinct tunes make the split-by-tune assignment fill all three splits. It exists
so the NLL-baseline tests can select parameters on validation and score test
without MMA, a subprocess or the network. Run with::

    python tests/fixtures/make_nll_duet_fixture.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from accompanist.duet import SOURCE_WEIMAR, make_pair, write_duet_dataset  # noqa: E402
from accompanist.splits import SPLITS  # noqa: E402
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig  # noqa: E402

# A few melodic and bass shapes so the tunes are not all identical; the n-gram
# and the rule-based baseline then have some variety to be scored on.
_MELODIES = (
    (60, 62, 64, 65, 67, 65, 64, 62),
    (67, 65, 64, 62, 60, 62, 64, 67),
    (64, 67, 72, 67, 64, 60, 64, 67),
)
_BASSES = (
    (36, 43, 40, 43),
    (36, 36, 43, 43),
    (40, 43, 36, 43),
)


def _notes(pitches, step_beats: float, duration: float) -> list[Note]:
    return [
        Note(pitch, 80, i * step_beats, i * step_beats + duration)
        for i, pitch in enumerate(pitches)
    ]


def main() -> int:
    tokenizer = Tokenizer(TokenizerConfig())
    pairs = []
    for i in range(24):
        melody = _notes(_MELODIES[i % len(_MELODIES)], 0.5, 0.5)
        bass = _notes(_BASSES[i % len(_BASSES)], 1.0, 1.0)
        pairs.append(
            make_pair(
                melody,
                bass,
                tokenizer,
                source=SOURCE_WEIMAR,
                tune_id=f"tune-{i:02d}",
                synthetic=True,
            )
        )
    out = Path(__file__).resolve().parent / "nll_duet"
    summary = write_duet_dataset(out, pairs, tokenizer.config)
    counts = {s: summary["splits"][s]["pairs"] for s in SPLITS}
    print(f"wrote {out} with {summary['totals']['pairs']} pairs, per split {counts}")
    for s in SPLITS:
        if summary["splits"][s]["pairs"] == 0:
            raise SystemExit(f"split {s!r} is empty; adjust the tunes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
