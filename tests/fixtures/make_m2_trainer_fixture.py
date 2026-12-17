"""Regenerate the tiny M2 band training-dataset fixture (``m2_trainer/``).

The fixture is the split dataset that ``accompanist.duet.write_band_dataset``
emits (format ``accompanist.dataset.DATASET_FORMAT``): one directory per split,
each a ``meta.json`` (carrying the band tokenizer config, ``part_names``
included), a ``sequences.jsonl`` and a ``records.jsonl`` sidecar. It is built
fully offline -- no MMA and no network -- from a handful of small synthetic
multi-part band scores (performer + bass + piano + drums, with per-beat ``CHORD``
and per-bar ``CHORUS``), so the M2 smoke run and the trainer tests are
reproducible from the repo and gate-safe. The smoke config points at the ``train``
split. Run with::

    python tests/fixtures/make_m2_trainer_fixture.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from accompanist.duet import (  # noqa: E402
    band_tokenizer_config,
    make_band_pair,
    make_band_score,
    transpose_score,
    write_band_dataset,
)
from accompanist.tokenizer import Note, Tokenizer  # noqa: E402

# A short cycle of chord labels (all in band_chord_labels()) to give the fixture
# a little harmonic variety across tunes and beats.
_CHORD_CYCLE = ("Dm7", "G7", "Cmaj7", "Cmaj7", "Em7", "A7", "Dm7", "G7")
# General-MIDI percussion notes for the drum part.
_RIDE, _HIHAT, _KICK, _SNARE = 51, 42, 36, 38
_BARS = 4
_BEATS_PER_BAR = 4
_TUNES = 8
# The untransposed form plus two transpositions per tune.
_OFFSETS = {0: "C", 2: "D", -3: "A"}


def _tune_score(config, t: int):
    """A small 4-bar band score for tune ``t``: performer, bass, piano, drums."""
    performer: list[Note] = []
    bass: list[Note] = []
    piano: list[Note] = []
    drums: list[Note] = []
    chords: dict[int, str] = {}
    choruses: dict[int, int] = {}
    for bar in range(_BARS):
        choruses[bar] = bar % 2
        for beat in range(_BEATS_PER_BAR):
            b = bar * _BEATS_PER_BAR + beat
            root = 48 + ((t + b) % 12)
            chords[b] = _CHORD_CYCLE[(t + b) % len(_CHORD_CYCLE)]
            bass.append(Note(root - 12, 88, float(b), float(b) + 0.9))
            performer.append(Note(72 + ((t + beat) % 7), 80, float(b), float(b) + 0.45))
            performer.append(Note(70 + ((t + beat + 2) % 7), 74, b + 0.5, float(b) + 0.95))
            if beat % 2 == 0:
                piano.append(Note(60 + ((t + b) % 7), 66, float(b), float(b) + 0.8))
                piano.append(Note(64 + ((t + b) % 5), 64, float(b), float(b) + 0.8))
            drums.append(Note(_RIDE, 70, float(b), float(b) + 0.2))
            drums.append(Note(_HIHAT, 55, b + 0.5, b + 0.7))
            if beat == 0:
                drums.append(Note(_KICK, 100, float(b), float(b) + 0.2))
            if beat == 2:
                drums.append(Note(_SNARE, 90, float(b), float(b) + 0.2))
    parts = {"performer": performer, "bass": bass, "piano": piano, "drums": drums}
    return make_band_score(parts, config, chords=chords, choruses=choruses)


def main() -> int:
    config = band_tokenizer_config(max_choruses=4)
    tokenizer = Tokenizer(config)
    pairs = []
    for t in range(_TUNES):
        score = _tune_score(config, t)
        tune_id = f"synthtune{t:02d}"
        group = f"tune:{tune_id}"
        for offset, key in _OFFSETS.items():
            transposed = transpose_score(score, offset, config)
            pairs.append(
                make_band_pair(
                    transposed,
                    tokenizer,
                    source="mma",
                    tune_id=tune_id,
                    synthetic=True,
                    stage="a",
                    key=key,
                    split_group=group,
                )
            )
    out = Path(__file__).resolve().parent / "m2_trainer"
    summary = write_band_dataset(out, pairs, config)
    totals = summary["totals"]
    print(
        f"wrote {out} with {totals['pairs']} pairs, {totals['tokens']} tokens, "
        f"vocab {len(tokenizer.vocab)}"
    )
    for split, s in summary["splits"].items():
        print(f"  {split}: pairs={s['pairs']} tokens={s['tokens']} tunes={s['tunes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
