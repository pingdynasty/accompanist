"""Regenerate the tiny M1 training-dataset fixture (``m1_dataset/``).

The fixture is a dataset directory in ``accompanist.dataset.DATASET_FORMAT``: a
``meta.json`` and a ``sequences.jsonl`` of tokenized id sequences, on the default
tokenizer grid. Each sequence is a note-dense two-bar line (a scale on every grid
step in voice 0, rests in the other voices) at a few transpositions, so the
trainer's tests have something a tiny model can fit in a second or two. Run with::

    python tests/fixtures/make_m1_dataset_fixture.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from accompanist.dataset import write_dataset  # noqa: E402
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig  # noqa: E402

# A C-major scale in semitones from the tonic, ascending then descending.
_SCALE = (0, 2, 4, 5, 7, 9, 11, 12, 11, 9, 7, 5, 4, 2)


def _sequence(tokenizer: Tokenizer, tonic: int) -> list[int]:
    config = tokenizer.config
    step = config.step_in_beats
    total_steps = config.steps_per_bar * 2
    notes: list[Note] = []
    for s in range(total_steps):
        pitch = tonic + _SCALE[s % len(_SCALE)]
        start = s * step
        notes.append(Note(pitch=pitch, velocity=80, start=start, end=start + step, voice=0))
    return tokenizer.vocab.encode_ids(tokenizer.encode(notes))


def main() -> int:
    tokenizer = Tokenizer(TokenizerConfig())
    sequences = [_sequence(tokenizer, tonic) for tonic in (48, 52, 55, 60)]
    out = Path(__file__).resolve().parent / "m1_dataset"
    write_dataset(out, sequences, tokenizer.config, extra_meta={"source": "fixture"})
    total = sum(len(s) for s in sequences)
    print(f"wrote {out} with {len(sequences)} sequences, {total} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
