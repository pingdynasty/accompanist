"""Build the tiny FiloBass fixture used by the FiloBass loader tests.

This writes a miniature mirror of the dataset layout under ``filobass/`` beside
this script: two short bass MIDI files in ``midi_fully_aligned/``, one matching
score MIDI in ``midi_from_score/`` (so one track has a tempo and one does not),
and a ``note_data.csv`` naming the bassist for one track. It mirrors the real
dataset's directories, nominal 120 bpm fully-aligned tempo and 220 ppq so the
loader runs against it unchanged, offline, with no dataset present.

Run from this directory to regenerate the fixture:

    python make_filobass_fixture.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import mido

ROOT = Path(__file__).parent / "filobass"

# The fully-aligned files use a nominal 120 bpm and the dataset's 220 ppq; the
# score file carries the real notated tempo the fully-aligned file omits.
FULLY_ALIGNED_PPQ = 220
FULLY_ALIGNED_BPM = 120
SCORE_PPQ = 960
SCORE_BPM = 132

# (pitch, start_beat, duration_beats) bass notes, kept in the bass register. The
# overlapping pair in Tune-One exercises the loader's double-stop handling.
TUNE_ONE = [
    (36, 0.0, 0.95),
    (40, 1.0, 0.95),
    (43, 2.0, 0.95),
    (50, 2.0, 0.95),
    (45, 3.0, 0.95),
    (41, 4.0, 0.95),
    (45, 5.0, 0.95),
    (48, 6.0, 0.95),
    (43, 7.0, 0.95),
]
TUNE_TWO = [
    (38, 0.0, 0.95),
    (41, 1.0, 0.95),
    (45, 2.0, 0.95),
    (48, 3.0, 0.95),
    (43, 4.0, 0.95),
    (47, 5.0, 0.95),
    (50, 6.0, 0.95),
    (45, 7.0, 0.95),
]


def _write_midi(path: Path, notes, *, ppq: int, bpm: int, velocity: int = 80) -> None:
    midi = mido.MidiFile(ticks_per_beat=ppq)
    meta = mido.MidiTrack()
    midi.tracks.append(meta)
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))

    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.Message("program_change", program=32, time=0))  # acoustic bass
    events = []  # (tick, is_off, pitch, vel)
    for pitch, start, dur in notes:
        start_tick = round(start * ppq)
        end_tick = max(start_tick + 1, round((start + dur) * ppq))
        events.append((start_tick, 0, pitch, velocity))
        events.append((end_tick, 1, pitch, 0))
    events.sort(key=lambda e: (e[0], 0 if e[1] else 1))
    prev = 0
    for tick, is_off, pitch, vel in events:
        delta = tick - prev
        prev = tick
        kind = "note_off" if is_off else "note_on"
        track.append(mido.Message(kind, note=pitch, velocity=vel, time=delta))
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(str(path))


def _write_note_data(path: Path) -> None:
    """A ``note_data.csv`` slice naming the bassist for Tune-One only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"title": "Tune-One", "player": "Jane Bass", "note_midi": 36},
        {"title": "Tune-One", "player": "Jane Bass", "note_midi": 40},
    ]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["title", "player", "note_midi"])
        writer.writeheader()
        writer.writerows(rows)


def build(root: Path = ROOT) -> Path:
    _write_midi(
        root / "midi_fully_aligned" / "Tune-One.mid",
        TUNE_ONE,
        ppq=FULLY_ALIGNED_PPQ,
        bpm=FULLY_ALIGNED_BPM,
    )
    _write_midi(
        root / "midi_fully_aligned" / "Tune-Two.mid",
        TUNE_TWO,
        ppq=FULLY_ALIGNED_PPQ,
        bpm=FULLY_ALIGNED_BPM,
    )
    # Only Tune-One has a score file, so only Tune-One carries a tempo.
    _write_midi(
        root / "midi_from_score" / "Tune-One.mid",
        TUNE_ONE,
        ppq=SCORE_PPQ,
        bpm=SCORE_BPM,
    )
    _write_note_data(root / "notebooks_and_scripts" / "note_data.csv")
    return root


if __name__ == "__main__":
    print("wrote", build())
