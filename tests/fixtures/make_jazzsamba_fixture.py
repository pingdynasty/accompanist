"""Build the tiny JazzSAMBA fixture used by the JazzSAMBA loader tests.

This writes a miniature mirror of the dataset layout under ``jazzsamba/`` beside
this script: a two-row ``songs.csv`` catalog and a few short AMT-style stems under
``async/songs/<basename>/{preferred,alternate}/``, named with the dataset's
``<instrument>.transcribed.derived.mid`` suffix and written at the dataset's
480 ppq. One song carries a notated tempo and one leaves it blank, so the loader
runs against it unchanged, offline, with no dataset present, over both the present
and the missing-metadata paths. The saxophone stem packs five simultaneous notes,
more than the melodic voice budget, to exercise the polyphony fit.

An ``extras/`` folder and a ground-truth ``piano.mid`` sit beside a take so the
test can confirm the loader reads neither.

Run from this directory to regenerate the fixture:

    python make_jazzsamba_fixture.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import mido

ROOT = Path(__file__).parent / "jazzsamba"

PPQ = 480

# (pitch, start_beat, duration_beats). Melodic single-instrument lines.
BASS = [
    (40, 0.0, 0.95),
    (43, 1.0, 0.95),
    (45, 2.0, 0.95),
    (47, 3.0, 0.95),
    (48, 4.0, 0.95),
    (45, 5.0, 0.95),
    (43, 6.0, 0.95),
    (40, 7.0, 0.95),
]
TRUMPET = [
    (72, 0.0, 0.45),
    (74, 0.5, 0.45),
    (76, 1.0, 0.95),
    (79, 2.0, 1.95),
    (77, 4.0, 0.95),
    (76, 5.0, 0.95),
    (74, 6.0, 1.95),
]
# Five notes sounding at once exceeds the four-voice budget; the fit drops the
# surplus so the stem still tokenizes.
SAX_CLUSTER = [
    (60, 0.0, 2.0),
    (64, 0.0, 2.0),
    (67, 0.0, 2.0),
    (71, 0.0, 2.0),
    (74, 0.0, 2.0),
    (72, 2.0, 0.95),
    (70, 3.0, 0.95),
]
PIANO_GT = [
    (48, 0.0, 1.0),
    (52, 0.0, 1.0),
    (55, 0.0, 1.0),
]

# song_id, basename, title, genre, time_signature, bpm, is_swung
SONGS = [
    ("0", "00-blue_bossa", "Blue Bossa", "latin", "4/4", "160.0", "False"),
    ("1", "01-so_what", "So What", "modal", "4/4", "", "True"),
]
_CATALOG_FIELDS = [
    "song_id",
    "song_subdir_basename",
    "title",
    "genre",
    "time_signature",
    "bpm",
    "is_swung",
]


def _write_midi(path: Path, notes, *, bpm: int = 120, velocity: int = 90) -> None:
    midi = mido.MidiFile(ticks_per_beat=PPQ)
    meta = mido.MidiTrack()
    midi.tracks.append(meta)
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))

    track = mido.MidiTrack()
    midi.tracks.append(track)
    events = []  # (tick, is_off, pitch, vel)
    for pitch, start, dur in notes:
        start_tick = round(start * PPQ)
        end_tick = max(start_tick + 1, round((start + dur) * PPQ))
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


def _write_catalog(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CATALOG_FIELDS)
        writer.writeheader()
        for row in SONGS:
            writer.writerow(dict(zip(_CATALOG_FIELDS, row, strict=True)))


def _suffix(instrument: str) -> str:
    return f"{instrument}.transcribed.derived.mid"


def build(root: Path = ROOT) -> Path:
    _write_catalog(root / "songs.csv")

    blue = root / "async" / "songs" / "00-blue_bossa"
    _write_midi(blue / "preferred" / _suffix("bass"), BASS, bpm=160)
    _write_midi(blue / "preferred" / _suffix("trumpet"), TRUMPET, bpm=160)
    # The same grid is duplicated onto the alternate take.
    _write_midi(blue / "alternate" / _suffix("bass"), BASS, bpm=160)

    so_what = root / "async" / "songs" / "01-so_what"
    _write_midi(so_what / "preferred" / _suffix("saxophone_alto"), SAX_CLUSTER)

    # Not AMT stems: a ground-truth piano MIDI beside a take and an extras folder.
    # The loader must read neither.
    _write_midi(blue / "preferred" / "piano.mid", PIANO_GT, bpm=160)
    _write_midi(
        blue / "extras" / _suffix("saxophone_alto"),
        TRUMPET,
        bpm=160,
    )
    return root


if __name__ == "__main__":
    print("wrote", build())
