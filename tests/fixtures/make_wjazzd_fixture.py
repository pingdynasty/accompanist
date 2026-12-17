"""Build the tiny WJazzD SQLite fixture used by the Weimar loader tests.

This writes ``wjazzd_sample.db`` beside this script: a handful of rows across the
columns the loader reads, with two solos (one blues-template, one not), each with
a few beats carrying chords and a short monophonic melody with tatum
subdivisions. It mirrors the real database's column names and metrical encoding
so the loader runs against it unchanged, offline, with no dataset present.

Run from this directory to regenerate the fixture:

    python make_wjazzd_fixture.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

OUT = Path(__file__).parent / "wjazzd_sample.db"

BEATDUR = 0.5  # seconds per beat (120 BPM)

# solo_info rows: columns the loader reads, plus compid to join the template.
SOLOS = [
    {
        "melid": 1,
        "compid": 10,
        "performer": "Fixture Blues Player",
        "title": "Fixture Blues",
        "instrument": "ts",
        "style": "SWING",
        "key": "C",
        "signature": "4/4",
        "avgtempo": 120.0,
        "chord_changes": "C7 | F7 | C7 | C7 |",
        "chorus_count": 2,
    },
    {
        "melid": 2,
        "compid": 20,
        "performer": "Fixture Standard Player",
        "title": "Fixture Standard",
        "instrument": "tp",
        "style": "BEBOP",
        "key": "F",
        "signature": "4/4",
        "avgtempo": 160.0,
        "chord_changes": "G-7 | C7 |",
        "chorus_count": 1,
    },
]

COMPOSITIONS = [
    {"compid": 10, "title": "Fixture Blues", "template": "Blues"},
    {"compid": 20, "title": "Fixture Standard", "template": ""},
]

# beats rows: (melid, bar, beat, chord, form, chorus_id). onset is derived.
BEATS = [
    (1, 1, 1, "C7", "A1", 1),
    (1, 1, 2, "", "", 1),
    (1, 1, 3, "F7", "", 1),
    (1, 1, 4, "", "", 1),
    (1, 2, 1, "C7", "A2", 2),
    (1, 2, 2, "", "", 2),
    (2, 1, 1, "G-7", "A1", 1),
    (2, 1, 2, "", "", 1),
    (2, 1, 3, "C7", "", 1),
    (2, 1, 4, "", "", 1),
]

# melody rows: (melid, bar, beat, tatum, division, pitch, duration_seconds).
MELODY = [
    (1, 1, 1, 1, 1, 60, 0.5),
    (1, 1, 2, 1, 2, 62, 0.25),
    (1, 1, 2, 2, 2, 64, 0.25),
    (1, 1, 3, 1, 1, 65, 0.5),
    (1, 1, 4, 1, 1, 67, 0.5),
    (1, 2, 1, 1, 1, 60, 0.5),
    (2, 1, 1, 1, 1, 55, 0.5),
    (2, 1, 2, 1, 1, 57, 0.5),
    (2, 1, 3, 1, 3, 59, 0.2),
    (2, 1, 3, 3, 3, 60, 0.2),
]


def _beat_onset(melid: int, bar: int, beat: int) -> float:
    order = [b for b in BEATS if b[0] == melid]
    for i, (_, b_bar, b_beat, *_rest) in enumerate(order):
        if (b_bar, b_beat) == (bar, beat):
            return i * BEATDUR
    raise KeyError((melid, bar, beat))


def build(path: Path = OUT) -> Path:
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE solo_info (melid INTEGER, compid INTEGER, performer TEXT, "
            "title TEXT, instrument TEXT, style TEXT, key TEXT, signature TEXT, "
            "avgtempo FLOAT, chord_changes TEXT, chorus_count INTEGER)"
        )
        con.execute(
            "CREATE TABLE composition_info (compid INTEGER, title TEXT, template TEXT)"
        )
        con.execute(
            "CREATE TABLE beats (melid INTEGER, onset REAL, bar INTEGER, beat INTEGER, "
            "signature TEXT, chord TEXT, form TEXT, chorus_id INTEGER)"
        )
        con.execute(
            "CREATE TABLE melody (melid INTEGER, onset REAL, pitch REAL, duration REAL, "
            "bar INTEGER, beat INTEGER, tatum INTEGER, division INTEGER, beatdur REAL)"
        )

        for s in SOLOS:
            con.execute(
                "INSERT INTO solo_info (melid, compid, performer, title, instrument, "
                "style, key, signature, avgtempo, chord_changes, chorus_count) "
                "VALUES (:melid, :compid, :performer, :title, :instrument, :style, "
                ":key, :signature, :avgtempo, :chord_changes, :chorus_count)",
                s,
            )
        for c in COMPOSITIONS:
            con.execute(
                "INSERT INTO composition_info (compid, title, template) "
                "VALUES (:compid, :title, :template)",
                c,
            )
        for melid, bar, beat, chord, form, chorus_id in BEATS:
            con.execute(
                "INSERT INTO beats (melid, onset, bar, beat, signature, chord, form, "
                "chorus_id) VALUES (?, ?, ?, ?, '', ?, ?, ?)",
                (melid, _beat_onset(melid, bar, beat), bar, beat, chord, form, chorus_id),
            )
        for melid, bar, beat, tatum, division, pitch, duration in MELODY:
            onset = _beat_onset(melid, bar, beat) + (tatum - 1) / division * BEATDUR
            con.execute(
                "INSERT INTO melody (melid, onset, pitch, duration, bar, beat, tatum, "
                "division, beatdur) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (melid, onset, float(pitch), duration, bar, beat, tatum, division, BEATDUR),
            )
        con.commit()
    finally:
        con.close()
    return path


if __name__ == "__main__":
    print("wrote", build())
