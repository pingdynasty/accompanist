"""Loader for the Weimar Jazz Database (WJazzD) into the common token format.

WJazzD ships as a single SQLite database. Each solo has a monophonic melody
(``melody``), a metrical spine of beats carrying the chord chart and form
(``beats``), descriptive metadata (``solo_info``) and, through its composition,
a harmonic template (``composition_info.template``). A solo is *blues-template*
when its composition's template is ``Blues``; the database holds 97 such solos.

The loader maps each solo onto the tokenizer's existing grid and vocabulary
without redefining either. A note's metrical position ``(bar, beat, tatum)``
places its onset in quarter-note beats: beats are numbered sequentially from the
``beats`` spine, and the tatum fixes the fraction within a beat
(``(tatum - 1) / division``). Durations come from ``duration / beatdur`` and the
line is treated as monophonic (each note ends no later than the next begins).
Per-beat chords and chorus indices are carried in the stream with the
tokenizer's reserved ``CHORD`` and ``CHORUS`` tokens, inserted at the grid step
of the beat where they change; beat positions are the tokenizer's own ``BAR`` and
``POSITION`` tokens.

The database records its own ODbL licence (``db_info.license``); the download
script writes that licence beside the data. This loader never writes the data.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .tokenizer import Note, Token, Tokenizer, TokenizerConfig, TokenType

__all__ = [
    "WeimarSolo",
    "BLUES_TEMPLATE",
    "load_solos",
    "count_blues_template",
]

# WJazzD has no MIDI velocity; onsets carry loudness in dB, which the tokenizer
# does not model. A single neutral velocity keeps the stream well-formed.
DEFAULT_VELOCITY = 80

# A composition's template value marking a (typically 12-bar) blues form.
BLUES_TEMPLATE = "Blues"


@dataclass(frozen=True)
class WeimarSolo:
    """One solo mapped into the common token format.

    ``tokens`` is a structured token stream over the tokenizer's grid: ``BAR`` and
    ``POSITION`` carry beat positions, ``CHORD`` and ``CHORUS`` carry the chart
    chord and chorus index at the beat they change, and the note events carry the
    melody. ``is_blues_template`` marks a solo whose composition's template is
    :data:`BLUES_TEMPLATE`.
    """

    melid: int
    performer: str
    title: str
    instrument: str
    style: str
    key: str
    signature: str
    avg_tempo: float
    chord_changes: str
    chorus_count: int
    template: str
    is_blues_template: bool
    num_notes: int
    tokens: list[Token]


def _connect(db_path: str | Path) -> sqlite3.Connection:
    """Open the database read-only so loading never mutates it."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def _beat_index(con: sqlite3.Connection, melid: int) -> dict[tuple[int, int], int]:
    """Map each ``(bar, beat)`` to a sequential beat number along the spine."""
    index: dict[tuple[int, int], int] = {}
    rows = con.execute(
        "SELECT bar, beat FROM beats WHERE melid = ? ORDER BY onset, bar, beat",
        (melid,),
    )
    for i, row in enumerate(rows):
        key = (row["bar"], row["beat"])
        index.setdefault(key, i)
    return index


def _chart(
    con: sqlite3.Connection, melid: int, index: dict[tuple[int, int], int]
) -> tuple[dict[int, str], dict[int, int]]:
    """Beat-indexed chord changes and chorus changes from the beats spine."""
    chords: dict[int, str] = {}
    choruses: dict[int, int] = {}
    prev_chorus: int | None = None
    rows = con.execute(
        "SELECT bar, beat, chord, chorus_id FROM beats WHERE melid = ? "
        "ORDER BY onset, bar, beat",
        (melid,),
    )
    for row in rows:
        beat = index.get((row["bar"], row["beat"]))
        if beat is None:
            continue
        chord = row["chord"]
        if chord:
            chords[beat] = chord
        chorus = row["chorus_id"]
        if chorus is not None and chorus != prev_chorus:
            choruses[beat] = chorus
            prev_chorus = chorus
    return chords, choruses


def _notes(
    con: sqlite3.Connection,
    melid: int,
    index: dict[tuple[int, int], int],
    config: TokenizerConfig,
) -> list[Note]:
    """Melody rows mapped to tokenizer notes in quarter-note beats."""
    min_dur = config.step_in_beats * 0.5
    placed: list[tuple[float, int, float]] = []  # (start, pitch, raw_end)
    rows = con.execute(
        "SELECT onset, pitch, duration, bar, beat, tatum, division, beatdur "
        "FROM melody WHERE melid = ? ORDER BY onset",
        (melid,),
    )
    for row in rows:
        beat = index.get((row["bar"], row["beat"]))
        if beat is None:
            continue
        division = row["division"] or 1
        start = beat + (row["tatum"] - 1) / division
        beatdur = row["beatdur"]
        dur_beats = row["duration"] / beatdur if beatdur else min_dur
        pitch = int(round(row["pitch"]))
        pitch = max(config.min_pitch, min(config.max_pitch, pitch))
        placed.append((start, pitch, start + max(dur_beats, min_dur)))

    placed.sort(key=lambda p: (p[0], p[1]))
    # The solo is a single monophonic line: drop notes sharing an onset (rare
    # near-coincident transcription events) and clip each note to the next onset
    # so nothing overlaps and the stream stays in one voice.
    deduped: list[tuple[float, int, float]] = []
    for item in placed:
        if deduped and item[0] - deduped[-1][0] < 1e-9:
            continue
        deduped.append(item)

    notes: list[Note] = []
    for i, (start, pitch, raw_end) in enumerate(deduped):
        end = raw_end
        if i + 1 < len(deduped):
            end = min(end, deduped[i + 1][0])
        notes.append(Note(pitch=pitch, velocity=DEFAULT_VELOCITY, start=start, end=end))
    return notes


def _assemble(
    tokens: Sequence[Token],
    chords: dict[int, str],
    choruses: dict[int, int],
    config: TokenizerConfig,
) -> list[Token]:
    """Interleave CHORD/CHORUS markers at the grid step where they change.

    A chord or chorus anchored at beat ``g`` lands at grid step ``g * steps_per_beat``.
    Markers are inserted right after the ``POSITION`` of that step, so the chart
    context precedes the step's voice events. Markers beyond the encoded grid have
    no step to attach to and are dropped.
    """
    spb = config.steps_per_beat
    spbar = config.steps_per_bar
    chord_at = {beat * spb: label for beat, label in chords.items()}
    chorus_at = {beat * spb: idx for beat, idx in choruses.items()}

    out: list[Token] = []
    bar = -1
    for tok in tokens:
        if tok.type is TokenType.BAR:
            bar += 1
            out.append(tok)
        elif tok.type is TokenType.POSITION:
            out.append(tok)
            step = bar * spbar + tok.value
            if step in chorus_at:
                out.append(Token(TokenType.CHORUS, chorus_at[step]))
            if step in chord_at:
                out.append(Token(TokenType.CHORD, chord_at[step]))
        else:
            out.append(tok)
    return out


def load_solos(
    db_path: str | Path,
    *,
    config: TokenizerConfig | None = None,
    blues_only: bool = False,
    melids: Sequence[int] | None = None,
) -> Iterator[WeimarSolo]:
    """Yield each solo in the database as a :class:`WeimarSolo`.

    ``config`` fixes the tokenizer grid (default :class:`TokenizerConfig`).
    ``blues_only`` restricts to blues-template solos; ``melids`` restricts to a
    given set of solo ids. Solos are yielded in ascending ``melid`` order.
    """
    config = config or TokenizerConfig()
    tokenizer = Tokenizer(config)
    con = _connect(db_path)
    try:
        query = (
            "SELECT s.melid, s.performer, s.title, s.instrument, s.style, s.key, "
            "s.signature, s.avgtempo, s.chord_changes, s.chorus_count, "
            "COALESCE(c.template, '') AS template "
            "FROM solo_info s LEFT JOIN composition_info c ON s.compid = c.compid"
        )
        clauses = []
        params: list[object] = []
        if blues_only:
            clauses.append("c.template = ?")
            params.append(BLUES_TEMPLATE)
        if melids is not None:
            melids = list(melids)
            if not melids:
                return
            clauses.append(f"s.melid IN ({','.join('?' for _ in melids)})")
            params.extend(melids)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY s.melid"

        for row in con.execute(query, params).fetchall():
            melid = row["melid"]
            index = _beat_index(con, melid)
            notes = _notes(con, melid, index, config)
            chords, choruses = _chart(con, melid, index)
            base = tokenizer.encode(notes) if notes else []
            tokens = _assemble(base, chords, choruses, config)
            template = row["template"] or ""
            yield WeimarSolo(
                melid=melid,
                performer=row["performer"] or "",
                title=row["title"] or "",
                instrument=row["instrument"] or "",
                style=row["style"] or "",
                key=row["key"] or "",
                signature=row["signature"] or "",
                avg_tempo=row["avgtempo"] or 0.0,
                chord_changes=row["chord_changes"] or "",
                chorus_count=row["chorus_count"] or 0,
                template=template,
                is_blues_template=template == BLUES_TEMPLATE,
                num_notes=len(notes),
                tokens=tokens,
            )
    finally:
        con.close()


def count_blues_template(db_path: str | Path) -> int:
    """Count solos whose composition's template is :data:`BLUES_TEMPLATE`."""
    con = _connect(db_path)
    try:
        row = con.execute(
            "SELECT COUNT(*) FROM solo_info s "
            "JOIN composition_info c ON s.compid = c.compid "
            "WHERE c.template = ?",
            (BLUES_TEMPLATE,),
        ).fetchone()
        return int(row[0])
    finally:
        con.close()
