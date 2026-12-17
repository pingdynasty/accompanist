"""Loader for the FiloBass dataset into the common token format (DEL1).

FiloBass ships symbolic transcriptions of jazz basslines for 48 tracks: aligned
MIDI (``midi_fully_aligned``, ``midi_downbeat_aligned`` and ``midi_from_score``),
MusicXML scores, and audio stems. The pipeline is symbolic only, so this loader
reads MIDI and never touches the audio.

The bassline comes from the fully-aligned MIDI, whose onsets follow the audio
performance, so swing and laying back survive as microtiming once the line is
quantised onto the tokenizer grid. That file carries a fixed nominal 120 bpm
tempo, not the performance tempo, so tempo is read instead from the matching
``midi_from_score`` file, which holds the score's tempo marking; the time
signature is read from the fully-aligned file itself. The bassist for each track
comes from ``notebooks_and_scripts/note_data.csv`` when present. Each of these
metadata sources is optional: a track still loads with its tokenized sequence
when a source is missing.

The grid (steps per beat, beats per bar) is the tokenizer's and is not redefined
here. The dataset records its own MIT licence in ``LICENSE.txt`` beside the data;
the download script writes that licence and this loader never writes the data.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import mido

from accompanist.tokenizer import Note, Token, Tokenizer, TokenizerConfig

__all__ = [
    "MIDI_SUBDIR",
    "SCORE_SUBDIR",
    "FiloBassTrack",
    "default_tokenizer",
    "find_filobass_root",
    "load_filobass",
]

# The fully-aligned bass MIDI follows the audio performance timing; the score
# MIDI carries the notated tempo the fully-aligned file lacks.
MIDI_SUBDIR = "midi_fully_aligned"
SCORE_SUBDIR = "midi_from_score"

# Per-note transcription table; its ``player`` column names the bassist.
_NOTE_DATA = Path("notebooks_and_scripts") / "note_data.csv"


def default_tokenizer() -> Tokenizer:
    """A tokenizer on the default grid, as used for the bass line."""
    return Tokenizer(TokenizerConfig())


@dataclass(frozen=True)
class FiloBassTrack:
    """One FiloBass track in the common token format.

    ``name`` is the file stem (for example ``"Autumn-Leaves"``) and ``title`` the
    same with hyphens turned to spaces (``"Autumn Leaves"``). ``bassist`` is the
    performer on bass, ``""`` when unknown. ``tempo`` is the score tempo in beats
    per minute, ``None`` when no score file supplies it. ``time_signature`` is the
    fully-aligned file's signature (for example ``"4/4"``), ``""`` when absent.
    ``notes`` are the bass notes in beats and ``tokens`` is the tokenized sequence
    on the shared grid; map it to model ids with ``tokenizer.vocab.encode_ids``.
    """

    name: str
    title: str
    bassist: str
    tempo: float | None
    time_signature: str
    midi_path: Path
    notes: list[Note]
    tokens: list[Token]


def find_filobass_root(data_dir: str | Path) -> Path:
    """Locate the FiloBass root (the directory holding ``midi_fully_aligned``).

    Accepts either that directory directly or a parent holding it one level down
    in ``filobass/`` (the layout the download script unpacks into
    ``$DATA_DIR/filobass``).
    """
    root = Path(data_dir)
    for candidate in (root, root / "filobass"):
        if (candidate / MIDI_SUBDIR).is_dir():
            return candidate
    raise FileNotFoundError(f"no {MIDI_SUBDIR}/ found under {root}")


def _read_bassists(root: Path) -> dict[str, str]:
    """Map each track stem to its bassist from ``note_data.csv`` if present."""
    path = root / _NOTE_DATA
    if not path.is_file():
        return {}
    bassists: dict[str, str] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            title = row.get("title")
            player = row.get("player")
            if title and player:
                bassists.setdefault(title, player)
    return bassists


def _tempo_bpm(path: Path) -> float | None:
    """The first tempo marking in a MIDI file, in beats per minute."""
    if not path.is_file():
        return None
    midi = mido.MidiFile(str(path))
    for track in midi.tracks:
        for msg in track:
            if msg.type == "set_tempo":
                return round(mido.tempo2bpm(msg.tempo), 3)
    return None


def _time_signature(midi: mido.MidiFile) -> str:
    """The first time signature in an open MIDI file, as ``"num/den"``."""
    for track in midi.tracks:
        for msg in track:
            if msg.type == "time_signature":
                return f"{msg.numerator}/{msg.denominator}"
    return ""


def _clamp_pitches(notes: list[Note], config: TokenizerConfig) -> list[Note]:
    """Clamp any note pitch into the tokenizer range so encoding never fails."""
    clamped: list[Note] = []
    for n in notes:
        pitch = max(config.min_pitch, min(config.max_pitch, n.pitch))
        if pitch == n.pitch:
            clamped.append(n)
        else:
            clamped.append(Note(pitch, n.velocity, n.start, n.end, n.voice))
    return clamped


def load_filobass(
    data_dir: str | Path,
    *,
    tokenizer: Tokenizer | None = None,
    titles: Iterable[str] | None = None,
    limit: int | None = None,
) -> Iterator[FiloBassTrack]:
    """Yield :class:`FiloBassTrack` records from the unpacked dataset.

    ``data_dir`` is the dataset root (see :func:`find_filobass_root`).
    ``tokenizer`` defaults to :func:`default_tokenizer`. ``titles`` keeps only
    tracks whose file stem is in the given set; ``limit`` stops after that many
    tracks. Tracks are yielded in ascending stem order.
    """
    root = find_filobass_root(data_dir)
    tk = tokenizer or default_tokenizer()
    title_filter = set(titles) if titles is not None else None
    bassists = _read_bassists(root)

    yielded = 0
    for midi_path in sorted((root / MIDI_SUBDIR).glob("*.mid")):
        if limit is not None and yielded >= limit:
            return
        name = midi_path.stem
        if title_filter is not None and name not in title_filter:
            continue

        midi = mido.MidiFile(str(midi_path))
        notes = _clamp_pitches(tk.read_midi(midi_path), tk.config)
        tokens = tk.encode(notes) if notes else []
        yield FiloBassTrack(
            name=name,
            title=name.replace("-", " "),
            bassist=bassists.get(name, ""),
            tempo=_tempo_bpm(root / SCORE_SUBDIR / midi_path.name),
            time_signature=_time_signature(midi),
            midi_path=midi_path,
            notes=notes,
            tokens=tokens,
        )
        yielded += 1
