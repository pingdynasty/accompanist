"""Loader for the Groove MIDI Dataset into the common token format (DEL1).

The Groove MIDI Dataset is a set of human drum performances, each labelled with a
style (``rock``, ``jazz/swing``, ``funk/groove1`` and so on) and a tempo. The
dataset ships an ``info.csv`` index and one MIDI file per performance; every note
is a General MIDI drum hit on channel 10.

This module reads ``info.csv`` for the style and tempo of each performance, reads
the performance's MIDI through the project's tokenizer and tokenises it onto the
shared grid. Each performance becomes a :class:`GroovePerformance` carrying its
style, genre, tempo and the token stream. The grid (steps per beat, beats per
bar) is the tokenizer's and is not redefined here; only the voice count is raised,
because drum performances stack kick, snare, hats, toms and cymbals at the same
instant.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from accompanist.tokenizer import Note, Token, Tokenizer, TokenizerConfig

__all__ = [
    "GROOVE_VOICES",
    "GroovePerformance",
    "default_tokenizer",
    "find_info_csv",
    "load_groove",
]

# Simultaneous drum hits (kick + snare + hats + toms + cymbals) need more voices
# than the melodic default. Eight covers the busiest performances in the dataset
# with headroom; the tokenizer grid itself is left at its default resolution.
GROOVE_VOICES = 8


def default_tokenizer() -> Tokenizer:
    """A tokenizer configured for drum polyphony, with the default grid."""
    return Tokenizer(TokenizerConfig(num_voices=GROOVE_VOICES))


@dataclass(frozen=True)
class GroovePerformance:
    """One drum performance from the dataset in the common token format.

    ``style`` is the raw ``info.csv`` label (for example ``"jazz/swing"`` or
    ``"funk/groove1"``); ``genre`` is the part before the first ``"/"`` (``"jazz"``,
    ``"funk"``). ``tempo`` is the performance tempo in beats per minute. ``notes``
    are the decoded MIDI notes in beats and ``tokens`` is the tokenised sequence on
    the shared grid; map it to model ids with ``tokenizer.vocab.encode_ids``.
    """

    id: str
    style: str
    genre: str
    tempo: float
    time_signature: str
    split: str
    midi_path: Path
    notes: list[Note]
    tokens: list[Token]


def find_info_csv(data_dir: str | Path) -> Path:
    """Locate ``info.csv`` under ``data_dir``.

    Accepts either the directory that holds ``info.csv`` directly or a parent that
    holds it one level down in ``groove/`` (the layout the download script
    unpacks into ``$DATA_DIR/groove``).
    """
    root = Path(data_dir)
    for candidate in (root / "info.csv", root / "groove" / "info.csv"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no info.csv found under {root}")


def _genre_of(style: str) -> str:
    return style.split("/", 1)[0]


def load_groove(
    data_dir: str | Path,
    *,
    tokenizer: Tokenizer | None = None,
    split: str | None = None,
    styles: Iterable[str] | None = None,
    limit: int | None = None,
) -> Iterator[GroovePerformance]:
    """Yield :class:`GroovePerformance` records from the unpacked dataset.

    ``data_dir`` is the dataset root (see :func:`find_info_csv`). ``tokenizer``
    defaults to :func:`default_tokenizer`. ``split`` keeps only rows of that
    ``info.csv`` split (``"train"``, ``"validation"``, ``"test"``); ``styles``
    keeps only rows whose style is in the given set; ``limit`` stops after that
    many performances. Rows whose MIDI file is absent raise
    :class:`FileNotFoundError`.
    """
    info_csv = find_info_csv(data_dir)
    root = info_csv.parent
    tk = tokenizer or default_tokenizer()
    style_filter = set(styles) if styles is not None else None

    yielded = 0
    with open(info_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if limit is not None and yielded >= limit:
                return
            if split is not None and row.get("split") != split:
                continue
            style = row["style"]
            if style_filter is not None and style not in style_filter:
                continue

            midi_path = root / row["midi_filename"]
            if not midi_path.is_file():
                raise FileNotFoundError(
                    f"MIDI file for performance {row['id']!r} not found: {midi_path}"
                )
            notes = tk.read_midi(midi_path)
            tokens = tk.encode(notes)
            yield GroovePerformance(
                id=row["id"],
                style=style,
                genre=_genre_of(style),
                tempo=float(row["bpm"]),
                time_signature=row.get("time_signature", ""),
                split=row.get("split", ""),
                midi_path=midi_path,
                notes=notes,
                tokens=tokens,
            )
            yielded += 1
