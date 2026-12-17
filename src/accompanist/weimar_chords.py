"""Translate Weimar (WJazzD) chord symbols to MMA chord names.

The Weimar database writes chords in its own shorthand (``Bb7``, ``C-7``,
``Ebj7``, ``Am7b5``, ``Fsus7``, ``G79b``, ``NC`` ...). MMA needs standard chord
names (``Bb7``, ``Cm7``, ``Ebmaj7``, ``Am7b5``, ``Fsus4`` ...) to render a
bassline. This module parses a Weimar symbol into a root pitch class and a base
quality and emits the MMA name, so a solo's own chord annotations drive the
synthetic bass without redefining the chart vocabulary.

Only the base triad/seventh quality is carried: upper extensions and alterations
(``9b``, ``911#``, ``alt`` ...) are dropped because the bassline is governed by
the root and the triad/seventh, and a slash bass (``C7/E``) is reduced to its
chord. ``NC`` (no chord) and any symbol whose quality is not recognised return
``None``; the caller records those and falls back to the previous chord.
"""

from __future__ import annotations

__all__ = [
    "NO_CHORD",
    "ROOT_PITCH_CLASSES",
    "map_chord",
    "parse_root",
]

NO_CHORD = "NC"

# Weimar spells roots with b/# accidentals; map each spelling to a pitch class.
ROOT_PITCH_CLASSES: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "E#": 5,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
    "B#": 0,
}

# MMA spells each pitch class with flats, matching accompanist.charts.NOTE_NAMES.
_MMA_ROOT_NAMES: tuple[str, ...] = (
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "Gb",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)

# Base quality, chosen by the first matching prefix of the quality string. Order
# matters: longer, more specific prefixes come first.
_QUALITY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("m7b5", "m7b5"),  # half-diminished, spelled literally in WJazzD
    ("-j7", "m7"),  # minor/major-seventh: bass follows the minor root
    ("-7", "m7"),
    ("-6", "m6"),
    ("-j", "m7"),
    ("-", "m"),
    ("j7", "maj7"),
    ("j", "maj7"),
    ("o7", "dim7"),
    ("o", "dim"),
    ("+j7", "maj7"),
    ("+", "aug"),
    ("sus", "sus4"),
    ("7", "7"),
    ("6", "6"),
)


def parse_root(symbol: str) -> tuple[int, str] | None:
    """Split a symbol into ``(pitch_class, rest)``; ``None`` if it has no root."""
    if not symbol:
        return None
    if len(symbol) >= 2 and symbol[1] in "b#":
        name = symbol[:2]
        if name in ROOT_PITCH_CLASSES:
            return ROOT_PITCH_CLASSES[name], symbol[2:]
    name = symbol[:1]
    if name in ROOT_PITCH_CLASSES:
        return ROOT_PITCH_CLASSES[name], symbol[1:]
    return None


def map_chord(symbol: str) -> str | None:
    """Return the MMA chord name for a Weimar symbol, or ``None`` if unmappable.

    ``NC`` and symbols with an unrecognised root or quality return ``None``.
    """
    symbol = (symbol or "").strip()
    if not symbol or symbol == NO_CHORD:
        return None
    parsed = parse_root(symbol)
    if parsed is None:
        return None
    pitch_class, rest = parsed
    # Drop a slash bass (``C7/E``) and any trailing inversion marker.
    rest = rest.split("/", 1)[0]
    root = _MMA_ROOT_NAMES[pitch_class % 12]
    if rest == "":
        return root
    for prefix, quality in _QUALITY_PREFIXES:
        if rest.startswith(prefix):
            return f"{root}{quality}"
    return None
