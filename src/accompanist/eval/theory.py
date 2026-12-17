"""Pitch-class theory for the model-free metrics: keys, scales and chords.

Everything here works in pitch classes (0 = C, 1 = C#, ... 11 = B) so a metric
can ask whether a note belongs to a key or a chord regardless of octave.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "NOTE_NAMES",
    "note_name_to_pc",
    "SCALES",
    "Key",
    "CHORD_QUALITIES",
    "parse_chord",
    "chord_pitch_classes",
]

# Semitone offsets for the note letters, before any accidental.
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# Scale degrees as semitone offsets from the tonic.
SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "chromatic": tuple(range(12)),
}


def note_name_to_pc(name: str) -> int:
    """Parse a note name such as ``C``, ``F#``, ``Bb`` or ``Db`` to a pitch class."""
    name = name.strip()
    if not name or name[0].upper() not in _LETTER_PC:
        raise ValueError(f"unrecognised note name: {name!r}")
    pc = _LETTER_PC[name[0].upper()]
    for accidental in name[1:]:
        if accidental in ("#", "+"):
            pc += 1
        elif accidental in ("b", "-"):
            pc -= 1
        else:
            raise ValueError(f"unrecognised accidental in note name: {name!r}")
    return pc % 12


@dataclass(frozen=True)
class Key:
    """A tonal centre: a tonic pitch class and a scale/mode name."""

    tonic: int
    mode: str = "major"

    def __post_init__(self) -> None:
        if not 0 <= self.tonic <= 11:
            raise ValueError("tonic must be a pitch class in 0..11")
        if self.mode not in SCALES:
            raise ValueError(f"unknown mode {self.mode!r}; known: {sorted(SCALES)}")

    @classmethod
    def parse(cls, text: str) -> Key:
        """Parse ``C major``, ``Eb minor`` or just ``G`` (defaults to major)."""
        parts = text.strip().split()
        tonic = note_name_to_pc(parts[0])
        mode = parts[1].lower() if len(parts) > 1 else "major"
        return cls(tonic, mode)

    def pitch_classes(self) -> frozenset[int]:
        return frozenset((self.tonic + d) % 12 for d in SCALES[self.mode])

    def __str__(self) -> str:
        return f"{NOTE_NAMES[self.tonic]} {self.mode}"


# Chord qualities as semitone offsets from the chord root. Ordered longest label
# first within parse so ``maj7`` is matched before ``maj``.
CHORD_QUALITIES: dict[str, tuple[int, ...]] = {
    "maj7": (0, 4, 7, 11),
    "maj": (0, 4, 7),
    "m7b5": (0, 3, 6, 10),
    "min7": (0, 3, 7, 10),
    "m7": (0, 3, 7, 10),
    "min": (0, 3, 7),
    "dim7": (0, 3, 6, 9),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "7": (0, 4, 7, 10),
    "6": (0, 4, 7, 9),
    "": (0, 4, 7),  # a bare root name means a major triad
}


def parse_chord(label: str) -> tuple[int, str]:
    """Split a chord label into (root pitch class, quality key).

    Accepts labels such as ``C``, ``C7``, ``Dm7``, ``Fmaj7``, ``Bbm7b5``. The
    quality key is one of :data:`CHORD_QUALITIES`.
    """
    text = label.strip()
    if not text:
        raise ValueError("empty chord label")
    i = 1
    if len(text) > 1 and text[1] in ("#", "b", "+", "-"):
        i = 2
    root = note_name_to_pc(text[:i])
    suffix = text[i:]
    # Normalise a couple of common spellings to the quality keys above.
    suffix_norm = suffix.replace("maj", "maj").replace("-", "m")
    if suffix_norm in CHORD_QUALITIES:
        return root, suffix_norm
    if suffix_norm.startswith("m") and not suffix_norm.startswith("maj"):
        rest = suffix_norm[1:]
        if rest == "":
            return root, "min"
        key = "m" + rest if "m" + rest in CHORD_QUALITIES else rest
        if key in CHORD_QUALITIES:
            return root, key
    raise ValueError(f"unrecognised chord quality in {label!r}")


def chord_pitch_classes(label: str) -> frozenset[int]:
    """Return the chord-tone pitch classes for a chord label."""
    root, quality = parse_chord(label)
    return frozenset((root + offset) % 12 for offset in CHORD_QUALITIES[quality])
