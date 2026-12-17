"""Scripted performer inputs for driving and evaluating the engine.

Each generator returns a list of :class:`~accompanist.tokenizer.Note` in beats,
deterministic and quantised to the grid, that stands in for a performer. They
cover the behaviours the evaluation probes: silence, a held note, a scale, an
arpeggio, out-of-key playing, a ramp from sparse to dense, a busy solo, laying
out mid-phrase, and an open phrase that leaves space. The scheduler consumes them
directly, and the evaluation reuses them as fixed test performances.

All generators share the signature ``(config=None, *, bars=..., root=60)`` so a
caller can run the whole set uniformly; :data:`PERFORMERS` maps each name to its
generator.
"""

from __future__ import annotations

from collections.abc import Callable

from accompanist.tokenizer import Note, TokenizerConfig

__all__ = [
    "MAJOR_SCALE_INTERVALS",
    "major_scale",
    "silence",
    "held_note",
    "scale",
    "arpeggio",
    "out_of_key",
    "sparse_to_dense",
    "busy_solo",
    "laying_out",
    "open_phrase",
    "PERFORMERS",
]

# Semitone offsets of a major scale over one octave (root to leading tone).
MAJOR_SCALE_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
_MAJOR_TRIAD = (0, 4, 7, 12)
# Semitones that are never in a major scale, for the out-of-key performer.
_CHROMATIC_NON_SCALE = (1, 3, 6, 8, 10)
_DEFAULT_VELOCITY = 80


def _cfg(config: TokenizerConfig | None) -> TokenizerConfig:
    return config or TokenizerConfig()


def major_scale(root: int, length: int) -> list[int]:
    """Ascending major-scale pitches from ``root``, spanning octaves as needed."""
    out: list[int] = []
    for i in range(length):
        octave, degree = divmod(i, len(MAJOR_SCALE_INTERVALS))
        out.append(root + 12 * octave + MAJOR_SCALE_INTERVALS[degree])
    return out


def _sequence(pitches: list[int], step_beats: float, start: float = 0.0) -> list[Note]:
    """Lay ``pitches`` end to end, each ``step_beats`` long, from ``start``."""
    notes: list[Note] = []
    t = start
    for pitch in pitches:
        notes.append(Note(pitch, _DEFAULT_VELOCITY, t, t + step_beats))
        t += step_beats
    return notes


def silence(config: TokenizerConfig | None = None, *, bars: int = 2, root: int = 60) -> list[Note]:
    """No notes: the performer plays nothing."""
    return []


def held_note(
    config: TokenizerConfig | None = None, *, bars: int = 2, root: int = 60
) -> list[Note]:
    """A single note sustained for the whole span."""
    c = _cfg(config)
    total_beats = bars * c.beats_per_bar
    return [Note(root, _DEFAULT_VELOCITY, 0.0, float(total_beats))]


def scale(config: TokenizerConfig | None = None, *, bars: int = 2, root: int = 60) -> list[Note]:
    """An ascending major scale, one note per beat, all in key."""
    c = _cfg(config)
    count = bars * c.beats_per_bar
    return _sequence(major_scale(root, count), step_beats=1.0)


def arpeggio(config: TokenizerConfig | None = None, *, bars: int = 2, root: int = 60) -> list[Note]:
    """A major-triad arpeggio (root, third, fifth, octave), one note per beat."""
    c = _cfg(config)
    count = bars * c.beats_per_bar
    pitches = [root + _MAJOR_TRIAD[i % len(_MAJOR_TRIAD)] for i in range(count)]
    return _sequence(pitches, step_beats=1.0)


def out_of_key(
    config: TokenizerConfig | None = None, *, bars: int = 2, root: int = 60
) -> list[Note]:
    """Only non-scale pitch classes, one note per beat: every note out of key."""
    c = _cfg(config)
    count = bars * c.beats_per_bar
    pitches = [root + _CHROMATIC_NON_SCALE[i % len(_CHROMATIC_NON_SCALE)] for i in range(count)]
    return _sequence(pitches, step_beats=1.0)


def sparse_to_dense(
    config: TokenizerConfig | None = None, *, bars: int = 4, root: int = 60
) -> list[Note]:
    """A ramp in density: bar ``i`` holds ``2**i`` evenly spaced notes."""
    c = _cfg(config)
    pitches = major_scale(root, len(MAJOR_SCALE_INTERVALS))
    notes: list[Note] = []
    index = 0
    for bar in range(bars):
        count = 2**bar
        slot = c.beats_per_bar / count
        for k in range(count):
            start = bar * c.beats_per_bar + k * slot
            pitch = pitches[index % len(pitches)]
            notes.append(Note(pitch, _DEFAULT_VELOCITY, start, start + slot))
            index += 1
    return notes


def busy_solo(
    config: TokenizerConfig | None = None, *, bars: int = 2, root: int = 60
) -> list[Note]:
    """A continuous run of grid-step notes: the densest in-key input."""
    c = _cfg(config)
    count = bars * c.steps_per_bar
    pitches = major_scale(root, len(MAJOR_SCALE_INTERVALS))
    run = [pitches[i % len(pitches)] for i in range(count)]
    return _sequence(run, step_beats=c.step_in_beats)


def laying_out(
    config: TokenizerConfig | None = None, *, bars: int = 4, root: int = 60
) -> list[Note]:
    """Play the first bar, rest through the middle, then return in the last bar."""
    c = _cfg(config)
    if bars < 3:
        bars = 3
    pitches = major_scale(root, c.beats_per_bar)
    opening = _sequence(pitches, step_beats=1.0, start=0.0)
    last_start = (bars - 1) * c.beats_per_bar
    closing = _sequence(pitches, step_beats=1.0, start=float(last_start))
    return opening + closing


def open_phrase(
    config: TokenizerConfig | None = None, *, bars: int = 2, root: int = 60
) -> list[Note]:
    """A short phrase in the first beat, then open space to the end."""
    c = _cfg(config)
    phrase = major_scale(root, 3)
    step = c.step_in_beats
    return _sequence(phrase, step_beats=step, start=0.0)


PERFORMERS: dict[str, Callable[..., list[Note]]] = {
    "silence": silence,
    "held_note": held_note,
    "scale": scale,
    "arpeggio": arpeggio,
    "out_of_key": out_of_key,
    "sparse_to_dense": sparse_to_dense,
    "busy_solo": busy_solo,
    "laying_out": laying_out,
    "open_phrase": open_phrase,
}
