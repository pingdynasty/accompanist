"""Scripted performer inputs for driving and evaluating the engine.

Each generator returns a list of :class:`~accompanist.tokenizer.Note` in beats,
deterministic and quantised to the grid, that stands in for a performer. They
cover the behaviours the evaluation probes: silence, a held note, a scale, an
arpeggio, out-of-key playing, a ramp from sparse to dense, a busy solo, laying
out mid-phrase, and an open phrase that leaves space. The scheduler consumes them
directly, and the evaluation reuses them as fixed test performances, so this
module is the single source of truth for the stimulus set.

All generators share the signature ``(config=None, *, bars=..., root=60,
intervals=MAJOR_SCALE_INTERVALS)`` so a caller can run the whole set uniformly.
``root`` places the tonic and ``intervals`` give the mode as semitone offsets
from it, which lets the evaluation transpose the stimuli into any key while the
engine uses the C-major default. :data:`PERFORMERS` maps each name to its
generator.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from accompanist.tokenizer import Note, TokenizerConfig

__all__ = [
    "MAJOR_SCALE_INTERVALS",
    "major_scale",
    "scale_pitches",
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
_DEFAULT_VELOCITY = 80


def _cfg(config: TokenizerConfig | None) -> TokenizerConfig:
    return config or TokenizerConfig()


def scale_pitches(root: int, length: int, intervals: Sequence[int]) -> list[int]:
    """Ascending pitches from ``root`` following ``intervals``, spanning octaves."""
    out: list[int] = []
    for i in range(length):
        octave, degree = divmod(i, len(intervals))
        out.append(root + 12 * octave + intervals[degree])
    return out


def major_scale(root: int, length: int) -> list[int]:
    """Ascending major-scale pitches from ``root``, spanning octaves as needed."""
    return scale_pitches(root, length, MAJOR_SCALE_INTERVALS)


def _non_scale_pitch_classes(intervals: Sequence[int]) -> tuple[int, ...]:
    """The pitch classes that ``intervals`` leaves out, as out-of-key material."""
    in_scale = {i % 12 for i in intervals}
    return tuple(pc for pc in range(12) if pc not in in_scale)


def _sequence(pitches: list[int], step_beats: float, start: float = 0.0) -> list[Note]:
    """Lay ``pitches`` end to end, each ``step_beats`` long, from ``start``."""
    notes: list[Note] = []
    t = start
    for pitch in pitches:
        notes.append(Note(pitch, _DEFAULT_VELOCITY, t, t + step_beats))
        t += step_beats
    return notes


def silence(
    config: TokenizerConfig | None = None,
    *,
    bars: int = 2,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """No notes: the performer plays nothing."""
    return []


def held_note(
    config: TokenizerConfig | None = None,
    *,
    bars: int = 2,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """A single note sustained for the whole span."""
    c = _cfg(config)
    total_beats = bars * c.beats_per_bar
    return [Note(root, _DEFAULT_VELOCITY, 0.0, float(total_beats))]


def scale(
    config: TokenizerConfig | None = None,
    *,
    bars: int = 2,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """An ascending scale, one note per beat, all in key."""
    c = _cfg(config)
    count = bars * c.beats_per_bar
    return _sequence(scale_pitches(root, count, intervals), step_beats=1.0)


def arpeggio(
    config: TokenizerConfig | None = None,
    *,
    bars: int = 2,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """A triad arpeggio (root, third, fifth, octave) of the key, one per beat."""
    c = _cfg(config)
    count = bars * c.beats_per_bar
    triad = (intervals[0], intervals[2], intervals[4], 12)
    pitches = [root + triad[i % len(triad)] for i in range(count)]
    return _sequence(pitches, step_beats=1.0)


def out_of_key(
    config: TokenizerConfig | None = None,
    *,
    bars: int = 2,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """Only non-scale pitch classes, one note per beat: every note out of key."""
    c = _cfg(config)
    count = bars * c.beats_per_bar
    out_tones = _non_scale_pitch_classes(intervals)
    if not out_tones:  # a scale spanning all twelve pitch classes has no outside
        return []
    pitches = [root + out_tones[i % len(out_tones)] for i in range(count)]
    return _sequence(pitches, step_beats=1.0)


def sparse_to_dense(
    config: TokenizerConfig | None = None,
    *,
    bars: int = 4,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """A ramp in density: bar ``i`` holds ``2**i`` evenly spaced notes."""
    c = _cfg(config)
    pitches = scale_pitches(root, len(intervals), intervals)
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
    config: TokenizerConfig | None = None,
    *,
    bars: int = 2,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """A continuous run of grid-step notes: the densest in-key input."""
    c = _cfg(config)
    count = bars * c.steps_per_bar
    pitches = scale_pitches(root, len(intervals), intervals)
    run = [pitches[i % len(pitches)] for i in range(count)]
    return _sequence(run, step_beats=c.step_in_beats)


def laying_out(
    config: TokenizerConfig | None = None,
    *,
    bars: int = 4,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """Play the first bar, rest through the middle, then return in the last bar."""
    c = _cfg(config)
    if bars < 3:
        bars = 3
    pitches = scale_pitches(root, c.beats_per_bar, intervals)
    opening = _sequence(pitches, step_beats=1.0, start=0.0)
    last_start = (bars - 1) * c.beats_per_bar
    closing = _sequence(pitches, step_beats=1.0, start=float(last_start))
    return opening + closing


def open_phrase(
    config: TokenizerConfig | None = None,
    *,
    bars: int = 2,
    root: int = 60,
    intervals: Sequence[int] = MAJOR_SCALE_INTERVALS,
) -> list[Note]:
    """A short phrase in the first beat, then open space to the end."""
    c = _cfg(config)
    phrase = scale_pitches(root, 3, intervals)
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
