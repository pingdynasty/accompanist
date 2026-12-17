"""Scripted performer inputs for the evaluation suite (DEL6).

These are the stimulus performances the model is asked to accompany. The engine
and the evaluation share one definition of the set, so this module wraps the
generators in :mod:`accompanist.engine.performers` and transposes them into the
checkpoint's key. Each stimulus becomes a :class:`ScriptedPerformance` carrying
the performer notes and a one-line description for the report.
"""

from __future__ import annotations

from dataclasses import dataclass

from accompanist.engine.performers import PERFORMERS
from accompanist.tokenizer import Note

from .theory import SCALES, Key

__all__ = ["ScriptedPerformance", "scripted_performances"]

# Register for the performer part: the tonic lands near middle C.
_BASE_PITCH = 60

# One-line descriptions of each stimulus, keyed by its name in PERFORMERS.
_DESCRIPTIONS = {
    "silence": "no notes, the performer lays out entirely",
    "held_note": "a single tonic sustained across the span",
    "scale": "an ascending scale, one note per beat, all in key",
    "arpeggio": "a tonic-triad arpeggio, one note per beat",
    "out_of_key": "only non-scale pitches, every note outside the key",
    "sparse_to_dense": "a ramp in density, each bar busier than the last",
    "busy_solo": "a dense grid-step run up the scale",
    "laying_out": "an opening phrase, a silent middle, then a return",
    "open_phrase": "a short phrase at the top, then open space",
}


@dataclass(frozen=True)
class ScriptedPerformance:
    """A named stimulus: performer notes plus a one-line description."""

    name: str
    description: str
    notes: tuple[Note, ...]


def scripted_performances(key: Key) -> list[ScriptedPerformance]:
    """Build the scripted stimulus performances transposed into ``key``."""
    root = _BASE_PITCH + key.tonic
    intervals = SCALES[key.mode]
    return [
        ScriptedPerformance(
            name=name,
            description=_DESCRIPTIONS[name],
            notes=tuple(generator(root=root, intervals=intervals)),
        )
        for name, generator in PERFORMERS.items()
    ]
