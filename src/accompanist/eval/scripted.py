"""Scripted performer inputs for the evaluation suite (DEL6).

These are the stimulus performances the model is asked to accompany: silence, a
held note, a scale, an arpeggio, out-of-key playing, sparse-to-dense, a busy
solo, laying out, and an open phrase. Each is a short list of performer
:class:`~accompanist.tokenizer.Note` objects in beats, built relative to a key
so the same scripts transpose. They are deliberately tiny so the smoke
evaluation stays well under its time budget.
"""

from __future__ import annotations

from dataclasses import dataclass

from accompanist.tokenizer import Note

from .theory import SCALES, Key

__all__ = ["ScriptedPerformance", "scripted_performances"]

# Register for the performer part: the tonic lands near middle C.
_BASE_PITCH = 60


@dataclass(frozen=True)
class ScriptedPerformance:
    """A named stimulus: performer notes plus a one-line description."""

    name: str
    description: str
    notes: tuple[Note, ...]


def _pitch(key: Key, semitones: int) -> int:
    return _BASE_PITCH + key.tonic + semitones


def _scale_degrees(key: Key) -> tuple[int, ...]:
    return SCALES[key.mode]


def scripted_performances(key: Key) -> list[ScriptedPerformance]:
    """Build the scripted stimulus performances for ``key``."""
    deg = _scale_degrees(key)
    out: list[ScriptedPerformance] = []

    out.append(ScriptedPerformance("silence", "one bar of rest, no notes", ()))

    out.append(
        ScriptedPerformance(
            "held_note",
            "a single tonic held for a whole bar",
            (Note(_pitch(key, 0), 80, 0.0, 4.0),),
        )
    )

    out.append(
        ScriptedPerformance(
            "scale",
            "an ascending scale in eighth notes",
            tuple(
                Note(_pitch(key, d), 80, i * 0.5, i * 0.5 + 0.5)
                for i, d in enumerate(deg + (12,))
            ),
        )
    )

    arp = (0, deg[2], deg[4], 12)  # 1-3-5-8 of the mode
    out.append(
        ScriptedPerformance(
            "arpeggio",
            "a tonic-triad arpeggio in quarter notes",
            tuple(Note(_pitch(key, s), 80, i * 1.0, i * 1.0 + 1.0) for i, s in enumerate(arp)),
        )
    )

    out.append(
        ScriptedPerformance(
            "out_of_key",
            "deliberately chromatic, mostly outside the key",
            tuple(
                Note(_pitch(key, s), 80, i * 0.5, i * 0.5 + 0.5)
                for i, s in enumerate((1, 6, 8, 10, 1, 6, 8, 11))
            ),
        )
    )

    sparse_to_dense = (
        [Note(_pitch(key, 0), 70, 0.0, 1.0), Note(_pitch(key, deg[2]), 75, 2.0, 2.5)]
        + [
            Note(_pitch(key, deg[i % len(deg)]), 80, 4.0 + i * 0.25, 4.25 + i * 0.25)
            for i in range(8)
        ]
    )
    out.append(
        ScriptedPerformance(
            "sparse_to_dense",
            "a few notes, then a run of sixteenths",
            tuple(sparse_to_dense),
        )
    )

    out.append(
        ScriptedPerformance(
            "busy_solo",
            "a dense run of sixteenth notes up the scale",
            tuple(
                Note(
                    _pitch(key, deg[i % len(deg)] + 12 * (i // len(deg))),
                    85,
                    i * 0.25,
                    i * 0.25 + 0.25,
                )
                for i in range(16)
            ),
        )
    )

    out.append(
        ScriptedPerformance(
            "laying_out",
            "mostly rest with a single late entry",
            (Note(_pitch(key, deg[4]), 70, 3.0, 3.5),),
        )
    )

    out.append(
        ScriptedPerformance(
            "open_phrase",
            "a short rising phrase followed by space",
            (
                Note(_pitch(key, 0), 80, 0.0, 0.5),
                Note(_pitch(key, deg[1]), 80, 0.5, 1.0),
                Note(_pitch(key, deg[2]), 80, 1.0, 2.0),
            ),
        )
    )

    return out
