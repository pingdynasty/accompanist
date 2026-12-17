"""Event types the real-time engine passes around.

The engine speaks two representations. :class:`MidiMessage` is a timed note-on or
note-off whose ``time`` is in quarter-note beats; it is what flows in from a
performer and out to a sink, and it round-trips with the tokenizer's
:class:`~accompanist.tokenizer.Note`. :class:`PerformerEvent` and
:class:`OutNote` are grid-aligned: the scheduler quantises incoming messages to
``PerformerEvent`` on the tokenizer grid, hands them to a responder, and the
responder returns ``OutNote`` accompaniment events the scheduler places on tick
boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

from accompanist.tokenizer import Note

__all__ = [
    "MidiMessage",
    "PerformerEvent",
    "OutNote",
    "notes_to_messages",
    "messages_to_notes",
]


@dataclass(frozen=True)
class MidiMessage:
    """A timed note-on or note-off, ``time`` in quarter-note beats.

    A note-on with velocity 0 is treated as a note-off, matching MIDI running
    status; :attr:`is_onset` folds that convention in.
    """

    kind: str  # "note_on" | "note_off"
    pitch: int
    velocity: int
    time: float

    @property
    def is_onset(self) -> bool:
        return self.kind == "note_on" and self.velocity > 0


@dataclass(frozen=True)
class PerformerEvent:
    """A performer note-on or note-off quantised to a grid tick."""

    kind: str  # "note_on" | "note_off"
    tick: int
    pitch: int
    velocity: int = 0

    @property
    def is_onset(self) -> bool:
        return self.kind == "note_on" and self.velocity > 0


@dataclass(frozen=True)
class OutNote:
    """An accompaniment note a responder asks the scheduler to play.

    The scheduler decides which tick it lands on; ``duration_ticks`` is how long
    it sounds, clamped to at least one tick.
    """

    pitch: int
    velocity: int = 80
    duration_ticks: int = 1


def notes_to_messages(notes: list[Note]) -> list[MidiMessage]:
    """Flatten notes (in beats) into a time-ordered note-on/note-off stream."""
    messages: list[MidiMessage] = []
    for n in notes:
        messages.append(MidiMessage("note_on", n.pitch, n.velocity, n.start))
        messages.append(MidiMessage("note_off", n.pitch, 0, n.end))
    # Release before onset when two events share a time, so a note ending exactly
    # as a same-pitch note begins is not swallowed.
    messages.sort(key=lambda m: (m.time, 0 if m.kind == "note_off" else 1, m.pitch))
    return messages


def messages_to_notes(messages: list[MidiMessage]) -> list[Note]:
    """Pair note-ons with their matching note-offs back into notes (in beats)."""
    ordered = sorted(
        messages, key=lambda m: (m.time, 0 if m.kind == "note_off" else 1, m.pitch)
    )
    open_by_pitch: dict[int, list[MidiMessage]] = {}
    notes: list[Note] = []
    for m in ordered:
        if m.is_onset:
            open_by_pitch.setdefault(m.pitch, []).append(m)
        else:
            stack = open_by_pitch.get(m.pitch)
            if stack:
                onset = stack.pop(0)
                end = max(m.time, onset.time)
                if end > onset.time:
                    notes.append(Note(onset.pitch, onset.velocity, onset.time, end))
    notes.sort(key=lambda x: (x.start, x.pitch))
    return notes
