"""The responder interface and trivial stub responders.

A responder is the pluggable brain the scheduler calls once per tick. Given the
quantised performer input observed so far and the current tick, it returns the
accompaniment notes to play next. The rule-based baseline and the trained model
are responders; until they exist the engine ships small deterministic stubs so
the scheduler can be built and tested on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from accompanist.tokenizer import TokenizerConfig

from .events import OutNote, PerformerEvent

__all__ = [
    "ResponderContext",
    "Responder",
    "SilentResponder",
    "EchoResponder",
    "PulseResponder",
]


@dataclass
class ResponderContext:
    """What a responder sees at one tick.

    ``history`` is every performer event quantised so far, in tick order.
    ``active_pitches`` is the set of performer pitches currently sounding.
    """

    tick: int
    config: TokenizerConfig
    history: list[PerformerEvent] = field(default_factory=list)
    active_pitches: frozenset[int] = frozenset()

    @property
    def steps_per_beat(self) -> int:
        return self.config.steps_per_beat

    def onsets_at(self, tick: int) -> list[PerformerEvent]:
        return [e for e in self.history if e.tick == tick and e.is_onset]

    @property
    def current_onsets(self) -> list[PerformerEvent]:
        """Performer onsets quantised to the current tick."""
        return self.onsets_at(self.tick)


@runtime_checkable
class Responder(Protocol):
    """A pluggable accompaniment source."""

    def reset(self) -> None:
        """Clear any per-run state before a new run."""
        ...

    def respond(self, context: ResponderContext) -> list[OutNote]:
        """Return the notes to play in response to ``context``."""
        ...


def _clamp_pitch(pitch: int, config: TokenizerConfig) -> int:
    return max(config.min_pitch, min(config.max_pitch, pitch))


class SilentResponder:
    """A responder that never plays; the layout-out baseline."""

    def reset(self) -> None:
        return None

    def respond(self, context: ResponderContext) -> list[OutNote]:
        return []


@dataclass
class EchoResponder:
    """Echo each performer onset, transposed, as one accompaniment note.

    A stand-in responder for testing the scheduler: every performer onset at the
    current tick produces exactly one output note, so the expected output is easy
    to predict from the input.
    """

    transpose: int = -12
    velocity: int | None = None
    duration_ticks: int = 1

    def reset(self) -> None:
        return None

    def respond(self, context: ResponderContext) -> list[OutNote]:
        out: list[OutNote] = []
        for onset in context.current_onsets:
            pitch = _clamp_pitch(onset.pitch + self.transpose, context.config)
            velocity = self.velocity if self.velocity is not None else onset.velocity
            out.append(OutNote(pitch, velocity, self.duration_ticks))
        return out


@dataclass
class PulseResponder:
    """Play a fixed note on a regular tick period, ignoring the performer.

    A stand-in metronomic responder: it needs no input, so it exercises the
    scheduler's placement of output on tick boundaries on its own.
    """

    pitch: int = 36
    velocity: int = 80
    period_ticks: int = 4
    duration_ticks: int = 1

    def __post_init__(self) -> None:
        if self.period_ticks < 1:
            raise ValueError("period_ticks must be >= 1")

    def reset(self) -> None:
        return None

    def respond(self, context: ResponderContext) -> list[OutNote]:
        if context.tick % self.period_ticks == 0:
            return [OutNote(self.pitch, self.velocity, self.duration_ticks)]
        return []
