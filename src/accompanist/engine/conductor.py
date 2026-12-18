"""The Conductor: the engine's model of the shared musical frame.

The Conductor owns the shared frame the rest of the engine reads: tempo and beat
phase, bar position, key, and (from M2) chord and form position, each with a
confidence. It is read-only state the scheduler and responder may consult, not a
new model input, so exposing it leaves the M1 model's inputs and the responder's
behaviour unchanged.

M1 is static: :class:`StaticConductor` returns the fixed click tempo (read from
the :class:`~accompanist.engine.clock.Clock`) and the chosen key as constants,
with full confidence and no chord or form yet. M2 will follow the chart
deterministically on the click; A1-A3 will estimate and then track the frame from
what is heard, lowering the confidences accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar, runtime_checkable

from accompanist.tokenizer import TokenizerConfig

from .clock import Clock

__all__ = [
    "Estimate",
    "KeySignature",
    "Frame",
    "Conductor",
    "StaticConductor",
    "frame_to_dict",
]

T = TypeVar("T")


@dataclass(frozen=True)
class Estimate(Generic[T]):
    """A frame quantity paired with a confidence in ``[0, 1]``.

    In M1 every estimate is certain (confidence ``1.0``): the click and the chosen
    key are hard knowledge. Later milestones that estimate the frame from the
    performance report lower confidences here.
    """

    value: T
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")


@dataclass(frozen=True)
class KeySignature:
    """A tonal centre in the frame: a tonic pitch class and a mode name.

    A frame-local value so the engine does not depend on
    :class:`accompanist.baseline.Key`; it carries the same tonic and mode.
    """

    tonic: int
    mode: str = "major"

    def __post_init__(self) -> None:
        if not 0 <= self.tonic <= 11:
            raise ValueError("tonic must be a pitch class in 0..11")


@dataclass(frozen=True)
class Frame:
    """The shared frame at one tick.

    ``beat_phase`` is the position within the current beat in ``[0, 1)`` and
    ``bar_position`` is the zero-based beat index within the bar. ``chord`` and
    ``form_position`` are ``None`` in M1 and carry M2's chart reading once it
    exists; the extra fields leave room for later intent and forecast state
    without changing this shape.
    """

    tick: int
    tempo: Estimate[float]
    beat_phase: Estimate[float]
    bar_position: Estimate[int]
    key: Estimate[KeySignature]
    chord: Estimate[str] | None = None
    form_position: Estimate[int] | None = None


@runtime_checkable
class Conductor(Protocol):
    """A source of the shared frame, read once per tick by an engine run."""

    def frame_at(self, tick: int) -> Frame:
        """Return the frame as it stands at ``tick``."""
        ...


@dataclass
class StaticConductor:
    """The M1 Conductor: a fixed click tempo and a chosen key, as constants.

    Reads tempo from the engine's clock and returns the configured key; beat
    phase and bar position come from the tick and the tokenizer grid. There is no
    chord or form yet, so those fields are ``None``. Every estimate is certain.
    """

    clock: Clock
    config: TokenizerConfig
    key: KeySignature

    def frame_at(self, tick: int) -> Frame:
        spb = self.config.steps_per_beat
        beats_per_bar = self.config.beats_per_bar
        return Frame(
            tick=tick,
            tempo=Estimate(self.clock.bpm, 1.0),
            beat_phase=Estimate((tick % spb) / spb, 1.0),
            bar_position=Estimate((tick // spb) % beats_per_bar, 1.0),
            key=Estimate(self.key, 1.0),
            chord=None,
            form_position=None,
        )


def _estimate_dict(estimate: Estimate[object] | None) -> dict[str, object] | None:
    if estimate is None:
        return None
    value: object = estimate.value
    if isinstance(value, KeySignature):
        value = {"tonic": value.tonic, "mode": value.mode}
    return {"value": value, "confidence": estimate.confidence}


def frame_to_dict(frame: Frame) -> dict[str, object]:
    """Serialise a :class:`Frame` to plain JSON-ready data."""
    return {
        "tick": frame.tick,
        "tempo": _estimate_dict(frame.tempo),
        "beat_phase": _estimate_dict(frame.beat_phase),
        "bar_position": _estimate_dict(frame.bar_position),
        "key": _estimate_dict(frame.key),
        "chord": _estimate_dict(frame.chord),
        "form_position": _estimate_dict(frame.form_position),
    }
