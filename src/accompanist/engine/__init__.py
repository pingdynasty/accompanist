"""Real-time engine: a tick-driven scheduler and the pieces around it.

The scheduler reads performer MIDI, quantises it to the tokenizer grid, calls a
pluggable responder once per tick, and plays the accompaniment on tick
boundaries. A simulated clock runs the whole thing headless and deterministically
for tests and evaluation; live MIDI ports sit behind ``LIVE_MIDI=1`` in
:mod:`accompanist.engine.live` and are never opened by a gate.
"""

from __future__ import annotations

from .clock import Clock, RealTimeClock, SimulatedClock
from .conductor import (
    Conductor,
    Estimate,
    Frame,
    KeySignature,
    StaticConductor,
    frame_to_dict,
)
from .events import (
    MidiMessage,
    OutNote,
    PerformerEvent,
    messages_to_notes,
    notes_to_messages,
)
from .performers import PERFORMERS
from .responder import (
    EchoResponder,
    PulseResponder,
    Responder,
    ResponderContext,
    SilentResponder,
)
from .scheduler import Scheduler, SchedulerResult
from .timeline import TIMELINE_VERSION, EmittedNote, TimelineLog, open_timeline

__all__ = [
    "Clock",
    "SimulatedClock",
    "RealTimeClock",
    "MidiMessage",
    "PerformerEvent",
    "OutNote",
    "notes_to_messages",
    "messages_to_notes",
    "Responder",
    "ResponderContext",
    "SilentResponder",
    "EchoResponder",
    "PulseResponder",
    "Scheduler",
    "SchedulerResult",
    "PERFORMERS",
    "Conductor",
    "StaticConductor",
    "Frame",
    "Estimate",
    "KeySignature",
    "frame_to_dict",
    "TimelineLog",
    "EmittedNote",
    "open_timeline",
    "TIMELINE_VERSION",
]
