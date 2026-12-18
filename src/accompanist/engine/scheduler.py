"""The tick-driven scheduler: the core of the real-time engine.

The scheduler reads performer MIDI, quantises every onset to the tokenizer grid,
calls a responder once per tick, and places the accompaniment it returns on the
next tick boundary. It is driven by a :class:`~accompanist.engine.clock.Clock`;
with a :class:`~accompanist.engine.clock.SimulatedClock` it runs headless in
virtual time, so a whole performance is scheduled instantly and deterministically.

Timing contract
----------------
A tick is one grid step. The responder is called at tick ``t`` with every
performer event quantised to a tick ``<= t``; the notes it returns are emitted at
tick ``t + response_latency_ticks`` (one tick by default, modelling the engine's
read-think-play cycle). Because the scheduler stamps output onto integer ticks,
every output note lands exactly on a tick boundary and none is dropped.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig

from .clock import Clock, SimulatedClock
from .conductor import Conductor
from .events import (
    MidiMessage,
    PerformerEvent,
    messages_to_notes,
    notes_to_messages,
)
from .responder import Responder, ResponderContext
from .timeline import EmittedNote, TimelineLog

__all__ = ["SchedulerResult", "Scheduler"]

PerformerInput = list[MidiMessage] | list[Note] | str | Path


def _clamp_pitch(pitch: int, config: TokenizerConfig) -> int:
    return max(config.min_pitch, min(config.max_pitch, pitch))


@dataclass
class SchedulerResult:
    """The outcome of a run: the output note stream plus grid helpers."""

    output: list[MidiMessage]
    config: TokenizerConfig
    num_ticks: int

    @property
    def steps_per_beat(self) -> int:
        return self.config.steps_per_beat

    def onset_ticks(self) -> list[tuple[int, int]]:
        """``(tick, pitch)`` for every output onset, in grid order."""
        spb = self.config.steps_per_beat
        return sorted(
            (round(m.time * spb), m.pitch) for m in self.output if m.is_onset
        )

    def to_notes(self) -> list[Note]:
        return messages_to_notes(self.output)


class Scheduler:
    """Drive a responder against performer input on a metronome clock."""

    def __init__(
        self,
        config: TokenizerConfig | None = None,
        clock: Clock | None = None,
        response_latency_ticks: int = 1,
    ) -> None:
        self.config = config or TokenizerConfig()
        self.clock = clock or SimulatedClock(self.config.steps_per_beat)
        if self.clock.steps_per_beat != self.config.steps_per_beat:
            raise ValueError(
                "clock.steps_per_beat must match the tokenizer grid: "
                f"{self.clock.steps_per_beat} != {self.config.steps_per_beat}"
            )
        if response_latency_ticks < 0:
            raise ValueError("response_latency_ticks must be >= 0")
        self.response_latency_ticks = response_latency_ticks

    def _coerce_input(self, performer: PerformerInput) -> list[MidiMessage]:
        if isinstance(performer, (str, Path)):
            notes = Tokenizer(self.config).read_midi(performer)
            return notes_to_messages(notes)
        if not performer:
            return []
        first = performer[0]
        if isinstance(first, MidiMessage):
            return list(performer)  # type: ignore[arg-type]
        if isinstance(first, Note):
            return notes_to_messages(list(performer))  # type: ignore[arg-type]
        raise TypeError(f"unsupported performer input element: {type(first)!r}")

    def run(
        self,
        performer: PerformerInput,
        responder: Responder,
        num_ticks: int | None = None,
        *,
        conductor: Conductor | None = None,
        timeline: TimelineLog | None = None,
    ) -> SchedulerResult:
        """Schedule ``responder`` against ``performer`` and return the output.

        When ``timeline`` is given, each tick's heard performer events, emitted
        accompaniment and (when ``conductor`` is given) the frame are logged; the
        logging only reads engine state, so the output notes and their timing are
        the same as a run without it.
        """
        messages = self._coerce_input(performer)
        spb = self.config.steps_per_beat

        onsets_by_tick: dict[int, list[tuple[int, int]]] = defaultdict(list)
        offsets_by_tick: dict[int, list[int]] = defaultdict(list)
        max_input_tick = -1
        for m in messages:
            tick = round(m.time * spb)
            if tick < 0:
                raise ValueError(f"performer event at negative tick: {m}")
            if m.is_onset:
                onsets_by_tick[tick].append((m.pitch, m.velocity))
            else:
                offsets_by_tick[tick].append(m.pitch)
            max_input_tick = max(max_input_tick, tick)

        if num_ticks is None:
            # Run long enough to observe every performer onset and still emit the
            # latency-delayed response to the last of them.
            num_ticks = max_input_tick + 1
        if num_ticks < 0:
            raise ValueError("num_ticks must be >= 0")

        responder.reset()
        history: list[PerformerEvent] = []
        active: dict[int, int] = {}
        output: list[MidiMessage] = []
        pending_offsets: list[tuple[int, int]] = []  # (tick, pitch)

        for t in range(num_ticks):
            self.clock.wait_until(t)
            heard_now: list[PerformerEvent] = []
            for pitch, vel in sorted(onsets_by_tick.get(t, [])):
                event = PerformerEvent("note_on", t, pitch, vel)
                history.append(event)
                heard_now.append(event)
                active[pitch] = t
            for pitch in sorted(offsets_by_tick.get(t, [])):
                event = PerformerEvent("note_off", t, pitch)
                history.append(event)
                heard_now.append(event)
                active.pop(pitch, None)

            context = ResponderContext(
                tick=t,
                config=self.config,
                history=history,
                active_pitches=frozenset(active),
            )
            emit_tick = t + self.response_latency_ticks
            emitted_now: list[EmittedNote] = []
            for out_note in responder.respond(context) or []:
                pitch = _clamp_pitch(out_note.pitch, self.config)
                velocity = max(1, min(127, out_note.velocity))
                duration = max(1, out_note.duration_ticks)
                output.append(
                    MidiMessage("note_on", pitch, velocity, emit_tick / spb)
                )
                pending_offsets.append((emit_tick + duration, pitch))
                if timeline is not None:
                    emitted_now.append(
                        EmittedNote(pitch, velocity, duration, emit_tick)
                    )

            if timeline is not None:
                frame = conductor.frame_at(t) if conductor is not None else None
                timeline.record(
                    tick=t, heard=heard_now, done=emitted_now, frame=frame
                )

        for off_tick, pitch in pending_offsets:
            output.append(MidiMessage("note_off", pitch, 0, off_tick / spb))

        output.sort(
            key=lambda m: (m.time, 0 if m.kind == "note_off" else 1, m.pitch)
        )
        horizon = num_ticks + self.response_latency_ticks
        return SchedulerResult(output=output, config=self.config, num_ticks=horizon)
