"""Live MIDI ports, behind ``LIVE_MIDI=1``.

This is the only part of the engine that touches real MIDI, and it is disabled
unless the environment sets ``LIVE_MIDI=1``. It opens virtual ports the engine
creates itself (via python-rtmidi) and never sends to the hardware devices
attached to the machine. ``rtmidi`` is imported lazily inside the functions, so
importing the engine never loads it and the gates, which run headless, never open
a port.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from accompanist.tokenizer import TokenizerConfig

from .clock import RealTimeClock
from .conductor import Conductor
from .events import MidiMessage, PerformerEvent
from .responder import Responder, ResponderContext
from .scheduler import _clamp_pitch
from .timeline import EmittedNote, TimelineLog

__all__ = [
    "live_enabled",
    "require_live",
    "LivePortError",
    "PortRequest",
    "OpenedPort",
    "match_port",
    "list_ports",
    "LivePorts",
    "run_live",
]

_DEFAULT_IN_PORT = "accompanist performer in"
_DEFAULT_OUT_PORT = "accompanist out"


def live_enabled() -> bool:
    """True only when ``LIVE_MIDI=1`` is set in the environment."""
    return os.environ.get("LIVE_MIDI") == "1"


def require_live() -> None:
    """Refuse to touch MIDI hardware unless live mode is explicitly enabled."""
    if not live_enabled():
        raise RuntimeError(
            "live MIDI is disabled; set LIVE_MIDI=1 to open virtual ports"
        )


class LivePortError(RuntimeError):
    """A requested MIDI port could not be resolved to exactly one port."""


@dataclass(frozen=True)
class PortRequest:
    """How to open one direction's MIDI port.

    - ``virtual`` true: create a virtual port named ``name`` (or the direction's
      default name when ``name`` is None). This is the only mode agents, tests,
      the scripted session and the DEL3 timing measurement may ever use.
    - ``name`` given, ``virtual`` false: match an existing port by ``name`` (exact
      first, then a case-insensitive substring); open the match, or, when no port
      matches, create a virtual port named ``name``.
    - ``name`` None, ``virtual`` false: open the first available existing port, or
      fail when none exists. Opens a real hardware port, so it is for the
      operator's own sessions only.
    """

    name: str | None = None
    virtual: bool = False


@dataclass(frozen=True)
class OpenedPort:
    """Which port was opened, and whether it already existed or was created."""

    name: str
    created: bool

    def describe(self, direction: str) -> str:
        if self.created:
            return f"created virtual {direction} port {self.name!r}"
        return f"opened existing {direction} port {self.name!r}"


def match_port(available: list[str], name: str) -> int | None:
    """Index of the one port matching ``name``, or None when nothing matches.

    An exact name match wins over substring matches. A case-insensitive substring
    match is tried only when there is no exact match. Raises
    :class:`LivePortError` listing the candidates when more than one port matches
    at the level that first matches.
    """
    exact = [i for i, p in enumerate(available) if p == name]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        matched = ", ".join(repr(available[i]) for i in exact)
        raise LivePortError(
            f"{len(exact)} ports are named {name!r}: {matched}; name it more precisely"
        )
    lowered = name.lower()
    subs = [i for i, p in enumerate(available) if lowered in p.lower()]
    if len(subs) == 1:
        return subs[0]
    if len(subs) > 1:
        matched = ", ".join(repr(available[i]) for i in subs)
        raise LivePortError(
            f"{name!r} matches {len(subs)} ports: {matched}; name it more precisely"
        )
    return None


def _open_port(
    midi: object, request: PortRequest, default_name: str, direction: str
) -> OpenedPort:
    """Open one rtmidi port per ``request`` and report what was opened.

    ``midi`` is an rtmidi ``MidiIn``/``MidiOut`` (or a fake exposing ``get_ports``,
    ``open_port`` and ``open_virtual_port``). This does not gate on ``LIVE_MIDI``;
    :class:`LivePorts` does that before it is reached.
    """
    if request.virtual:
        name = request.name or default_name
        midi.open_virtual_port(name)  # type: ignore[attr-defined]
        return OpenedPort(name, created=True)

    available = list(midi.get_ports())  # type: ignore[attr-defined]
    if request.name is None:
        if not available:
            raise LivePortError(
                f"no MIDI {direction} ports are available; connect a device or pass "
                "--virtual to use the engine's own virtual ports"
            )
        midi.open_port(0)  # type: ignore[attr-defined]
        return OpenedPort(available[0], created=False)

    index = match_port(available, request.name)
    if index is None:
        midi.open_virtual_port(request.name)  # type: ignore[attr-defined]
        return OpenedPort(request.name, created=True)
    midi.open_port(index)  # type: ignore[attr-defined]
    return OpenedPort(available[index], created=False)


def list_ports() -> tuple[list[str], list[str]]:
    """The available input and output MIDI port names. Requires ``LIVE_MIDI=1``.

    Only enumerates ports; it never opens or sends to one.
    """
    require_live()
    import rtmidi  # lazy: never imported when live mode is off

    midi_in = rtmidi.MidiIn()
    midi_out = rtmidi.MidiOut()
    try:
        return list(midi_in.get_ports()), list(midi_out.get_ports())
    finally:
        del midi_in
        del midi_out


class LivePorts:
    """A pair of rtmidi ports the engine drives, usable as a context manager.

    Each direction follows its :class:`PortRequest`. With no requests both
    default to the engine's own virtual ports, so engine-internal callers, agents
    and tests never touch hardware. Opening an existing hardware port happens only
    when a request asks for it (a name that matches, or the first-existing
    default), which is for the operator's own sessions.
    """

    def __init__(
        self,
        in_request: PortRequest | None = None,
        out_request: PortRequest | None = None,
    ) -> None:
        require_live()
        self.in_request = in_request or PortRequest(virtual=True)
        self.out_request = out_request or PortRequest(virtual=True)
        self.in_opened: OpenedPort | None = None
        self.out_opened: OpenedPort | None = None
        self._midi_in = None
        self._midi_out = None

    def open(self) -> LivePorts:
        require_live()
        import rtmidi  # lazy: never imported when live mode is off

        self._midi_in = rtmidi.MidiIn()
        self._midi_out = rtmidi.MidiOut()
        self.in_opened = _open_port(
            self._midi_in, self.in_request, _DEFAULT_IN_PORT, "input"
        )
        self.out_opened = _open_port(
            self._midi_out, self.out_request, _DEFAULT_OUT_PORT, "output"
        )
        return self

    def poll(self) -> list[tuple[list[int], float]]:
        """Drain pending incoming messages as ``(bytes, delta_seconds)``."""
        if self._midi_in is None:
            raise RuntimeError("ports are not open")
        messages: list[tuple[list[int], float]] = []
        while True:
            item = self._midi_in.get_message()
            if item is None:
                break
            data, delta = item
            messages.append((list(data), delta))
        return messages

    def send(self, data: list[int]) -> None:
        if self._midi_out is None:
            raise RuntimeError("ports are not open")
        self._midi_out.send_message(data)

    def close(self) -> None:
        for port in (self._midi_in, self._midi_out):
            if port is not None:
                port.close_port()
        self._midi_in = None
        self._midi_out = None

    def __enter__(self) -> LivePorts:
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()


def _message_from_bytes(data: list[int], time_beats: float) -> MidiMessage | None:
    if len(data) < 3:
        return None
    status, pitch, velocity = data[0], data[1], data[2]
    kind = status & 0xF0
    if kind == 0x90 and velocity > 0:
        return MidiMessage("note_on", pitch, velocity, time_beats)
    if kind == 0x80 or (kind == 0x90 and velocity == 0):
        return MidiMessage("note_off", pitch, 0, time_beats)
    return None


def run_live(
    responder: Responder,
    config: TokenizerConfig | None = None,
    *,
    bpm: float = 120.0,
    num_ticks: int = 0,
    ports: LivePorts | None = None,
    conductor: Conductor | None = None,
    timeline: TimelineLog | None = None,
) -> None:
    """Run the scheduler loop against live virtual ports until ``num_ticks``.

    Requires ``LIVE_MIDI=1``. Opens its own virtual ports when ``ports`` is not
    given. ``num_ticks`` of 0 runs until interrupted. When ``timeline`` is given,
    each tick's heard events, emitted notes and (with ``conductor``) frame are
    logged; logging only reads engine state and does not change what is played.
    """
    require_live()
    cfg = config or TokenizerConfig()
    clock = RealTimeClock(cfg.steps_per_beat, bpm)
    owns_ports = ports is None
    ports = ports or LivePorts()
    if owns_ports:
        ports.open()
    responder.reset()
    history: list[PerformerEvent] = []
    active: dict[int, int] = {}
    pending_offsets: list[tuple[int, int]] = []
    clock.start()
    try:
        t = 0
        while num_ticks == 0 or t < num_ticks:
            clock.wait_until(t)
            heard_now: list[PerformerEvent] = []
            for data, _delta in ports.poll():
                msg = _message_from_bytes(data, clock.tick_to_beats(t))
                if msg is None:
                    continue
                if msg.is_onset:
                    event = PerformerEvent("note_on", t, msg.pitch, msg.velocity)
                    history.append(event)
                    heard_now.append(event)
                    active[msg.pitch] = t
                else:
                    event = PerformerEvent("note_off", t, msg.pitch)
                    history.append(event)
                    heard_now.append(event)
                    active.pop(msg.pitch, None)
            now_offsets = [p for (tick, p) in pending_offsets if tick == t]
            pending_offsets = [(tick, p) for (tick, p) in pending_offsets if tick != t]
            for pitch in now_offsets:
                ports.send([0x80, pitch, 0])
            context = ResponderContext(
                tick=t, config=cfg, history=history, active_pitches=frozenset(active)
            )
            emitted_now: list[EmittedNote] = []
            for out_note in responder.respond(context) or []:
                pitch = _clamp_pitch(out_note.pitch, cfg)
                velocity = max(1, min(127, out_note.velocity))
                duration = max(1, out_note.duration_ticks)
                ports.send([0x90, pitch, velocity])
                pending_offsets.append((t + duration, pitch))
                if timeline is not None:
                    emitted_now.append(EmittedNote(pitch, velocity, duration, t))
            if timeline is not None:
                frame = conductor.frame_at(t) if conductor is not None else None
                timeline.record(
                    tick=t, heard=heard_now, done=emitted_now, frame=frame
                )
            t += 1
    finally:
        for _tick, pitch in pending_offsets:
            ports.send([0x80, pitch, 0])
        if owns_ports:
            ports.close()
