"""Command-line duet demo for the M1 accompanist (DEL7).

Lets the operator pick a key, tempo, feel (swing amount) and the voice the
accompanist plays, counts in, plays a duet against a performer, and records the
session as a multitrack MIDI file with the key, tempo and feel saved both in the
file and in a JSON sidecar. The performer and the accompaniment are recorded on
their own tracks.

The accompanist is a pluggable engine Responder. It is wired to the rule-based
baseline (:mod:`accompanist.baseline`) here; any other Responder, such as a
trained M1 checkpoint, can be passed in its place without changing the session
or the recording code.

Two session paths share one recording format:

- Offline (the default, and what the tests and the gate run): a scripted
  performer drives the scheduler on a
  :class:`~accompanist.engine.clock.SimulatedClock` in virtual time, with no MIDI
  ports and no network.
- Live (``LIVE_MIDI=1``): a real performer plays through the virtual ports
  :mod:`accompanist.engine.live` owns, and the loop records both parts as it
  runs. It never opens or sends to the hardware devices attached to the machine.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mido

from accompanist.baseline import Key, RuleBasedAccompanist
from accompanist.engine.clock import RealTimeClock, SimulatedClock
from accompanist.engine.conductor import KeySignature, StaticConductor
from accompanist.engine.events import PerformerEvent
from accompanist.engine.live import LivePorts, live_enabled, require_live
from accompanist.engine.performers import PERFORMERS
from accompanist.engine.responder import Responder, ResponderContext
from accompanist.engine.scheduler import Scheduler, _clamp_pitch
from accompanist.engine.timeline import EmittedNote, TimelineLog, open_timeline
from accompanist.tokenizer import Note, TokenizerConfig

__all__ = [
    "VOICES",
    "DEFAULT_VOICE",
    "DEFAULT_PERFORMER",
    "DemoSettings",
    "SessionRecording",
    "make_baseline_responder",
    "count_in_clicks",
    "run_offline",
    "run_live_session",
    "run_session",
    "write_recording",
    "key_display_name",
]

# Role/voice presets: the register the accompanist draws its line from, as a
# (low, high) MIDI pitch range the rule-based baseline reads. The names are the
# operator-facing choices; a swapped-in responder is free to read them too.
VOICES: dict[str, tuple[int, int]] = {
    "bass": (36, 60),
    "tenor": (48, 72),
    "alto": (60, 84),
}
DEFAULT_VOICE = "bass"

# The scripted performer used offline when none is named.
DEFAULT_PERFORMER = "scale"

# The count-in click: a woodblock-register note, accented on the first beat of
# each bar so the operator hears the downbeat.
_CLICK_PITCH = 76
_CLICK_ACCENT_VELOCITY = 100
_CLICK_VELOCITY = 70
_CLICK_BEATS = 0.5

_PITCH_CLASS_NAMES = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)


def key_display_name(key: Key) -> str:
    """A readable name for a key, e.g. ``"C major"`` or ``"A minor"``."""
    return f"{_PITCH_CLASS_NAMES[key.tonic % 12]} {key.mode}"


@dataclass(frozen=True)
class DemoSettings:
    """The operator's choices for one duet session.

    ``swing`` is the feel (an off-beat delay in ``[0, 1]``) the baseline reads.
    ``voice`` names a register preset in :data:`VOICES`. ``response_latency_ticks``
    is how many grid ticks pass between a responder seeing input and its notes
    sounding; the metronomic baseline wants 0, and a reactive responder sets it
    to one or more.
    """

    key: Key
    bpm: float = 120.0
    swing: float = 0.5
    voice: str = DEFAULT_VOICE
    num_bars: int = 4
    count_in_bars: int = 1
    response_latency_ticks: int = 0

    def __post_init__(self) -> None:
        if self.bpm <= 0:
            raise ValueError("bpm must be positive")
        if not 0.0 <= self.swing <= 1.0:
            raise ValueError("swing must be in [0, 1]")
        if self.voice not in VOICES:
            raise ValueError(f"unknown voice {self.voice!r}; known: {sorted(VOICES)}")
        if self.num_bars < 1:
            raise ValueError("num_bars must be >= 1")
        if self.count_in_bars < 0:
            raise ValueError("count_in_bars must be >= 0")
        if self.response_latency_ticks < 0:
            raise ValueError("response_latency_ticks must be >= 0")


@dataclass
class SessionRecording:
    """Everything one session produced, in absolute quarter-note beats.

    The count-in clicks occupy ``[0, count_in_beats)``; the performer and the
    accompaniment are offset to start at ``count_in_beats``.
    """

    settings: DemoSettings
    config: TokenizerConfig
    count_in: list[Note]
    performer: list[Note]
    accompaniment: list[Note]

    @property
    def count_in_beats(self) -> float:
        return self.settings.count_in_bars * self.config.beats_per_bar


def make_baseline_responder(settings: DemoSettings) -> RuleBasedAccompanist:
    """Build the rule-based baseline responder for ``settings``."""
    low, high = VOICES[settings.voice]
    return RuleBasedAccompanist(
        key=settings.key, swing=settings.swing, low=low, high=high
    )


def _make_conductor(
    clock: SimulatedClock | RealTimeClock,
    config: TokenizerConfig,
    settings: DemoSettings,
) -> StaticConductor:
    """The M1 Conductor for this session: the session's click tempo and key."""
    key = KeySignature(settings.key.tonic, settings.key.mode)
    return StaticConductor(clock=clock, config=config, key=key)


def _timeline_meta(
    settings: DemoSettings, config: TokenizerConfig
) -> dict[str, object]:
    return {
        "steps_per_beat": config.steps_per_beat,
        "beats_per_bar": config.beats_per_bar,
        "bpm": settings.bpm,
        "key": {"tonic": settings.key.tonic, "mode": settings.key.mode},
    }


def count_in_clicks(
    settings: DemoSettings, config: TokenizerConfig, *, start_beat: float = 0.0
) -> list[Note]:
    """The count-in click notes, one per beat for ``count_in_bars`` bars."""
    clicks: list[Note] = []
    beats_per_bar = config.beats_per_bar
    total = settings.count_in_bars * beats_per_bar
    for i in range(total):
        beat = start_beat + i
        accent = i % beats_per_bar == 0
        velocity = _CLICK_ACCENT_VELOCITY if accent else _CLICK_VELOCITY
        clicks.append(Note(_CLICK_PITCH, velocity, beat, beat + _CLICK_BEATS))
    return clicks


def _shift(notes: Sequence[Note], delta: float) -> list[Note]:
    if delta == 0.0:
        return list(notes)
    return [
        Note(n.pitch, n.velocity, n.start + delta, n.end + delta, n.voice)
        for n in notes
    ]


def _resolve_performer(
    performer: str | Sequence[Note] | None,
    settings: DemoSettings,
    config: TokenizerConfig,
) -> list[Note]:
    if performer is None:
        performer = DEFAULT_PERFORMER
    if isinstance(performer, str):
        if performer not in PERFORMERS:
            raise ValueError(
                f"unknown performer {performer!r}; known: {sorted(PERFORMERS)}"
            )
        return PERFORMERS[performer](config, bars=settings.num_bars)
    return list(performer)


def run_offline(
    settings: DemoSettings,
    performer: str | Sequence[Note] | None = None,
    *,
    responder: Responder | None = None,
    config: TokenizerConfig | None = None,
    log_path: str | Path | None = None,
) -> SessionRecording:
    """Run a whole session headlessly on a simulated clock.

    Drives ``responder`` (the baseline when none is given) against a scripted
    performer with a :class:`~accompanist.engine.clock.SimulatedClock`, so the
    performance is scheduled instantly and deterministically with no real ports
    and no network. When ``log_path`` is given, the per-tick timeline (heard,
    done and frame) is written there; with no path, nothing is logged and the run
    is unchanged.
    """
    config = config or TokenizerConfig()
    responder = responder or make_baseline_responder(settings)
    performer_notes = _resolve_performer(performer, settings, config)

    clock = SimulatedClock(config.steps_per_beat, bpm=settings.bpm)
    scheduler = Scheduler(
        config=config,
        clock=clock,
        response_latency_ticks=settings.response_latency_ticks,
    )
    num_ticks = settings.num_bars * config.steps_per_bar
    conductor = _make_conductor(clock, config, settings)
    timeline: TimelineLog | None = None
    if log_path is not None:
        timeline = open_timeline(log_path, meta=_timeline_meta(settings, config))
    try:
        result = scheduler.run(
            performer_notes,
            responder,
            num_ticks=num_ticks,
            conductor=conductor,
            timeline=timeline,
        )
    finally:
        if timeline is not None:
            timeline.close()

    offset = float(settings.count_in_bars * config.beats_per_bar)
    return SessionRecording(
        settings=settings,
        config=config,
        count_in=count_in_clicks(settings, config),
        performer=_shift(performer_notes, offset),
        accompaniment=_shift(result.to_notes(), offset),
    )


def _parse_note_bytes(data: list[int]) -> tuple[str, int, int] | None:
    """Decode a MIDI byte message into ``(kind, pitch, velocity)``, or None."""
    if len(data) < 3:
        return None
    status, pitch, velocity = data[0], data[1], data[2]
    kind = status & 0xF0
    if kind == 0x90 and velocity > 0:
        return ("note_on", pitch, velocity)
    if kind == 0x80 or (kind == 0x90 and velocity == 0):
        return ("note_off", pitch, 0)
    return None


def run_live_session(
    settings: DemoSettings,
    *,
    responder: Responder | None = None,
    config: TokenizerConfig | None = None,
    ports: LivePorts | None = None,
    log_path: str | Path | None = None,
) -> SessionRecording:
    """Run a live duet through virtual ports, recording both parts.

    Requires ``LIVE_MIDI=1``. Opens its own virtual ports when ``ports`` is not
    given, using only the ports :mod:`accompanist.engine.live` creates; it never
    opens or sends to the hardware devices attached to the machine. The count-in
    is played first, then the duet runs for ``num_bars`` bars in real time. When
    ``log_path`` is given, the per-tick timeline is written there alongside the
    recording.
    """
    require_live()
    config = config or TokenizerConfig()
    responder = responder or make_baseline_responder(settings)
    spb = config.steps_per_beat
    beats_per_bar = config.beats_per_bar

    clock = RealTimeClock(spb, bpm=settings.bpm)
    conductor = _make_conductor(clock, config, settings)
    timeline: TimelineLog | None = None
    if log_path is not None:
        timeline = open_timeline(log_path, meta=_timeline_meta(settings, config))
    owns_ports = ports is None
    ports = ports or LivePorts()
    if owns_ports:
        ports.open()

    count_in = count_in_clicks(settings, config)
    count_in_ticks = settings.count_in_bars * config.steps_per_bar
    offset_beats = float(settings.count_in_bars * beats_per_bar)

    responder.reset()
    history: list[PerformerEvent] = []
    active: dict[int, int] = {}
    performer_open: dict[int, tuple[float, int]] = {}
    performer_notes: list[Note] = []
    accompaniment: list[Note] = []
    pending: list[tuple[int, int, float, int]] = []  # off_tick, pitch, start_beat, vel

    clock.start()
    try:
        _play_count_in_live(ports, clock, count_in, spb)
        num_ticks = settings.num_bars * config.steps_per_bar
        for i in range(num_ticks):
            abs_tick = count_in_ticks + i
            clock.wait_until(abs_tick)
            beat = offset_beats + i / spb
            heard_now: list[PerformerEvent] = []
            for data, _delta in ports.poll():
                parsed = _parse_note_bytes(data)
                if parsed is None:
                    continue
                kind, pitch, velocity = parsed
                if kind == "note_on":
                    event = PerformerEvent("note_on", i, pitch, velocity)
                    history.append(event)
                    heard_now.append(event)
                    active[pitch] = i
                    performer_open[pitch] = (beat, velocity)
                else:
                    event = PerformerEvent("note_off", i, pitch)
                    history.append(event)
                    heard_now.append(event)
                    active.pop(pitch, None)
                    started = performer_open.pop(pitch, None)
                    if started is not None:
                        start_beat, vel = started
                        end = max(beat, start_beat + 1.0 / spb)
                        performer_notes.append(Note(pitch, vel, start_beat, end))
            due = [p for p in pending if p[0] == abs_tick]
            pending = [p for p in pending if p[0] != abs_tick]
            for off_tick, pitch, start_beat, vel in due:
                ports.send([0x80, pitch, 0])
                accompaniment.append(
                    Note(pitch, vel, start_beat, off_tick / spb)
                )
            context = ResponderContext(
                tick=i,
                config=config,
                history=history,
                active_pitches=frozenset(active),
            )
            emitted_now: list[EmittedNote] = []
            for out_note in responder.respond(context) or []:
                pitch = _clamp_pitch(out_note.pitch, config)
                velocity = max(1, min(127, out_note.velocity))
                duration = max(1, out_note.duration_ticks)
                ports.send([0x90, pitch, velocity])
                pending.append((abs_tick + duration, pitch, beat, velocity))
                if timeline is not None:
                    emitted_now.append(
                        EmittedNote(pitch, velocity, duration, abs_tick)
                    )
            if timeline is not None:
                timeline.record(
                    tick=i,
                    heard=heard_now,
                    done=emitted_now,
                    frame=conductor.frame_at(i),
                )
    finally:
        flush_tick = count_in_ticks + num_ticks
        for off_tick, pitch, start_beat, vel in pending:
            ports.send([0x80, pitch, 0])
            end = max(off_tick, flush_tick) / spb
            accompaniment.append(Note(pitch, vel, start_beat, end))
        for pitch, (start_beat, vel) in performer_open.items():
            performer_notes.append(Note(pitch, vel, start_beat, flush_tick / spb))
        if timeline is not None:
            timeline.close()
        if owns_ports:
            ports.close()

    performer_notes.sort(key=lambda n: (n.start, n.pitch))
    accompaniment.sort(key=lambda n: (n.start, n.pitch))
    return SessionRecording(
        settings=settings,
        config=config,
        count_in=count_in,
        performer=performer_notes,
        accompaniment=accompaniment,
    )


def _play_count_in_live(
    ports: LivePorts, clock: RealTimeClock, clicks: Sequence[Note], spb: int
) -> None:
    """Sound the count-in clicks in real time before the duet starts."""
    for click in clicks:
        on_tick = round(click.start * spb)
        off_tick = max(on_tick + 1, round(click.end * spb))
        clock.wait_until(on_tick)
        ports.send([0x90, click.pitch, click.velocity])
        clock.wait_until(off_tick)
        ports.send([0x80, click.pitch, 0])


def run_session(
    settings: DemoSettings,
    *,
    performer: str | Sequence[Note] | None = None,
    responder: Responder | None = None,
    config: TokenizerConfig | None = None,
    log_path: str | Path | None = None,
    ports: LivePorts | None = None,
) -> SessionRecording:
    """Run one session, live when ``LIVE_MIDI=1`` and no performer is scripted.

    A scripted ``performer`` always forces the offline path, so tests and the
    gate stay headless even if ``LIVE_MIDI`` leaks into the environment. On the
    live path ``ports`` selects which MIDI ports to use; when omitted the engine
    opens its own virtual ports. When ``log_path`` is given, the per-tick timeline
    is written there.
    """
    if performer is None and live_enabled():
        return run_live_session(
            settings,
            responder=responder,
            config=config,
            log_path=log_path,
            ports=ports,
        )
    return run_offline(
        settings, performer, responder=responder, config=config, log_path=log_path
    )


def _notes_track(name: str, notes: Sequence[Note], ppq: int) -> mido.MidiTrack:
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=name, time=0))
    events: list[tuple[int, int, int, int]] = []  # tick, is_off, pitch, velocity
    for n in notes:
        start_tick = round(n.start * ppq)
        end_tick = max(start_tick + 1, round(n.end * ppq))
        events.append((start_tick, 0, n.pitch, max(1, min(127, n.velocity))))
        events.append((end_tick, 1, n.pitch, 0))
    # Release before onset at a shared tick so a note ending exactly as a
    # same-pitch note begins is not cut short.
    events.sort(key=lambda e: (e[0], 0 if e[1] else 1))
    prev = 0
    for tick, is_off, pitch, velocity in events:
        delta = tick - prev
        prev = tick
        if is_off:
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=delta))
        else:
            track.append(
                mido.Message("note_on", note=pitch, velocity=velocity, time=delta)
            )
    return track


def _settings_marker(settings: DemoSettings) -> str:
    return (
        f"key={key_display_name(settings.key)} "
        f"bpm={settings.bpm} swing={settings.swing} voice={settings.voice}"
    )


def _sidecar_dict(recording: SessionRecording) -> dict[str, object]:
    s = recording.settings
    c = recording.config
    return {
        "key": {
            "name": key_display_name(s.key),
            "tonic": s.key.tonic,
            "mode": s.key.mode,
        },
        "bpm": s.bpm,
        "swing": s.swing,
        "voice": s.voice,
        "num_bars": s.num_bars,
        "count_in_bars": s.count_in_bars,
        "beats_per_bar": c.beats_per_bar,
        "steps_per_beat": c.steps_per_beat,
    }


def write_recording(
    recording: SessionRecording,
    midi_path: str | Path,
    *,
    sidecar_path: str | Path | None = None,
) -> Path:
    """Write the recording as a multitrack MIDI file plus a JSON sidecar.

    The MIDI file is type 1, with a conductor track carrying the tempo, time
    signature and a key/feel marker, then separate ``performer`` and
    ``accompaniment`` tracks (and a ``count-in`` track). The sidecar, written
    next to the MIDI file with a ``.json`` suffix unless ``sidecar_path`` is
    given, records the key, tempo and feel in full. Returns the MIDI path.
    """
    midi_path = Path(midi_path)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    config = recording.config
    ppq = config.ticks_per_beat

    midi = mido.MidiFile(type=1, ticks_per_beat=ppq)
    conductor = mido.MidiTrack()
    midi.tracks.append(conductor)
    conductor.append(mido.MetaMessage("track_name", name="conductor", time=0))
    conductor.append(
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(recording.settings.bpm))
    )
    conductor.append(
        mido.MetaMessage(
            "time_signature", numerator=config.beats_per_bar, denominator=4, time=0
        )
    )
    conductor.append(
        mido.MetaMessage("marker", text=_settings_marker(recording.settings), time=0)
    )

    midi.tracks.append(_notes_track("count-in", recording.count_in, ppq))
    midi.tracks.append(_notes_track("performer", recording.performer, ppq))
    midi.tracks.append(_notes_track("accompaniment", recording.accompaniment, ppq))
    midi.save(str(midi_path))

    sidecar = Path(sidecar_path) if sidecar_path else midi_path.with_suffix(".json")
    sidecar.write_text(json.dumps(_sidecar_dict(recording), indent=2) + "\n")
    return midi_path
