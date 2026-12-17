"""The rule-based baseline accompanist (M1 DEL4).

The baseline is a metronomic :class:`~accompanist.engine.responder.Responder`:
given a key before it starts, it plays one monophonic voice, a bass line by
default, from the key's scale. It ignores the performer's pitches and lays its
line on the tokenizer grid, so it is the simplest accompanist the DEL3 scheduler
can drive end to end.

Line and swing
--------------
Within each beat the voice plays a note on the downbeat and one on the off-beat.
Downbeats arpeggiate the tonic triad across the bar (root, third, fifth, third),
and each off-beat is the next scale tone above its downbeat, a passing note. Both
are drawn from the key's scale, so every note is in key.

Swing delays the off-beat. On a grid of ``steps_per_beat`` ticks per beat the
straight off-beat sits at ``steps_per_beat // 2``; a swing amount in ``[0, 1]``
pushes it later by whole ticks, up to just before the next downbeat, so the note
still lands on an exact grid tick. The scheduler places output on tick boundaries
only, so swing here is this integer off-beat delay rather than a sub-tick offset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from accompanist.engine.clock import SimulatedClock
from accompanist.engine.responder import ResponderContext
from accompanist.engine.scheduler import Scheduler, SchedulerResult
from accompanist.tokenizer import TokenizerConfig

from .engine.events import OutNote

__all__ = [
    "SCALES",
    "Key",
    "RuleBasedAccompanist",
    "run_baseline",
]

# Semitone offsets for the note letters, before any accidental.
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Scale degrees as semitone offsets from the tonic.
SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
}

# Default bass register, roughly C2..C4, well inside the tokenizer pitch range.
_DEFAULT_LOW = 36
_DEFAULT_HIGH = 60


def _note_name_to_pc(name: str) -> int:
    name = name.strip()
    if not name or name[0].upper() not in _LETTER_PC:
        raise ValueError(f"unrecognised note name: {name!r}")
    pc = _LETTER_PC[name[0].upper()]
    for accidental in name[1:]:
        if accidental in ("#", "+"):
            pc += 1
        elif accidental in ("b", "-"):
            pc -= 1
        else:
            raise ValueError(f"unrecognised accidental in note name: {name!r}")
    return pc % 12


@dataclass(frozen=True)
class Key:
    """A tonal centre: a tonic pitch class and a scale/mode name."""

    tonic: int
    mode: str = "major"

    def __post_init__(self) -> None:
        if not 0 <= self.tonic <= 11:
            raise ValueError("tonic must be a pitch class in 0..11")
        if self.mode not in SCALES:
            raise ValueError(f"unknown mode {self.mode!r}; known: {sorted(SCALES)}")

    @classmethod
    def parse(cls, text: str) -> Key:
        """Parse ``C major``, ``Eb minor`` or just ``G`` (defaults to major)."""
        parts = text.strip().split()
        if not parts:
            raise ValueError("empty key")
        tonic = _note_name_to_pc(parts[0])
        mode = parts[1].lower() if len(parts) > 1 else "major"
        return cls(tonic, mode)

    @property
    def intervals(self) -> tuple[int, ...]:
        return SCALES[self.mode]

    def pitch_classes(self) -> frozenset[int]:
        return frozenset((self.tonic + d) % 12 for d in self.intervals)

    def scale_pitches(self, low: int, high: int) -> list[int]:
        """Every in-key MIDI pitch in ``[low, high]``, ascending."""
        pcs = self.pitch_classes()
        return [p for p in range(low, high + 1) if p % 12 in pcs]

    def degree_pitch(self, degree: int, low: int, high: int) -> int:
        """The pitch of scale ``degree`` (0 = tonic) in the lowest in-key octave."""
        pc = (self.tonic + self.intervals[degree % len(self.intervals)]) % 12
        pitch = low + ((pc - low) % 12)
        if pitch > high:
            pitch -= 12
        return pitch


# Scale-degree indices the downbeats arpeggiate across a bar: root, third,
# fifth, third. Reused and wrapped for bars longer than four beats.
_DOWNBEAT_DEGREES = (0, 2, 4, 2)


@dataclass
class RuleBasedAccompanist:
    """A metronomic rule-based responder that plays one in-key voice.

    ``key`` fixes the scale. ``swing`` in ``[0, 1]`` delays each off-beat note in
    whole grid ticks. ``low``/``high`` bound the register the line is drawn from.
    """

    key: Key
    swing: float = 0.5
    low: int = _DEFAULT_LOW
    high: int = _DEFAULT_HIGH
    downbeat_velocity: int = 92
    offbeat_velocity: int = 70
    _scale_pitches: list[int] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.swing <= 1.0:
            raise ValueError("swing must be in [0, 1]")
        if self.low > self.high:
            raise ValueError("low must be <= high")
        self._scale_pitches = self.key.scale_pitches(self.low, self.high)
        if not self._scale_pitches:
            raise ValueError("no in-key pitches in the chosen register")

    def reset(self) -> None:
        return None

    def _offbeat_tick(self, steps_per_beat: int) -> int:
        """The grid tick within the beat where the swung off-beat lands."""
        straight = steps_per_beat // 2
        max_extra = steps_per_beat - 1 - straight
        return straight + round(self.swing * max_extra)

    def _passing_pitch(self, downbeat_pitch: int) -> int:
        """The scale tone one step above ``downbeat_pitch``."""
        pitches = self._scale_pitches
        idx = pitches.index(downbeat_pitch)
        return pitches[min(idx + 1, len(pitches) - 1)]

    def respond(self, context: ResponderContext) -> list[OutNote]:
        spb = context.steps_per_beat
        if spb < 2:
            # Too coarse to carry an off-beat; play the downbeat only.
            if context.tick % spb == 0:
                return [self._downbeat_note(context)]
            return []
        pos = context.tick % spb
        if pos == 0:
            return [self._downbeat_note(context)]
        if pos == self._offbeat_tick(spb):
            return [self._offbeat_note(context)]
        return []

    def _beat_in_bar(self, context: ResponderContext) -> int:
        spb = context.steps_per_beat
        beats_per_bar = context.config.beats_per_bar
        return (context.tick // spb) % beats_per_bar

    def _downbeat_note(self, context: ResponderContext) -> OutNote:
        degree = _DOWNBEAT_DEGREES[self._beat_in_bar(context) % len(_DOWNBEAT_DEGREES)]
        pitch = self.key.degree_pitch(degree, self.low, self.high)
        spb = context.steps_per_beat
        duration = max(1, self._offbeat_tick(spb)) if spb >= 2 else 1
        return OutNote(pitch, self.downbeat_velocity, duration)

    def _offbeat_note(self, context: ResponderContext) -> OutNote:
        degree = _DOWNBEAT_DEGREES[self._beat_in_bar(context) % len(_DOWNBEAT_DEGREES)]
        downbeat_pitch = self.key.degree_pitch(degree, self.low, self.high)
        pitch = self._passing_pitch(downbeat_pitch)
        spb = context.steps_per_beat
        duration = max(1, spb - self._offbeat_tick(spb))
        return OutNote(pitch, self.offbeat_velocity, duration)


def run_baseline(
    key: Key | str,
    num_bars: int = 4,
    config: TokenizerConfig | None = None,
    bpm: float = 120.0,
    swing: float = 0.5,
    **responder_kwargs: object,
) -> SchedulerResult:
    """Run the baseline for ``num_bars`` on a simulated clock and return the output.

    The baseline is metronomic and generates its line directly on grid ticks, so
    it is driven with zero response latency: every note lands on its intended
    grid tick. It takes no performer input beyond the metronome the clock keeps.
    """
    if isinstance(key, str):
        key = Key.parse(key)
    config = config or TokenizerConfig()
    clock = SimulatedClock(config.steps_per_beat, bpm=bpm)
    scheduler = Scheduler(config=config, clock=clock, response_latency_ticks=0)
    responder = RuleBasedAccompanist(key=key, swing=swing, **responder_kwargs)  # type: ignore[arg-type]
    num_ticks = num_bars * config.steps_per_bar
    return scheduler.run([], responder, num_ticks=num_ticks)
