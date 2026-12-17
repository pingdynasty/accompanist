"""Metronome clock abstraction for the engine.

The scheduler is driven tick by tick by a clock, where a tick is one grid step of
the tokenizer grid (``steps_per_beat`` ticks per beat). The clock converts
between ticks, beats and seconds and paces the loop.

:class:`SimulatedClock` advances in virtual time with no real sleeping, so tests
and headless runs are fast and deterministic. :class:`RealTimeClock` sleeps until
each tick's wall-clock time and is used only on the live path.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

__all__ = ["Clock", "SimulatedClock", "RealTimeClock"]


class Clock(ABC):
    """A metronome running at a fixed tempo on a fixed tick grid."""

    def __init__(self, steps_per_beat: int, bpm: float = 120.0) -> None:
        if steps_per_beat < 1:
            raise ValueError("steps_per_beat must be >= 1")
        if bpm <= 0:
            raise ValueError("bpm must be positive")
        self.steps_per_beat = steps_per_beat
        self.bpm = bpm

    @property
    def seconds_per_beat(self) -> float:
        return 60.0 / self.bpm

    @property
    def seconds_per_tick(self) -> float:
        return self.seconds_per_beat / self.steps_per_beat

    def tick_to_beats(self, tick: int) -> float:
        return tick / self.steps_per_beat

    def beats_to_tick(self, beats: float) -> int:
        return round(beats * self.steps_per_beat)

    def seconds_to_tick(self, seconds: float) -> int:
        return round(seconds / self.seconds_per_tick)

    @abstractmethod
    def wait_until(self, tick: int) -> None:
        """Block until the start of ``tick``; a no-op in virtual time."""

    @abstractmethod
    def now_seconds(self) -> float:
        """Seconds elapsed since the run started."""


class SimulatedClock(Clock):
    """A clock that jumps to each tick instantly, never sleeping."""

    def __init__(self, steps_per_beat: int, bpm: float = 120.0) -> None:
        super().__init__(steps_per_beat, bpm)
        self._tick = 0

    def wait_until(self, tick: int) -> None:
        self._tick = tick

    def now_seconds(self) -> float:
        return self._tick * self.seconds_per_tick

    @property
    def current_tick(self) -> int:
        return self._tick


class RealTimeClock(Clock):
    """A clock that paces the loop against the monotonic wall clock."""

    def __init__(self, steps_per_beat: int, bpm: float = 120.0) -> None:
        super().__init__(steps_per_beat, bpm)
        self._start: float | None = None

    def start(self) -> None:
        self._start = time.monotonic()

    def wait_until(self, tick: int) -> None:
        if self._start is None:
            self.start()
        assert self._start is not None
        target = self._start + tick * self.seconds_per_tick
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def now_seconds(self) -> float:
        if self._start is None:
            return 0.0
        return time.monotonic() - self._start
