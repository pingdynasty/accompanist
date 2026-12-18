"""Per-tick timeline logging for engine runs (the G4 interaction record).

Logs, for each tick of an engine run, what was heard (performer events), what was
done (the accompaniment emitted) and the Conductor frame, as versioned JSON
Lines: a header line naming the format version and the grid, then one object per
tick. Each tick record leaves room for later intent and forecast fields without a
format break, since readers key off ``timeline_version``.

Logging is opt-in. An engine run logs only when handed an open :class:`TimelineLog`
(the demo opens one when given a log path), so headless and simulated runs, and
the gate, write nothing and run unchanged unless asked.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from .conductor import Frame, frame_to_dict
from .events import PerformerEvent

__all__ = [
    "TIMELINE_VERSION",
    "EmittedNote",
    "TimelineLog",
    "open_timeline",
]

TIMELINE_VERSION = 1


@dataclass(frozen=True)
class EmittedNote:
    """One accompaniment note placed by the engine at a tick.

    ``emit_tick`` is the tick the note sounds on (the tick it was decided on plus
    the response latency), so a reader can line "done" up against "heard".
    """

    pitch: int
    velocity: int
    duration_ticks: int
    emit_tick: int


def _performer_dict(event: PerformerEvent) -> dict[str, object]:
    return {
        "kind": event.kind,
        "tick": event.tick,
        "pitch": event.pitch,
        "velocity": event.velocity,
    }


def _emitted_dict(note: EmittedNote) -> dict[str, object]:
    return {
        "pitch": note.pitch,
        "velocity": note.velocity,
        "duration_ticks": note.duration_ticks,
        "emit_tick": note.emit_tick,
    }


class TimelineLog:
    """A versioned JSON Lines sink: a header, then one record per tick.

    Writing the header on construction means even a run that records no tick
    still produces a readable, versioned file. Wrap a stream directly, or use
    :func:`open_timeline` to log to a path.
    """

    def __init__(
        self,
        stream: IO[str],
        *,
        meta: dict[str, object] | None = None,
        version: int = TIMELINE_VERSION,
        owns_stream: bool = False,
    ) -> None:
        self._stream = stream
        self.version = version
        self._owns_stream = owns_stream
        header: dict[str, object] = {"kind": "header", "timeline_version": version}
        if meta:
            header.update(meta)
        self._write(header)

    def record(
        self,
        *,
        tick: int,
        heard: Iterable[PerformerEvent],
        done: Iterable[EmittedNote],
        frame: Frame | None,
    ) -> None:
        """Append one tick's heard events, emitted notes and frame."""
        self._write(
            {
                "kind": "tick",
                "tick": tick,
                "frame": frame_to_dict(frame) if frame is not None else None,
                "heard": [_performer_dict(e) for e in heard],
                "done": [_emitted_dict(n) for n in done],
            }
        )

    def _write(self, obj: dict[str, object]) -> None:
        self._stream.write(json.dumps(obj) + "\n")

    def flush(self) -> None:
        self._stream.flush()

    def close(self) -> None:
        self.flush()
        if self._owns_stream:
            self._stream.close()

    def __enter__(self) -> TimelineLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_timeline(
    path: str | Path,
    *,
    meta: dict[str, object] | None = None,
    version: int = TIMELINE_VERSION,
) -> TimelineLog:
    """Open a timeline log at ``path``, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("w", encoding="utf-8")
    return TimelineLog(stream, meta=meta, version=version, owns_stream=True)
