"""Timeline-logging tests: per-tick heard/done/frame, versioned, opt-in.

The scheduler is driven on the simulated clock with a stub conductor and
responder, so the whole run is deterministic and needs no MIDI hardware. The
tests check the log's versioned format and, crucially, that turning logging off
leaves the output notes and timing byte-for-byte unchanged.
"""

import io
import json

from accompanist.engine import (
    EchoResponder,
    KeySignature,
    Scheduler,
    SimulatedClock,
    StaticConductor,
    TimelineLog,
    open_timeline,
)
from accompanist.engine.timeline import TIMELINE_VERSION
from accompanist.tokenizer import Note, TokenizerConfig


def _notes():
    # Onsets at ticks 0, 4, 8 (steps_per_beat=4), each a quarter-note long.
    return [
        Note(60, 90, 0.0, 0.25),
        Note(62, 90, 1.0, 1.25),
        Note(64, 90, 2.0, 2.25),
    ]


def _run_with_log(stream, *, num_ticks=12, latency=1):
    config = TokenizerConfig(steps_per_beat=4, beats_per_bar=4)
    clock = SimulatedClock(config.steps_per_beat, bpm=120.0)
    scheduler = Scheduler(config=config, clock=clock, response_latency_ticks=latency)
    conductor = StaticConductor(clock, config, KeySignature(0, "major"))
    log = TimelineLog(stream, meta={"steps_per_beat": 4, "beats_per_bar": 4})
    result = scheduler.run(
        _notes(),
        EchoResponder(transpose=-12),
        num_ticks=num_ticks,
        conductor=conductor,
        timeline=log,
    )
    log.close()
    return result


def _parse(stream):
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    header, records = lines[0], lines[1:]
    return header, records


def test_header_is_versioned_and_carries_the_grid():
    stream = io.StringIO()
    _run_with_log(stream)
    header, _ = _parse(stream)
    assert header["kind"] == "header"
    assert header["timeline_version"] == TIMELINE_VERSION
    assert header["steps_per_beat"] == 4
    assert header["beats_per_bar"] == 4


def test_one_record_per_tick_with_frame():
    stream = io.StringIO()
    num_ticks = 12
    _run_with_log(stream, num_ticks=num_ticks)
    _, records = _parse(stream)
    assert len(records) == num_ticks
    for i, rec in enumerate(records):
        assert rec["kind"] == "tick"
        assert rec["tick"] == i
        frame = rec["frame"]
        assert frame["tempo"] == {"value": 120.0, "confidence": 1.0}
        assert frame["key"]["value"] == {"tonic": 0, "mode": "major"}
        assert frame["beat_phase"]["value"] == (i % 4) / 4


def test_heard_records_performer_events_per_tick():
    stream = io.StringIO()
    _run_with_log(stream)
    _, records = _parse(stream)
    heard = {rec["tick"]: rec["heard"] for rec in records}
    # Onsets land at ticks 0, 4, 8; offsets (quarter-note) at 1, 5, 9.
    assert [e["kind"] for e in heard[0]] == ["note_on"]
    assert heard[0][0]["pitch"] == 60
    assert [e["kind"] for e in heard[1]] == ["note_off"]
    assert heard[4][0]["pitch"] == 62 and heard[4][0]["kind"] == "note_on"
    # Ticks with no performer event carry an empty heard list.
    assert heard[3] == []


def test_done_records_emitted_notes_with_emit_tick():
    stream = io.StringIO()
    _run_with_log(stream, latency=1)
    _, records = _parse(stream)
    done = {rec["tick"]: rec["done"] for rec in records}
    # The echo at tick 0 (pitch 60 -> 48) is decided at tick 0 and sounds at 1.
    assert done[0] == [
        {"pitch": 48, "velocity": 90, "duration_ticks": 1, "emit_tick": 1}
    ]
    assert done[4][0]["pitch"] == 50 and done[4][0]["emit_tick"] == 5
    # A tick the responder stays silent on logs no emitted note.
    assert done[3] == []


def test_logging_off_leaves_output_and_timing_unchanged():
    config = TokenizerConfig(steps_per_beat=4, beats_per_bar=4)

    def run(timeline, conductor):
        clock = SimulatedClock(config.steps_per_beat, bpm=120.0)
        scheduler = Scheduler(config=config, clock=clock, response_latency_ticks=1)
        result = scheduler.run(
            _notes(),
            EchoResponder(transpose=-12),
            num_ticks=12,
            conductor=conductor,
            timeline=timeline,
        )
        return result, clock.now_seconds()

    stream = io.StringIO()
    clock = SimulatedClock(config.steps_per_beat, bpm=120.0)
    log = TimelineLog(stream)
    conductor = StaticConductor(clock, config, KeySignature(0, "major"))

    with_log, with_time = run(log, conductor)
    log.close()
    without_log, without_time = run(None, None)

    assert with_log.output == without_log.output
    assert with_log.num_ticks == without_log.num_ticks
    assert with_time == without_time


def test_open_timeline_writes_header_even_with_no_ticks(tmp_path):
    path = tmp_path / "nested" / "run.timeline.jsonl"
    with open_timeline(path, meta={"steps_per_beat": 4}):
        pass  # record nothing
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    header = json.loads(lines[0])
    assert header["timeline_version"] == TIMELINE_VERSION
    assert header["steps_per_beat"] == 4


def test_scheduler_without_timeline_does_not_log():
    # A conductor given but no timeline: nothing is written and the run works.
    config = TokenizerConfig(steps_per_beat=4)
    clock = SimulatedClock(config.steps_per_beat, bpm=120.0)
    conductor = StaticConductor(clock, config, KeySignature(0, "major"))
    scheduler = Scheduler(config=config, clock=clock, response_latency_ticks=1)
    result = scheduler.run(
        _notes(), EchoResponder(transpose=-12), num_ticks=12, conductor=conductor
    )
    assert result.onset_ticks()
