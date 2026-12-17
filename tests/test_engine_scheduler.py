"""Scheduler tests: output lands on the grid and nothing is dropped.

The core guarantee is checked against several scripted performer inputs: every
output note is emitted at an exact tick boundary, and the set of output onsets
matches what the stub responder should produce, so none is missed or spurious.
All of this runs on the simulated clock in virtual time.
"""

import pytest

from accompanist.engine import (
    EchoResponder,
    MidiMessage,
    PulseResponder,
    Scheduler,
    SilentResponder,
    SimulatedClock,
)
from accompanist.engine.performers import PERFORMERS
from accompanist.tokenizer import Note, TokenizerConfig

GRID_CASES = [
    "held_note",
    "scale",
    "arpeggio",
    "out_of_key",
    "sparse_to_dense",
    "busy_solo",
    "laying_out",
    "open_phrase",
]


def _performer_onset_ticks(notes, spb):
    """The ticks at which the performer has an onset, as the scheduler sees them."""
    return sorted(round(n.start * spb) for n in notes)


@pytest.mark.parametrize("name", GRID_CASES)
@pytest.mark.parametrize("steps_per_beat", [4, 3])
def test_echo_output_lands_on_ticks_and_none_dropped(name, steps_per_beat):
    config = TokenizerConfig(steps_per_beat=steps_per_beat)
    notes = PERFORMERS[name](config)
    scheduler = Scheduler(config=config, response_latency_ticks=1)
    responder = EchoResponder(transpose=-12, duration_ticks=2)

    result = scheduler.run(notes, responder)
    spb = config.steps_per_beat

    # Every output event sits exactly on a tick boundary.
    for msg in result.output:
        tick = round(msg.time * spb)
        assert abs(msg.time - tick / spb) < 1e-9

    # Each performer onset produces exactly one echoed note one tick later, at the
    # transposed pitch: none dropped, none added, each on its intended tick.
    expected = sorted(
        (tick + 1, max(config.min_pitch, min(config.max_pitch, pitch - 12)))
        for n in notes
        for tick, pitch in [(round(n.start * spb), n.pitch)]
    )
    assert result.onset_ticks() == expected


def test_silence_input_echo_produces_nothing():
    config = TokenizerConfig()
    notes = PERFORMERS["silence"](config)
    result = Scheduler(config=config).run(notes, EchoResponder())
    assert result.output == []
    assert result.onset_ticks() == []


def test_silent_responder_never_plays():
    config = TokenizerConfig()
    notes = PERFORMERS["busy_solo"](config)
    result = Scheduler(config=config).run(notes, SilentResponder())
    assert result.onset_ticks() == []


def test_pulse_responder_lands_on_expected_ticks():
    # With no performer input, a pulse every 4 ticks emitted one tick late lands
    # at ticks 1, 5, 9, ... for the whole run.
    config = TokenizerConfig(steps_per_beat=4)
    scheduler = Scheduler(config=config, response_latency_ticks=1)
    responder = PulseResponder(pitch=36, period_ticks=4, duration_ticks=1)
    result = scheduler.run([], responder, num_ticks=16)
    expected = sorted((t + 1, 36) for t in range(16) if t % 4 == 0)
    assert result.onset_ticks() == expected


def test_latency_places_output_at_configured_offset():
    config = TokenizerConfig(steps_per_beat=4)
    notes = [Note(60, 90, 1.0, 1.25)]  # onset at tick 4
    for latency in (0, 1, 3):
        scheduler = Scheduler(config=config, response_latency_ticks=latency)
        result = scheduler.run(notes, EchoResponder(transpose=0), num_ticks=12)
        assert result.onset_ticks() == [(4 + latency, 60)]


def test_run_is_deterministic():
    config = TokenizerConfig()
    notes = PERFORMERS["sparse_to_dense"](config)
    first = Scheduler(config=config).run(notes, EchoResponder()).output
    second = Scheduler(config=config).run(notes, EchoResponder()).output
    assert first == second


def test_simulated_clock_advances_without_real_time():
    config = TokenizerConfig(steps_per_beat=4)
    clock = SimulatedClock(config.steps_per_beat, bpm=120.0)
    scheduler = Scheduler(config=config, clock=clock)
    scheduler.run(PERFORMERS["busy_solo"](config), EchoResponder(), num_ticks=32)
    # 32 ticks at 120 BPM is four seconds of music, reached in virtual time with
    # no sleeping; the clock stops at the start of the last tick processed.
    assert clock.now_seconds() == pytest.approx(31 * clock.seconds_per_tick)


def test_accepts_midi_message_stream_directly():
    config = TokenizerConfig(steps_per_beat=4)
    messages = [
        MidiMessage("note_on", 60, 100, 0.0),
        MidiMessage("note_off", 60, 0, 0.25),
        MidiMessage("note_on", 67, 100, 0.5),
        MidiMessage("note_off", 67, 0, 0.75),
    ]
    result = Scheduler(config=config).run(messages, EchoResponder(transpose=-12))
    assert result.onset_ticks() == [(1, 48), (3, 55)]


def test_output_round_trips_to_notes():
    config = TokenizerConfig(steps_per_beat=4)
    notes = PERFORMERS["scale"](config)
    result = Scheduler(config=config).run(notes, EchoResponder(duration_ticks=2))
    out_notes = result.to_notes()
    assert out_notes, "echo should produce notes"
    for n in out_notes:
        assert n.end > n.start


def test_clock_grid_mismatch_rejected():
    config = TokenizerConfig(steps_per_beat=4)
    clock = SimulatedClock(steps_per_beat=3)
    with pytest.raises(ValueError):
        Scheduler(config=config, clock=clock)


def test_reads_recorded_midi_file(tmp_path):
    from accompanist.tokenizer import Tokenizer

    config = TokenizerConfig(steps_per_beat=4)
    tk = Tokenizer(config)
    path = tmp_path / "perf.mid"
    tk.write_midi(PERFORMERS["arpeggio"](config), path)

    result = Scheduler(config=config).run(str(path), EchoResponder(transpose=-12))
    assert result.onset_ticks(), "scheduler should respond to recorded MIDI"
    for msg in result.output:
        tick = round(msg.time * config.steps_per_beat)
        assert abs(msg.time - tick / config.steps_per_beat) < 1e-9
