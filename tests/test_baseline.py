"""Tests for the rule-based baseline accompanist.

The baseline is driven through the DEL3 scheduler on a simulated clock with no
performer pitches, only the metronome. The core guarantees checked here are that
its line stays in the chosen key, that every note lands on an exact grid tick
with none dropped, that the voice is monophonic, and that swing pushes the
off-beats to later grid ticks.
"""

import pytest

from accompanist.baseline import Key, RuleBasedAccompanist, run_baseline
from accompanist.engine.clock import SimulatedClock
from accompanist.engine.scheduler import Scheduler
from accompanist.tokenizer import TokenizerConfig

KEYS = ["C major", "A minor", "Eb major", "G dorian", "F# mixolydian"]


def _assert_on_grid(result):
    spb = result.config.steps_per_beat
    for msg in result.output:
        tick = round(msg.time * spb)
        assert abs(msg.time - tick / spb) < 1e-9, msg


@pytest.mark.parametrize("key_text", KEYS)
@pytest.mark.parametrize("steps_per_beat", [4, 3, 6])
def test_output_is_in_key_and_on_grid(key_text, steps_per_beat):
    key = Key.parse(key_text)
    config = TokenizerConfig(steps_per_beat=steps_per_beat)
    result = run_baseline(key, num_bars=4, config=config)

    assert result.output, "baseline should produce notes"
    _assert_on_grid(result)

    allowed = key.pitch_classes()
    for tick, pitch in result.onset_ticks():
        assert pitch % 12 in allowed, f"pitch {pitch} at tick {tick} not in {key_text}"


def test_end_to_end_through_scheduler_with_simulated_clock():
    # Build the scheduler and simulated clock directly, the way the engine drives
    # a responder, rather than through the helper.
    config = TokenizerConfig(steps_per_beat=4)
    clock = SimulatedClock(config.steps_per_beat, bpm=120.0)
    scheduler = Scheduler(config=config, clock=clock, response_latency_ticks=0)
    responder = RuleBasedAccompanist(key=Key.parse("C major"), swing=1.0)

    num_bars = 2
    num_ticks = num_bars * config.steps_per_bar
    result = scheduler.run([], responder, num_ticks=num_ticks)

    _assert_on_grid(result)
    onsets = result.onset_ticks()

    # One downbeat and one off-beat per beat: nothing dropped, nothing spurious.
    beats = num_bars * config.beats_per_bar
    assert len(onsets) == 2 * beats

    ticks = [t for t, _ in onsets]
    # Every onset lands on a distinct tick: the voice is monophonic.
    assert len(ticks) == len(set(ticks))

    # Downbeats land exactly on the beat with zero latency.
    downbeats = {b * config.steps_per_beat for b in range(beats)}
    assert downbeats.issubset(set(ticks))


def test_swing_delays_offbeats():
    config = TokenizerConfig(steps_per_beat=4)

    straight = run_baseline("C major", num_bars=1, config=config, swing=0.0)
    swung = run_baseline("C major", num_bars=1, config=config, swing=1.0)

    spb = config.steps_per_beat
    # Off-beat ticks are those not sitting on a beat boundary.
    straight_off = sorted(t for t, _ in straight.onset_ticks() if t % spb != 0)
    swung_off = sorted(t for t, _ in swung.onset_ticks() if t % spb != 0)

    assert straight_off, "there should be off-beat notes"
    assert len(straight_off) == len(swung_off)
    # Straight off-beats sit at the half-beat; swing pushes each one tick later.
    for s, w in zip(straight_off, swung_off, strict=True):
        assert s % spb == spb // 2
        assert w == s + 1


def test_is_deterministic():
    first = run_baseline("D minor", num_bars=3).output
    second = run_baseline("D minor", num_bars=3).output
    assert first == second


def test_key_parse_defaults_to_major():
    assert Key.parse("G") == Key(tonic=7, mode="major")
    assert Key.parse("Bb minor") == Key(tonic=10, mode="minor")


def test_rejects_bad_swing_and_register():
    with pytest.raises(ValueError):
        RuleBasedAccompanist(key=Key(0), swing=1.5)
    with pytest.raises(ValueError):
        RuleBasedAccompanist(key=Key(0), low=60, high=36)


def test_notes_have_positive_duration():
    result = run_baseline("C major", num_bars=2)
    notes = result.to_notes()
    assert notes
    for n in notes:
        assert n.end > n.start
