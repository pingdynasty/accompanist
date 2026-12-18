"""Conductor tests: the M1 stub returns the fixed click and the chosen key.

All of this runs on the simulated clock in virtual time, with no MIDI hardware.
"""

import pytest

from accompanist.engine import (
    Conductor,
    Estimate,
    KeySignature,
    SimulatedClock,
    StaticConductor,
    frame_to_dict,
)
from accompanist.tokenizer import TokenizerConfig


def _conductor(bpm=132.0, tonic=3, mode="minor", steps_per_beat=4, beats_per_bar=4):
    config = TokenizerConfig(
        steps_per_beat=steps_per_beat, beats_per_bar=beats_per_bar
    )
    clock = SimulatedClock(config.steps_per_beat, bpm=bpm)
    return StaticConductor(clock, config, KeySignature(tonic, mode)), config


def test_static_conductor_is_a_conductor():
    conductor, _ = _conductor()
    assert isinstance(conductor, Conductor)


def test_frame_returns_click_tempo_and_chosen_key():
    conductor, _ = _conductor(bpm=132.0, tonic=3, mode="minor")
    frame = conductor.frame_at(0)
    assert frame.tempo.value == pytest.approx(132.0)
    assert frame.key.value == KeySignature(3, "minor")
    # In M1 the click and the chosen key are hard knowledge: full confidence.
    assert frame.tempo.confidence == 1.0
    assert frame.key.confidence == 1.0


def test_frame_has_no_chord_or_form_in_m1():
    conductor, _ = _conductor()
    frame = conductor.frame_at(7)
    assert frame.chord is None
    assert frame.form_position is None


def test_beat_phase_and_bar_position_track_the_grid():
    conductor, config = _conductor(steps_per_beat=4, beats_per_bar=4)
    spb = config.steps_per_beat
    # Over two bars, phase cycles 0, .25, .5, .75 within each beat and the beat
    # index within the bar runs 0..3 and wraps.
    for tick in range(2 * config.steps_per_bar):
        frame = conductor.frame_at(tick)
        assert frame.beat_phase.value == pytest.approx((tick % spb) / spb)
        assert frame.bar_position.value == (tick // spb) % config.beats_per_bar
        assert frame.tick == tick


def test_frame_tracks_a_tempo_change_on_the_clock():
    config = TokenizerConfig()
    clock = SimulatedClock(config.steps_per_beat, bpm=100.0)
    conductor = StaticConductor(clock, config, KeySignature(0, "major"))
    assert conductor.frame_at(0).tempo.value == pytest.approx(100.0)
    clock.bpm = 90.0
    assert conductor.frame_at(1).tempo.value == pytest.approx(90.0)


def test_frame_to_dict_is_json_ready():
    conductor, _ = _conductor(bpm=120.0, tonic=0, mode="major")
    data = frame_to_dict(conductor.frame_at(4))
    assert data["tempo"] == {"value": pytest.approx(120.0), "confidence": 1.0}
    assert data["key"] == {
        "value": {"tonic": 0, "mode": "major"},
        "confidence": 1.0,
    }
    assert data["chord"] is None
    assert data["form_position"] is None
    assert data["bar_position"]["value"] == 1


def test_estimate_confidence_is_bounded():
    with pytest.raises(ValueError):
        Estimate(1.0, confidence=1.5)


def test_key_signature_rejects_out_of_range_tonic():
    with pytest.raises(ValueError):
        KeySignature(12, "major")
