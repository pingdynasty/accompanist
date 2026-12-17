"""Unit tests for the model-free evaluation metrics on small in-repo material.

Onsets are built by encoding notes with the real tokenizer and extracting them
with ``iter_onsets``, so these tests also cover the token-to-onset path the
metrics depend on.
"""

import pytest

from accompanist.eval.metrics import (
    chord_tone_rate,
    constant_chart,
    groove_statistics,
    in_key_rate,
    model_free_metrics,
)
from accompanist.eval.sequences import iter_onsets
from accompanist.eval.theory import (
    Key,
    chord_pitch_classes,
)
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig


def _onsets(notes, config=None):
    config = config or TokenizerConfig()
    tokenizer = Tokenizer(config)
    tokens = tokenizer.encode(list(notes))
    return list(iter_onsets(tokens, config)), config


def test_in_key_rate_counts_pitch_classes():
    # C, C#, E, F# in C major: C and E are in key, C# and F# are not.
    notes = [
        Note(60, 80, 0.0, 0.5),
        Note(61, 80, 1.0, 1.5),
        Note(64, 80, 2.0, 2.5),
        Note(66, 80, 3.0, 3.5),
    ]
    onsets, _ = _onsets(notes)
    result = in_key_rate(onsets, Key(0, "major"))
    assert result.value == pytest.approx(0.5)
    assert result.details["total"] == 4
    assert result.details["in_key"] == 2


def test_in_key_rate_no_notes_not_applicable():
    result = in_key_rate([], Key(0, "major"))
    assert result.value is None
    assert result.applicable is False


def test_chord_tone_rate_against_constant_chord():
    # C major triad is {C, E, G}. Of C, E, G, D, three are chord tones.
    notes = [
        Note(60, 80, 0.0, 0.5),
        Note(64, 80, 1.0, 1.5),
        Note(67, 80, 2.0, 2.5),
        Note(62, 80, 3.0, 3.5),
    ]
    onsets, _ = _onsets(notes)
    chart = constant_chart(chord_pitch_classes("C"))
    result = chord_tone_rate(onsets, chart)
    assert result.value == pytest.approx(0.75)
    assert result.details["judged"] == 4


def test_chord_tone_rate_no_chart_not_applicable():
    onsets, _ = _onsets([Note(60, 80, 0.0, 0.5)])
    assert chord_tone_rate(onsets, None).applicable is False


def test_groove_density_and_offbeat_fraction():
    # Two bars, one onset on each beat and each half-beat: 16 onsets, 8 per bar,
    # half of them off the beat.
    config = TokenizerConfig(steps_per_beat=4, num_voices=1)
    notes = []
    for beat in range(8):
        notes.append(Note(60, 80, beat * 1.0, beat * 1.0 + 0.4))
        notes.append(Note(60, 80, beat * 1.0 + 0.5, beat * 1.0 + 0.9))
    onsets, config = _onsets(notes, config)
    groove = groove_statistics(onsets, config)
    assert groove["note_density"].value == pytest.approx(8.0)
    assert groove["offbeat_fraction"].value == pytest.approx(0.5)


def test_swing_ratio_straight_is_one():
    config = TokenizerConfig(steps_per_beat=4, num_voices=1)
    notes = [Note(60, 80, t * 0.5, t * 0.5 + 0.4) for t in range(5)]
    onsets, config = _onsets(notes, config)
    groove = groove_statistics(onsets, config)
    assert groove["swing_ratio"].value == pytest.approx(1.0, abs=1e-6)


def test_swing_ratio_above_one_when_offbeat_delayed():
    # An off-beat onset pushed late (towards the triplet) lifts the swing ratio.
    config = TokenizerConfig(steps_per_beat=4, num_voices=1, microtiming_bins=8)
    notes = [
        Note(60, 80, 0.0, 0.3),
        Note(60, 80, 0.58, 0.9),
        Note(60, 80, 1.0, 1.3),
    ]
    onsets, config = _onsets(notes, config)
    groove = groove_statistics(onsets, config)
    assert groove["swing_ratio"].value > 1.2


def test_groove_empty_not_applicable():
    groove = groove_statistics([], TokenizerConfig())
    assert groove["swing_ratio"].value is None
    assert groove["note_density"].applicable is False


def test_model_free_metrics_bundle():
    notes = [Note(60, 80, 0.0, 0.5), Note(64, 80, 1.0, 1.5)]
    onsets, config = _onsets(notes)
    chart = constant_chart(chord_pitch_classes("C"))
    results = model_free_metrics(onsets, config, key=Key(0, "major"), chart=chart)
    assert "in_key_rate" in results
    assert "chord_tone_rate" in results
    assert "swing_ratio" in results
    # No key given means the in-key metric is simply absent, not an error.
    without_key = model_free_metrics(onsets, config, key=None, chart=None)
    assert "in_key_rate" not in without_key
    assert without_key["chord_tone_rate"].applicable is False
