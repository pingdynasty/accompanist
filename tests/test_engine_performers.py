"""Tests for the scripted performer inputs.

Each generator is checked for the musical property that names it (in key, out of
key, dense, a gap, and so on), and the whole set is checked to be grid-valid: in
range, with positive durations, and tokenizable without error.
"""

import pytest

from accompanist.engine.performers import (
    MAJOR_SCALE_INTERVALS,
    PERFORMERS,
)
from accompanist.tokenizer import Tokenizer, TokenizerConfig

ROOT = 60
IN_KEY = set(MAJOR_SCALE_INTERVALS)


def _pitch_class(pitch, root=ROOT):
    return (pitch - root) % 12


def test_registry_lists_every_scripted_input():
    assert set(PERFORMERS) == {
        "silence",
        "held_note",
        "scale",
        "arpeggio",
        "out_of_key",
        "sparse_to_dense",
        "busy_solo",
        "laying_out",
        "open_phrase",
    }


@pytest.mark.parametrize("name", list(PERFORMERS))
@pytest.mark.parametrize("steps_per_beat", [4, 3])
def test_all_inputs_are_grid_valid_and_tokenizable(name, steps_per_beat):
    config = TokenizerConfig(steps_per_beat=steps_per_beat)
    notes = PERFORMERS[name](config)
    for n in notes:
        assert config.min_pitch <= n.pitch <= config.max_pitch
        assert n.end > n.start
        assert 1 <= n.velocity <= 127
    # The tokenizer accepts them (so they feed the scheduler and evaluation).
    tokens = Tokenizer(config).encode(notes)
    assert isinstance(tokens, list)


def test_silence_has_no_notes():
    assert PERFORMERS["silence"](TokenizerConfig()) == []


def test_held_note_is_one_sustained_note():
    config = TokenizerConfig()
    notes = PERFORMERS["held_note"](config, bars=2)
    assert len(notes) == 1
    assert notes[0].start == 0.0
    assert notes[0].end == 2 * config.beats_per_bar


def test_scale_is_ascending_and_in_key():
    notes = PERFORMERS["scale"](TokenizerConfig())
    pitches = [n.pitch for n in notes]
    assert pitches == sorted(pitches)
    assert len(set(pitches)) == len(pitches)  # strictly ascending
    assert all(_pitch_class(p) in IN_KEY for p in pitches)


def test_arpeggio_is_triad_tones_in_key():
    notes = PERFORMERS["arpeggio"](TokenizerConfig())
    classes = {_pitch_class(n.pitch) for n in notes}
    assert classes <= {0, 4, 7}
    assert classes <= IN_KEY


def test_out_of_key_has_no_scale_tones():
    notes = PERFORMERS["out_of_key"](TokenizerConfig())
    assert notes
    assert all(_pitch_class(n.pitch) not in IN_KEY for n in notes)


def test_sparse_to_dense_density_increases_per_bar():
    config = TokenizerConfig()
    notes = PERFORMERS["sparse_to_dense"](config, bars=4)
    per_bar = [0, 0, 0, 0]
    for n in notes:
        per_bar[int(n.start // config.beats_per_bar)] += 1
    assert per_bar == sorted(per_bar)
    assert per_bar[0] < per_bar[-1]
    assert all(per_bar[i] < per_bar[i + 1] for i in range(len(per_bar) - 1))


def test_busy_solo_is_a_full_grid_run():
    config = TokenizerConfig(steps_per_beat=4)
    notes = PERFORMERS["busy_solo"](config, bars=2)
    assert len(notes) == 2 * config.steps_per_bar
    onset_ticks = sorted(round(n.start / config.step_in_beats) for n in notes)
    assert onset_ticks == list(range(len(notes)))


def test_laying_out_has_a_silent_middle_and_returns():
    config = TokenizerConfig()
    notes = PERFORMERS["laying_out"](config, bars=4)
    bpb = config.beats_per_bar
    starts = [n.start for n in notes]
    assert any(s < bpb for s in starts)  # opening
    assert any(s >= (4 - 1) * bpb for s in starts)  # returns at the end
    # Nothing in the middle bars.
    assert not any(bpb <= s < (4 - 1) * bpb for s in starts)


def test_open_phrase_leaves_space_after_a_short_phrase():
    config = TokenizerConfig()
    notes = PERFORMERS["open_phrase"](config, bars=2)
    total = 2 * config.beats_per_bar
    assert notes
    # The phrase sits at the very start; the rest of the span is open.
    assert all(n.start < 1.0 for n in notes)
    assert max(n.end for n in notes) < total / 2
