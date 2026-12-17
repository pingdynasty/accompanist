"""Tests for the DEL6 responsiveness metric.

The metric is exercised deterministically on CPU with tiny stub accompanists: a
listening one whose density tracks the performer, and a static one that ignores
the performer. No model, GPU, MMA, network or MIDI hardware is involved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from accompanist.eval import (
    BaselineAccompanist,
    StubAccompanist,
    max_reaction_lag_beats,
    reaction_lag,
    responsiveness,
)
from accompanist.eval.responsiveness import (
    RESPONSIVENESS_STIMULI,
    _accompaniment_span,
    _change_point,
    control_performer,
)
from accompanist.eval.scripted import scripted_performances
from accompanist.eval.theory import Key
from accompanist.tokenizer import Note, TokenizerConfig

CONFIG = TokenizerConfig()
KEY = Key(0, "major")


@dataclass
class ListeningAccompanist:
    """A stub that plays one bass note per performer onset, a fixed lag later.

    Its output depends on the performer, so when the performer's activity changes
    the output changes ``lag_beats`` later. It is the positive control for the
    responsiveness metric.
    """

    lag_beats: float = 1.0

    def accompany(self, performer: list[Note], config: TokenizerConfig) -> list[Note]:
        notes: list[Note] = []
        for n in performer:
            start = n.start + self.lag_beats
            notes.append(Note(36, 80, start, start + 0.5, 0))
        return notes


@dataclass
class DeafAccompanist:
    """A stub that plays a fixed bass line regardless of the performer.

    Its output is a function of the span only, not the performer's content, so it
    never diverges between the actual run and the control: it does not respond.
    """

    def accompany(self, performer: list[Note], config: TokenizerConfig) -> list[Note]:
        span = max((n.end for n in performer), default=0.0)
        bars = max(1, math.ceil(max(config.beats_per_bar, math.ceil(span)) / config.beats_per_bar))
        notes: list[Note] = []
        for beat in range(bars * config.beats_per_bar):
            notes.append(Note(36, 80, float(beat), beat + 0.5, 0))
        return notes


def test_reaction_lag_detects_divergence():
    # Actual: an onset lands at beat 5; control: nothing there until beat 9.
    actual = [Note(48, 80, 0.0, 0.5, 0), Note(36, 80, 5.0, 5.5, 0)]
    control = [Note(48, 80, 0.0, 0.5, 0), Note(36, 80, 9.0, 9.5, 0)]
    assert reaction_lag(actual, control, change_beat=4.0) == 1.0


def test_reaction_lag_none_when_identical():
    part = [Note(36, 80, float(b), b + 0.5, 0) for b in range(8)]
    assert reaction_lag(part, list(part), change_beat=4.0) is None


def test_control_performer_removes_the_change_and_keeps_span():
    perfs = {p.name: p for p in scripted_performances(KEY)}
    for name in RESPONSIVENESS_STIMULI:
        perf = perfs[name]
        change = _change_point(name, perf.notes, CONFIG)
        control = control_performer(perf.notes, change, CONFIG)
        assert control, f"{name} control should not be empty"
        span = _accompaniment_span(perf.notes, CONFIG)
        # The control fills the span with activity at or after the change point,
        # where the actual stimulus changed what the performer does.
        assert any(n.start >= change - 1e-9 for n in control)
        assert max(n.end for n in control) <= span + 1e-9


def test_listening_accompanist_responds_within_a_bar():
    res = responsiveness(ListeningAccompanist(lag_beats=1.0), CONFIG, KEY)
    assert res.applicable
    assert res.details["passed"] is True
    assert res.details["responded"] == res.details["total"]
    assert res.value is not None
    assert res.value <= max_reaction_lag_beats(CONFIG)
    for name, info in res.details["stimuli"].items():
        assert info["responded"], f"{name} should get a response"


def test_deaf_accompanist_does_not_respond():
    res = responsiveness(DeafAccompanist(), CONFIG, KEY)
    assert res.applicable
    assert res.details["responded"] == 0
    assert res.details["passed"] is False
    assert res.value is None
    for info in res.details["stimuli"].values():
        assert info["responded"] is False


def test_stub_checkpoint_accompanist_is_non_responsive():
    # The declarative stub ignores performer content, so it cannot respond.
    res = responsiveness(StubAccompanist(key=KEY), CONFIG, KEY)
    assert res.details["passed"] is False
    assert res.details["responded"] == 0


def test_baseline_is_non_responsive_but_scored():
    res = responsiveness(BaselineAccompanist(key=KEY), CONFIG, KEY)
    assert res.applicable
    assert res.details["total"] == len(RESPONSIVENESS_STIMULI)
    # The rule-based baseline is metronomic: it is scored but does not respond.
    assert res.details["responded"] == 0
    assert res.details["passed"] is False


def test_only_change_stimuli_are_scored():
    res = responsiveness(ListeningAccompanist(), CONFIG, KEY)
    scored = set(res.details["stimuli"])
    assert scored == set(RESPONSIVENESS_STIMULI)
    assert "held_note" not in scored
    assert "silence" not in scored
