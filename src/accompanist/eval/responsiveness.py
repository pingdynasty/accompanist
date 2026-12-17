"""Responsiveness metric for the evaluation suite (DEL6).

The research background (``docs/research.md``) defines responsiveness for the M1
duet as: *after a scripted change in the performer's input, how many beats until
the model's output changes*. ``GOALS.md`` DEL6 names it "responsiveness in beats".
This module measures exactly that, in beats, over the scripted performances that
carry a deliberate change in what the performer does.

How the lag is measured
-----------------------
A raw "the accompaniment got busier after the change" test cannot tell a genuine
response from the accompanist's own patterns: an accompanist that ignores the
performer still varies its density over time. So the lag is measured against a
counterfactual. For each applicable stimulus the accompanist plays twice:

* the **actual** stimulus, which contains the change, and
* a **control** in which the performer's pre-change behaviour simply continues,
  with the change removed but the span preserved.

The reaction lag is the number of beats from the change to the first
accompaniment onset that differs between the two runs. An accompanist that does
not listen to the performer produces the identical part in both runs, so the two
never diverge and the lag is undefined (no response) -- the honest result for a
static accompanist. A listening accompanist diverges some beats after the change,
and that gap is the lag.

Applicable stimuli (those with a change in the performer):

* ``sparse_to_dense`` -- onset density ramps up after the opening bar; the
  control holds the opening (sparse) density for the whole span.
* ``laying_out`` -- the performer lays out (falls silent) after the opening bar;
  the control keeps playing through the middle.
* ``open_phrase`` -- the performer stops into open space after a short phrase;
  the control keeps the phrase going.

Stimuli with no change (``silence``, ``held_note``, ``scale``, ``arpeggio``,
``out_of_key``, ``busy_solo``) are not scored for responsiveness.

Pass criterion
--------------
The accompanist must respond to every applicable change within one bar
(:func:`max_reaction_lag_beats`, ``beats_per_bar`` beats). The bar is the shortest
structural unit over which a density or phrasing change is established, and the
engine commits notes one to two beats ahead of the clock (``docs/research.md``),
so a partner that has not altered its part within a bar of the change is not
tracking it. A stimulus that never diverges fails.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from accompanist.tokenizer import Note, TokenizerConfig

from .metrics import MetricResult
from .model import Accompanist
from .scripted import scripted_performances
from .theory import Key

__all__ = [
    "RESPONSIVENESS_STIMULI",
    "max_reaction_lag_beats",
    "change_point",
    "control_performer",
    "reaction_lag",
    "responsiveness",
]

# The scripted stimuli that carry a deliberate change in the performer, mapped to
# the rule that locates the change point in beats. Stimuli absent here have no
# change and are not scored.
RESPONSIVENESS_STIMULI: dict[str, str] = {
    "sparse_to_dense": "after_opening_bar",
    "laying_out": "after_opening_bar",
    "open_phrase": "after_phrase",
}


def max_reaction_lag_beats(config: TokenizerConfig) -> float:
    """The pass threshold: the accompanist must respond within one bar."""
    return float(config.beats_per_bar)


def change_point(name: str, notes: Sequence[Note], config: TokenizerConfig) -> float:
    """The beat at which the performer's behaviour changes, per stimulus.

    Shared by the M1 responsiveness metric and the M2 per-part band
    responsiveness so both locate a stimulus's change point the same way.
    """
    rule = RESPONSIVENESS_STIMULI[name]
    if rule == "after_opening_bar":
        return float(config.beats_per_bar)
    if rule == "after_phrase":
        last = max((n.start for n in notes), default=0.0)
        return float(math.floor(last) + 1)
    raise ValueError(f"unknown change rule {rule!r} for stimulus {name!r}")


# Kept as the former private name for in-module callers.
_change_point = change_point


def _accompaniment_span(notes: Sequence[Note], config: TokenizerConfig) -> float:
    """Beats the accompaniment will span for this performer, in whole bars.

    Mirrors how the accompanist sizes its output from the performer length so the
    control, built below, drives an accompaniment of the same length as the
    actual run.
    """
    bpb = config.beats_per_bar
    if notes:
        span = max(n.end for n in notes)
        n_beats = max(bpb, math.ceil(span))
    else:
        n_beats = 2 * bpb
    bars = max(1, math.ceil(n_beats / bpb))
    return float(bars * bpb)


def control_performer(
    notes: Sequence[Note], change_beat: float, config: TokenizerConfig
) -> list[Note]:
    """The no-change counterfactual: the pre-change behaviour continued.

    The performer's part before ``change_beat`` is tiled across the whole span, so
    the change is removed but the span (and so the accompaniment length) is kept.
    """
    pre = [n for n in notes if n.start < change_beat - 1e-9]
    if not pre or change_beat <= 1e-9:
        return []
    span_end = _accompaniment_span(notes, config)
    out: list[Note] = []
    shift = 0.0
    while shift < span_end - 1e-9:
        for n in pre:
            start = n.start + shift
            if start >= span_end - 1e-9:
                continue
            end = min(n.end + shift, span_end)
            if end > start:
                out.append(Note(n.pitch, n.velocity, start, end, n.voice))
        shift += change_beat
    return out


def _onset_keys(notes: Sequence[Note]) -> set[tuple[float, int, int]]:
    return {(round(n.start, 6), n.pitch, n.voice) for n in notes}


def reaction_lag(
    actual: Sequence[Note],
    control: Sequence[Note],
    change_beat: float,
) -> float | None:
    """Beats from ``change_beat`` to the first onset that differs between runs.

    Returns ``None`` when the actual and control accompaniments carry the same
    onsets from the change point onward: the accompanist did not respond. The
    control is built to span the same bars as the actual run (see
    :func:`control_performer`), so an accompanist that ignores the performer
    produces the identical part in both runs and never diverges.
    """
    actual_keys = _onset_keys(actual)
    control_keys = _onset_keys(control)
    diverging = [
        t for (t, _pitch, _voice) in actual_keys ^ control_keys if t >= change_beat - 1e-9
    ]
    if not diverging:
        return None
    return max(0.0, min(diverging) - change_beat)


def responsiveness(
    model: Accompanist, config: TokenizerConfig, key: Key
) -> MetricResult:
    """Score an accompanist's responsiveness over the applicable stimuli."""
    performances = {p.name: p for p in scripted_performances(key)}
    threshold = max_reaction_lag_beats(config)
    per_stimulus: dict[str, dict] = {}
    lags: list[float] = []

    for name in RESPONSIVENESS_STIMULI:
        perf = performances.get(name)
        if perf is None:
            continue
        change_beat = _change_point(name, perf.notes, config)
        control = control_performer(perf.notes, change_beat, config)
        actual_acc = model.accompany(list(perf.notes), config)
        control_acc = model.accompany(control, config)
        lag = reaction_lag(actual_acc, control_acc, change_beat)
        responded = lag is not None
        passed = responded and lag <= threshold + 1e-9
        per_stimulus[name] = {
            "change_beat": change_beat,
            "lag_beats": lag,
            "responded": responded,
            "passed": passed,
        }
        if lag is not None:
            lags.append(lag)

    total = len(per_stimulus)
    value = sum(lags) / len(lags) if lags else None
    passed_all = total > 0 and all(s["passed"] for s in per_stimulus.values())
    details = {
        "stimuli": per_stimulus,
        "responded": len(lags),
        "total": total,
        "max_lag_beats": max(lags) if lags else None,
        "threshold_beats": threshold,
        "passed": passed_all,
    }
    return MetricResult(
        "responsiveness",
        value,
        "beats",
        applicable=total > 0,
        details=details,
    )
