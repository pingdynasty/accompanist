"""Model-free metrics for the evaluation suite.

Each metric reads :class:`~accompanist.eval.sequences.OnsetEvent` records and
returns a :class:`MetricResult`. They need no model, so they run on reference
data, on a baseline accompanist, or on a model's output alike. Model-dependent
metrics (prediction accuracy / NLL, responsiveness) are added later through a
separate entry point that also receives the model; the suite here does not need
reshaping to hold them (see :func:`model_free_metrics`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field

from accompanist.tokenizer import TokenizerConfig

from .sequences import OnsetEvent
from .theory import Key

__all__ = [
    "MetricResult",
    "Chart",
    "constant_chart",
    "in_key_rate",
    "chord_tone_rate",
    "groove_statistics",
    "model_free_metrics",
]

# A chord chart maps an onset to the set of chord-tone pitch classes sounding at
# that moment, or None where no chord is defined.
Chart = Callable[[OnsetEvent], "frozenset[int] | None"]


@dataclass(frozen=True)
class MetricResult:
    """One metric's outcome.

    ``value`` is ``None`` when the metric does not apply to the input (for
    example an in-key rate with no notes, or a chord-tone rate with no chart).
    ``details`` carries supporting counts so a report can explain the number.
    """

    name: str
    value: float | None
    unit: str = ""
    applicable: bool = True
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def constant_chart(pitch_classes: Iterable[int]) -> Chart:
    """A chart with one chord sounding for the whole performance."""
    pcs = frozenset(p % 12 for p in pitch_classes)

    def chart(_onset: OnsetEvent) -> frozenset[int] | None:
        return pcs

    return chart


def in_key_rate(onsets: Sequence[OnsetEvent], key: Key) -> MetricResult:
    """Fraction of note onsets whose pitch class belongs to ``key``."""
    scale = key.pitch_classes()
    total = len(onsets)
    if total == 0:
        return MetricResult("in_key_rate", None, "fraction", applicable=False)
    in_key = sum(1 for o in onsets if (o.pitch % 12) in scale)
    return MetricResult(
        "in_key_rate",
        in_key / total,
        "fraction",
        details={"in_key": in_key, "total": total, "key": str(key)},
    )


def chord_tone_rate(onsets: Sequence[OnsetEvent], chart: Chart | None) -> MetricResult:
    """Fraction of note onsets that are chord tones of the active chord.

    Onsets falling where the chart defines no chord are not counted, so the rate
    is over the notes a chord could judge.
    """
    if chart is None:
        return MetricResult("chord_tone_rate", None, "fraction", applicable=False)
    judged = 0
    chord_tones = 0
    for o in onsets:
        pcs = chart(o)
        if pcs is None:
            continue
        judged += 1
        if (o.pitch % 12) in pcs:
            chord_tones += 1
    if judged == 0:
        return MetricResult("chord_tone_rate", None, "fraction", applicable=False)
    return MetricResult(
        "chord_tone_rate",
        chord_tones / judged,
        "fraction",
        details={"chord_tones": chord_tones, "judged": judged},
    )


def _beat_upbeat_ratios(
    onsets: Sequence[OnsetEvent], config: TokenizerConfig, tolerance: float = 0.2
) -> list[float]:
    """Beat-upbeat ratios for consecutive eighth-note pairs.

    For each beat with an onset near the downbeat, near the mid-beat upbeat and
    near the following downbeat, the ratio is ``(upbeat - downbeat) /
    (next_downbeat - upbeat)``. Straight eighths give 1.0; a swung upbeat played
    late gives a ratio above 1.0. The onset times include microtiming, so the
    measure captures both grid-quantised and microtiming swing.
    """
    if not onsets:
        return []
    times = sorted({round(o.onset_beat, 6) for o in onsets})

    def nearest(target: float) -> float | None:
        best = None
        best_err = tolerance
        for t in times:
            err = abs(t - target)
            if err <= best_err:
                best_err = err
                best = t
        return best

    first_beat = int(math.floor(min(times)))
    last_beat = int(math.ceil(max(times)))
    ratios: list[float] = []
    for b in range(first_beat, last_beat + 1):
        down = nearest(float(b))
        up = nearest(b + 0.5)
        nxt = nearest(float(b + 1))
        if down is None or up is None or nxt is None:
            continue
        long = up - down
        short = nxt - up
        if long > 1e-6 and short > 1e-6 and down < up < nxt:
            ratios.append(long / short)
    return ratios


def groove_statistics(
    onsets: Sequence[OnsetEvent], config: TokenizerConfig
) -> dict[str, MetricResult]:
    """Groove and timing statistics: density, microtiming, offbeats, swing."""
    total = len(onsets)
    results: dict[str, MetricResult] = {}

    if total == 0:
        for name, unit in (
            ("note_density", "onsets/bar"),
            ("mean_microtiming", "beats"),
            ("microtiming_spread", "beats"),
            ("offbeat_fraction", "fraction"),
            ("swing_ratio", "ratio"),
        ):
            results[name] = MetricResult(name, None, unit, applicable=False)
        return results

    bars = max(o.bar for o in onsets) + 1
    results["note_density"] = MetricResult(
        "note_density",
        total / bars,
        "onsets/bar",
        details={"onsets": total, "bars": bars},
    )

    micros = [o.micro_beats for o in onsets]
    mean_micro = sum(micros) / total
    var_micro = sum((m - mean_micro) ** 2 for m in micros) / total
    results["mean_microtiming"] = MetricResult(
        "mean_microtiming", mean_micro, "beats", details={"n": total}
    )
    results["microtiming_spread"] = MetricResult(
        "microtiming_spread", math.sqrt(var_micro), "beats", details={"n": total}
    )

    offbeats = sum(1 for o in onsets if o.position % config.steps_per_beat != 0)
    results["offbeat_fraction"] = MetricResult(
        "offbeat_fraction",
        offbeats / total,
        "fraction",
        details={"offbeats": offbeats, "total": total},
    )

    ratios = _beat_upbeat_ratios(onsets, config)
    if ratios:
        mean_ratio = sum(ratios) / len(ratios)
        results["swing_ratio"] = MetricResult(
            "swing_ratio",
            mean_ratio,
            "ratio",
            details={"pairs": len(ratios)},
        )
    else:
        results["swing_ratio"] = MetricResult(
            "swing_ratio", None, "ratio", applicable=False, details={"pairs": 0}
        )
    return results


def model_free_metrics(
    onsets: Sequence[OnsetEvent],
    config: TokenizerConfig,
    key: Key | None = None,
    chart: Chart | None = None,
) -> dict[str, MetricResult]:
    """Run every model-free metric and return a flat name -> result map.

    This is the single place the suite calls, so a later model-dependent entry
    point can produce its own map and the runner merges the two without changing
    any metric here.
    """
    results: dict[str, MetricResult] = {}
    if key is not None:
        results["in_key_rate"] = in_key_rate(onsets, key)
    results["chord_tone_rate"] = chord_tone_rate(onsets, chart)
    results.update(groove_statistics(onsets, config))
    return results
