"""Model-free reference statistics computed from real data (DEL6).

The evaluation compares a run against reference ranges drawn from real
performances. This module turns a set of tokenised sequences into per-metric
summaries (mean and a percentile spread) using the existing model-free metrics
and grid, and reads the committed reference file so the runner can use it as the
default comparison baseline when the caller supplies none.

The reference file groups statistics by source (for example Weimar, Groove) so
further sources slot in as new entries without reshaping the file. One source is
named the default baseline; its metric ranges flatten into the ``{metric:
{"low", "high"}}`` shape the report already understands.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from accompanist.tokenizer import Token, TokenizerConfig

from .metrics import Chart, model_free_metrics
from .sequences import iter_onsets
from .theory import Key

__all__ = [
    "DEFAULT_REFERENCE_PATH",
    "REFERENCE_SCHEMA",
    "summarize",
    "source_statistics",
    "load_reference",
    "reference_baseline",
]

# The committed reference file the evaluation reads by default.
DEFAULT_REFERENCE_PATH = Path(__file__).resolve().parent / "reference" / "reference_stats.json"

# Bumped when the reference file layout changes incompatibly.
REFERENCE_SCHEMA = "accompanist-reference-stats/v1"

# The percentile bounds that define a metric's reference range.
_SPREAD_LOW = 10.0
_SPREAD_HIGH = 90.0


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _round(x: float, digits: int = 6) -> float:
    return round(x, digits)


def summarize(values: Sequence[float]) -> dict:
    """Summarise one metric's per-sequence values as a mean and spread range.

    ``low``/``high`` are the 10th and 90th percentiles, so the range brackets the
    bulk of the sources without chasing outliers; ``min``/``max`` keep the full
    extent, and ``n`` is the number of sequences the metric applied to.
    """
    if not values:
        raise ValueError("summarize needs at least one value")
    ordered = sorted(values)
    n = len(ordered)
    mean = sum(ordered) / n
    return {
        "mean": _round(mean),
        "low": _round(_percentile(ordered, _SPREAD_LOW)),
        "high": _round(_percentile(ordered, _SPREAD_HIGH)),
        "min": _round(ordered[0]),
        "max": _round(ordered[-1]),
        "n": n,
    }


def source_statistics(
    sequences: Sequence[Sequence[Token]],
    config: TokenizerConfig,
    *,
    keys: Sequence[Key | None] | None = None,
    charts: Sequence[Chart | None] | None = None,
) -> dict:
    """Aggregate the model-free metrics over one source's tokenised sequences.

    Each sequence is walked into onsets with :func:`iter_onsets` and scored with
    :func:`model_free_metrics` on the shared grid; per-sequence ``key`` and
    ``chart`` (when supplied, aligned to ``sequences``) enable the in-key and
    chord-tone metrics. A metric that never applies to this source (for example
    chord-tone rate for drums) is simply absent from the result, so the set of
    metrics present records which ones apply to the source.
    """
    if keys is not None and len(keys) != len(sequences):
        raise ValueError("keys must align with sequences")
    if charts is not None and len(charts) != len(sequences):
        raise ValueError("charts must align with sequences")

    collected: dict[str, list[float]] = {}
    for i, seq in enumerate(sequences):
        onsets = list(iter_onsets(seq, config))
        key = keys[i] if keys is not None else None
        chart = charts[i] if charts is not None else None
        results = model_free_metrics(onsets, config, key=key, chart=chart)
        for name, res in results.items():
            if res.applicable and res.value is not None:
                collected.setdefault(name, []).append(res.value)

    metrics = {name: summarize(vals) for name, vals in collected.items() if vals}
    return {"sequence_count": len(sequences), "metrics": metrics}


def load_reference(path: str | Path | None = None) -> dict:
    """Read the reference file (the committed default when ``path`` is None)."""
    path = Path(path) if path is not None else DEFAULT_REFERENCE_PATH
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def reference_baseline(reference: dict) -> dict:
    """Flatten the reference's default source into a ``{metric: {low, high}}`` map.

    The report compares each run metric against this map. The default source is
    named by ``default_baseline_source``; only its ranges are used, so comparing
    a melodic model's output against the melodic reference stays apples-to-apples
    while other sources remain in the file for inspection.
    """
    source = reference.get("default_baseline_source")
    sources = reference.get("sources", {})
    src = sources.get(source) if source else None
    if not src:
        return {}
    return {
        name: {"low": m["low"], "high": m["high"]}
        for name, m in src.get("metrics", {}).items()
        if "low" in m and "high" in m
    }
