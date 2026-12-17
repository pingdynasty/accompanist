"""Deterministic split-by-tune over the loaded data sources (DEL1).

Every source yields per-item records that this module reduces to a common
:class:`SplitRecord`: a stable ``tune_id`` naming the item's tune or group, the
source it came from, and the descriptive fields the data report counts (musical
key, form, licence). The split is **by tune**: all records sharing a
``(source, tune_id)`` land in the same split, so no tune appears in two splits.

The assignment is a stable hash of ``(seed, source, tune_id)`` mapped to a
fraction in ``[0, 1)`` and compared against the cumulative proportions. Hashing
each tune independently makes the result deterministic across runs and stable as
sources are added or removed: adding a new loader never reshuffles the tunes
already placed. The proportions are approximate because the hash is uniform, not
exact quotas, which keeps a tune's split independent of how many other tunes
exist.

Sources without a tune identity choose their own grouping unit (for Groove, the
drummer: see :mod:`accompanist` build scripts), so the records they emit already
carry a ``tune_id`` that keeps a group from straddling splits.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "SPLITS",
    "SplitProportions",
    "DEFAULT_SEED",
    "DEFAULT_PROPORTIONS",
    "SplitRecord",
    "assign_split",
    "split_records",
    "tune_assignment",
    "summarize",
]

# The three splits, in order.
SPLITS = ("train", "validation", "test")

# Default salt for the assignment hash. Changing it reshuffles every tune.
DEFAULT_SEED = 20251

_UNKNOWN = "unknown"


@dataclass(frozen=True)
class SplitProportions:
    """Target fractions for the three splits; must be positive and sum to 1."""

    train: float = 0.8
    validation: float = 0.1
    test: float = 0.1

    def __post_init__(self) -> None:
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"proportions must sum to 1, got {total}")
        if min(self.train, self.validation, self.test) <= 0:
            raise ValueError("each proportion must be positive")

    def cumulative(self) -> tuple[float, float]:
        """The two thresholds separating train|validation|test."""
        return self.train, self.train + self.validation


DEFAULT_PROPORTIONS = SplitProportions()


@dataclass(frozen=True)
class SplitRecord:
    """One loaded item reduced to what the split and the data report need.

    ``source`` names the dataset (``"weimar"``, ``"groove"``, ``"filobass"``);
    ``record_id`` uniquely identifies the item within the whole collection;
    ``tune_id`` is the split-by-tune grouping key within the source (two records
    with the same ``(source, tune_id)`` always share a split). ``key``, ``form``
    and ``licence`` are descriptive fields for the report; each defaults to
    ``"unknown"`` when the source does not supply it.
    """

    source: str
    record_id: str
    tune_id: str
    key: str = _UNKNOWN
    form: str = _UNKNOWN
    licence: str = _UNKNOWN
    extra: Mapping[str, str] = field(default_factory=dict)


def _fraction(source: str, tune_id: str, seed: int) -> float:
    """A stable fraction in ``[0, 1)`` for a tune, from a seeded SHA-256 hash."""
    digest = hashlib.sha256(f"{seed}:{source}:{tune_id}".encode()).hexdigest()
    return int(digest[:16], 16) / float(1 << 64)


def assign_split(
    source: str,
    tune_id: str,
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
) -> str:
    """Return the split (``"train"``/``"validation"``/``"test"``) for a tune.

    Depends only on ``(seed, source, tune_id)`` and the proportions, so every
    record of the same tune maps to the same split and re-running is stable.
    """
    frac = _fraction(source, tune_id, seed)
    train_hi, val_hi = proportions.cumulative()
    if frac < train_hi:
        return "train"
    if frac < val_hi:
        return "validation"
    return "test"


def tune_assignment(
    records: Iterable[SplitRecord],
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
) -> dict[tuple[str, str], str]:
    """Map each distinct ``(source, tune_id)`` to its split."""
    assignment: dict[tuple[str, str], str] = {}
    for rec in records:
        tune = (rec.source, rec.tune_id)
        if tune not in assignment:
            assignment[tune] = assign_split(
                rec.source, rec.tune_id, seed=seed, proportions=proportions
            )
    return assignment


def split_records(
    records: Iterable[SplitRecord],
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
) -> dict[str, list[SplitRecord]]:
    """Partition records into the three splits, grouping by tune.

    The returned dict always has all three split keys, each mapping to the
    records placed there in input order.
    """
    records = list(records)
    assignment = tune_assignment(records, seed=seed, proportions=proportions)
    out: dict[str, list[SplitRecord]] = {name: [] for name in SPLITS}
    for rec in records:
        out[assignment[(rec.source, rec.tune_id)]].append(rec)
    return out


def summarize(
    records: Iterable[SplitRecord],
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
) -> dict:
    """Counts for the data report, by source, split, form, key and licence.

    The result holds, per source: the record and tune totals, the per-split
    record and tune counts, the licence, and the distribution of records across
    forms and keys. A ``totals`` block carries the same per-split record and tune
    counts summed over all sources.
    """
    records = list(records)
    assignment = tune_assignment(records, seed=seed, proportions=proportions)

    sources: dict[str, dict] = {}
    for rec in records:
        src = sources.setdefault(
            rec.source,
            {
                "records": 0,
                "tunes": set(),
                "licence": rec.licence,
                "records_by_split": defaultdict(int),
                "tunes_by_split": defaultdict(int),
                "forms": defaultdict(int),
                "keys": defaultdict(int),
            },
        )
        split = assignment[(rec.source, rec.tune_id)]
        src["records"] += 1
        src["tunes"].add(rec.tune_id)
        src["records_by_split"][split] += 1
        src["forms"][rec.form] += 1
        src["keys"][rec.key] += 1

    # Tune-level per-split counts: count each distinct tune once.
    tunes_seen: dict[str, set[str]] = defaultdict(set)
    for (src_name, tune_id), split in assignment.items():
        if tune_id not in tunes_seen[src_name]:
            tunes_seen[src_name].add(tune_id)
            sources[src_name]["tunes_by_split"][split] += 1

    totals = {
        "records": 0,
        "tunes": 0,
        "records_by_split": {name: 0 for name in SPLITS},
        "tunes_by_split": {name: 0 for name in SPLITS},
    }
    result_sources: dict[str, dict] = {}
    for name, src in sorted(sources.items()):
        records_by_split = {s: src["records_by_split"].get(s, 0) for s in SPLITS}
        tunes_by_split = {s: src["tunes_by_split"].get(s, 0) for s in SPLITS}
        result_sources[name] = {
            "records": src["records"],
            "tunes": len(src["tunes"]),
            "licence": src["licence"],
            "records_by_split": records_by_split,
            "tunes_by_split": tunes_by_split,
            "forms": dict(sorted(src["forms"].items())),
            "keys": dict(sorted(src["keys"].items())),
        }
        totals["records"] += src["records"]
        totals["tunes"] += len(src["tunes"])
        for s in SPLITS:
            totals["records_by_split"][s] += records_by_split[s]
            totals["tunes_by_split"][s] += tunes_by_split[s]

    return {"sources": result_sources, "totals": totals}
