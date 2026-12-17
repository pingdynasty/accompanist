"""Deterministic split-by-tune over the loaded data sources (DEL1).

Every source yields per-item records that this module reduces to a common
:class:`SplitRecord`: a stable ``tune_id`` naming the item's tune or group, the
source it came from, and the descriptive fields the data report counts (musical
key, form, licence). The split is **by tune**: all records sharing a grouping
key land in the same split, so no tune appears in two splits.

A record's grouping key is its :attr:`SplitRecord.split_group` when set, else
``"<source>:<tune_id>"`` (source-local). Chart/performance sources that name a
real tune set ``split_group`` to a cross-source key -- ``"tune:<normalised
title>"`` from :func:`normalize_tune_title` -- so the same standard that appears
in several sources (the MMA Songs archive, the Weimar Jazz Database, the Jazz
Harmony Treebank, FiloBass) lands in one split and never leaks across the
train/validation/test boundary. Sources with no tune identity (Groove, grouped
by drummer) leave ``split_group`` empty and stay source-local.

The assignment is a stable hash of ``(seed, group)`` mapped to a fraction in
``[0, 1)`` and compared against the cumulative proportions. Hashing each group
independently makes the result deterministic across runs and stable as sources
are added or removed: adding a new loader never reshuffles the tunes already
placed. The proportions are approximate because the hash is uniform, not exact
quotas, which keeps a tune's split independent of how many other tunes exist.

A **forced holdout** overrides the hash for a named set of groups: any group in
the ``holdout`` set is assigned to ``"test"`` regardless of its hash, so a fixed
benchmark (the FiloBass-verified tunes used to score bass transcription) never
leaks into train or validation. Every group outside the holdout keeps its
historical hash assignment unchanged, so adding a holdout reshuffles nothing
else. The holdout is a data input, not hard-coded here: callers build it with
:func:`resolve_holdout`, which maps a list of tune titles onto the cross-source
group keys actually present in the data (tolerating spelling differences such as
``"Lady Bird"`` versus ``"Ladybird"``).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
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
    "normalize_tune_title",
    "record_group",
    "resolve_holdout",
    "split_records",
    "tune_assignment",
    "summarize",
]

# The three splits, in order.
SPLITS = ("train", "validation", "test")

# Prefix of a cross-source grouping key built from a tune title (see
# ``record_group``); the holdout resolver matches tunes only within these.
TUNE_GROUP_PREFIX = "tune:"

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
    ``tune_id`` is the source-local grouping key (two records with the same
    ``(source, tune_id)`` always share a split). ``split_group``, when set,
    overrides the grouping with a cross-source key (see :func:`record_group`),
    so the same tune in different sources shares a split; leave it empty for a
    source-local group. ``key``, ``form`` and ``licence`` are descriptive fields
    for the report; each defaults to ``"unknown"`` when the source does not
    supply it.
    """

    source: str
    record_id: str
    tune_id: str
    key: str = _UNKNOWN
    form: str = _UNKNOWN
    licence: str = _UNKNOWN
    split_group: str = ""
    extra: Mapping[str, str] = field(default_factory=dict)


_APOSTROPHE = re.compile(r"['\u2019\u02bc]")
_PARENS = re.compile(r"\(.*?\)")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_LEADING_ARTICLE = re.compile(r"^(?:the|a|an) ")


def normalize_tune_title(title: str) -> str:
    """A canonical form of a tune title for cross-source matching.

    Folds case and accents, drops apostrophes and parenthetical trailers (an
    MMA Songs file often tags the artist and year), turns ``&`` into ``and``,
    reduces every other run of non-alphanumerics to a single space and drops a
    leading article. ``"A Blossom Fell (Nat King Cole, 1955)"`` and
    ``"Blossom Fell"`` both normalise to ``"blossom fell"``.
    """
    text = unicodedata.normalize("NFKD", title)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.casefold()
    text = _APOSTROPHE.sub("", text)
    text = text.replace("&", " and ")
    text = _PARENS.sub(" ", text)
    text = _NON_ALNUM.sub(" ", text).strip()
    text = _LEADING_ARTICLE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def record_group(source: str, tune_id: str, split_group: str = "") -> str:
    """The grouping key for a record: ``split_group`` if set, else source-local.

    A set ``split_group`` (for example ``"tune:autumn leaves"``) groups the same
    tune across sources into one split; otherwise the key is
    ``"<source>:<tune_id>"``, which keeps grouping within a single source.
    """
    return split_group or f"{source}:{tune_id}"


def _match_key(title: str) -> str:
    """A spelling-tolerant key for matching a tune title to a group.

    Starts from :func:`normalize_tune_title` and additionally drops spaces, so
    ``"Lady Bird"`` and ``"Ladybird"`` collapse to the same key and
    ``"I'll Remember April"`` matches a ``"I ll Remember April"`` spelling.
    """
    return normalize_tune_title(title).replace(" ", "")


def resolve_holdout(
    titles: Iterable[str], groups: Iterable[str]
) -> frozenset[str]:
    """Cross-source group keys to force into ``"test"`` for the given tunes.

    ``titles`` names the tunes to hold out (for example the FiloBass-verified
    benchmark tunes); ``groups`` is the set of grouping keys present in the data
    (``rec.split_group`` for every record that has one). The result is the
    subset of ``groups`` whose tune matches one of ``titles`` under a
    spelling-tolerant comparison (:func:`_match_key`).

    Only cross-source tune groups (those starting with ``"tune:"``) are matched;
    source-local groups such as Groove's by-drummer keys are never held out.
    Matching against the groups actually present means a tune leaks into the
    holdout only when it exists in the data, and minor title-spelling drift
    between the holdout list and a source does not silently drop a tune.
    """
    wanted = {_match_key(t) for t in titles}
    wanted.discard("")
    out = {
        group
        for group in groups
        if group.startswith(TUNE_GROUP_PREFIX)
        and _match_key(group[len(TUNE_GROUP_PREFIX) :]) in wanted
    }
    return frozenset(out)


def _fraction(group: str, seed: int) -> float:
    """A stable fraction in ``[0, 1)`` for a group, from a seeded SHA-256 hash."""
    digest = hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()
    return int(digest[:16], 16) / float(1 << 64)


def assign_split(
    source: str,
    tune_id: str,
    *,
    split_group: str = "",
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
    holdout: frozenset[str] = frozenset(),
) -> str:
    """Return the split (``"train"``/``"validation"``/``"test"``) for a record.

    A record whose group (:func:`record_group` of the arguments) is in
    ``holdout`` always goes to ``"test"``. Otherwise the split depends only on
    ``(seed, group)`` and the proportions, so every record of the same group
    maps to the same split and re-running is stable. With an empty ``holdout``
    and no ``split_group`` the group is ``"<source>:<tune_id>"``, the historical
    behaviour, byte-for-byte.
    """
    group = record_group(source, tune_id, split_group)
    if group in holdout:
        return "test"
    frac = _fraction(group, seed)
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
    holdout: frozenset[str] = frozenset(),
) -> dict[tuple[str, str], str]:
    """Map each distinct ``(source, tune_id)`` to its split.

    Two records that share a cross-source ``split_group`` map to the same split
    even though they appear under different ``(source, tune_id)`` keys. Any
    record whose group is in ``holdout`` maps to ``"test"``.
    """
    assignment: dict[tuple[str, str], str] = {}
    for rec in records:
        tune = (rec.source, rec.tune_id)
        if tune not in assignment:
            assignment[tune] = assign_split(
                rec.source,
                rec.tune_id,
                split_group=rec.split_group,
                seed=seed,
                proportions=proportions,
                holdout=holdout,
            )
    return assignment


def split_records(
    records: Iterable[SplitRecord],
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
    holdout: frozenset[str] = frozenset(),
) -> dict[str, list[SplitRecord]]:
    """Partition records into the three splits, grouping by tune.

    The returned dict always has all three split keys, each mapping to the
    records placed there in input order. Groups listed in ``holdout`` land in
    ``"test"``.
    """
    records = list(records)
    assignment = tune_assignment(
        records, seed=seed, proportions=proportions, holdout=holdout
    )
    out: dict[str, list[SplitRecord]] = {name: [] for name in SPLITS}
    for rec in records:
        out[assignment[(rec.source, rec.tune_id)]].append(rec)
    return out


def summarize(
    records: Iterable[SplitRecord],
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
    holdout: frozenset[str] = frozenset(),
) -> dict:
    """Counts for the data report, by source, split, form, key and licence.

    The result holds, per source: the record and tune totals, the per-split
    record and tune counts, the licence, and the distribution of records across
    forms and keys. A ``totals`` block carries the same per-split record and tune
    counts summed over all sources. Groups listed in ``holdout`` are counted in
    ``"test"``.
    """
    records = list(records)
    assignment = tune_assignment(
        records, seed=seed, proportions=proportions, holdout=holdout
    )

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
