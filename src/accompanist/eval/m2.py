"""M2 (DEL5) evaluation: form/chord-position, per-part statistics, responsiveness.

This extends the DEL6 model-free suite to the shared multi-part model. It drives
a :class:`~accompanist.eval.band.BandAccompanist` over the authoritative G2 form
material -- the standard practice charts, rendered to exact multi-chorus chord
sequences by :mod:`accompanist.charts` -- and the DEL6 scripted stimuli, and
scores three measurement groups:

1. **Form and chord-position** (:func:`form_chord_position_error`): over N
   choruses of each progression type in all keys, how often the band's harmonic
   parts play a chord that fits a *different* position in the chart than the one
   the form is on (a chord-position error), and how often the band's own place
   markers (its ``CHORD``/``CHORUS`` tokens) disagree with the chart (a form
   error). The DEL5 target is no errors over 100 choruses of each type in all
   keys.
2. **Per-part harmonic agreement and groove** (:func:`per_part_statistics`):
   chord-tone rate and groove/swing statistics for each band part, compared to
   the real rhythm-section reference ranges (:mod:`accompanist.eval.reference`),
   using whichever DEL5 sources the reference file carries (the GOALS DEL5
   missing-source rule).
3. **Band responsiveness** (:func:`band_responsiveness`): the DEL6 responsiveness
   harness (:mod:`accompanist.eval.responsiveness`) measured per band part.

The standard-chart material is exact and authoritative, so groups 1 and 2 over it
and group 3 over the DEL6 stimuli count toward DEL5 progress. Numbers from
synthetic-only material (for example Weimar-over-MMA pairs) must be reported
separately and never counted as progress; the report records the provenance of
every number so that distinction is explicit.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from accompanist.charts import STANDARD_CHARTS, chart_bar_names
from accompanist.dataset import read_dataset
from accompanist.tokenizer import MultiPartScore, Tokenizer, TokenizerConfig

from .band import BandAccompanist, load_band_checkpoint
from .metrics import Chart, model_free_metrics
from .real_harmony import HARMONIC_METRIC, filobass_harmonic_agreement
from .reference import load_reference, summarize
from .report import RunRecord, append_history, load_history
from .responsiveness import (
    RESPONSIVENESS_STIMULI,
    change_point,
    control_performer,
    max_reaction_lag_beats,
    reaction_lag,
)
from .scripted import scripted_performances
from .sequences import iter_onsets
from .theory import Key, chord_pitch_classes

__all__ = [
    "ExpectedChart",
    "HARMONIC_PARTS",
    "PART_REFERENCE_KINDS",
    "PART_SOURCE_KIND",
    "DEL5_RHYTHM_SOURCES",
    "REAL_PAIR_SOURCES",
    "standard_chart_expectations",
    "form_chord_position_error",
    "FormResult",
    "per_part_statistics",
    "PartStat",
    "RealPairStats",
    "real_pair_statistics",
    "band_responsiveness",
    "M2EvaluationResult",
    "evaluate_m2_checkpoint",
    "render_m2_report",
]

# The parts that carry harmony, so they are judged against the chart chords.
HARMONIC_PARTS: tuple[str, ...] = ("bass", "piano", "melodic")

# Which reference-source kinds judge each part. The reference file tags every
# source with a ``kind``; a part is compared against sources of these kinds, in
# order of preference. New sources (FiloBass, JazzSAMBA, the Jazz Harmony
# Treebank) slot in by their kind without changing this map.
PART_REFERENCE_KINDS: dict[str, tuple[str, ...]] = {
    "bass": ("bass",),
    "piano": ("harmony", "melodic"),
    "melodic": ("melodic", "harmony"),
    "drums": ("drums",),
    "performer": ("melodic",),
}

# The real rhythm-section sources DEL5 names (GOALS DEL5). The report notes which
# of these the reference file carries and which are missing, per the
# missing-source rule.
DEL5_RHYTHM_SOURCES: tuple[str, ...] = ("FiloSax", "FiloBass", "JazzSAMBA")

# The kind each part's real recordings represent, so a real-pair part's statistics
# slot into the same by-kind comparison :data:`PART_REFERENCE_KINDS` uses: a real
# bass part supplies a "bass" range, a real piano part a "harmony" range, and so
# on. Keep this consistent with :data:`PART_REFERENCE_KINDS`.
PART_SOURCE_KIND: dict[str, str] = {
    "performer": "melodic",
    "bass": "bass",
    "piano": "harmony",
    "drums": "drums",
    "melodic": "melodic",
}

# The real rhythm-section sources that make up the stage_c real-source split; the
# real-pair test subsets are drawn from these. The report notes which are present
# and which are missing (the DEL5 missing-source rule).
REAL_PAIR_SOURCES: tuple[str, ...] = ("FiloBass", "JazzSAMBA", "Groove")

# A chart's representative key mode, for the in-key metric. Chord-tone rate uses
# the per-bar chart chord and needs no mode.
_CHART_MODES: dict[str, str] = {"blues_minor": "minor", "modal_vamp": "dorian"}


@dataclass(frozen=True)
class ExpectedChart:
    """The exact, authoritative form material for one progression type and key.

    ``bar_labels`` is one chorus of MMA chord names (one chord per bar); the chart
    repeats for ``choruses`` passes, so any absolute bar index maps to a known
    chord and chorus. This is built offline from :data:`accompanist.charts`;
    no MMA subprocess is involved.
    """

    name: str
    key_pc: int
    mode: str
    choruses: int
    bars_per_chorus: int
    bar_labels: tuple[str, ...]

    @property
    def total_bars(self) -> int:
        return self.bars_per_chorus * self.choruses

    @property
    def key(self) -> Key:
        return Key(self.key_pc, self.mode)

    def label_for_bar(self, bar: int) -> str:
        return self.bar_labels[bar % self.bars_per_chorus]

    def chorus_for_bar(self, bar: int) -> int:
        return bar // self.bars_per_chorus

    def chord_pcs_for_bar(self, bar: int) -> frozenset[int]:
        return chord_pitch_classes(self.label_for_bar(bar))


def standard_chart_expectations(
    chart_names: list[str] | None = None,
    key_pcs: list[int] | None = None,
    choruses: int = 100,
) -> list[ExpectedChart]:
    """Build the expected charts for a set of progression types, keys and choruses.

    ``chart_names`` defaults to every standard chart (the G2 progression types)
    and ``key_pcs`` to all 12 keys -- the DEL5 "each progression type in all
    keys" grid. ``choruses`` defaults to the DEL5 figure of 100.
    """
    names = chart_names if chart_names is not None else list(STANDARD_CHARTS)
    pcs = key_pcs if key_pcs is not None else list(range(12))
    if choruses < 1:
        raise ValueError("choruses must be >= 1")
    out: list[ExpectedChart] = []
    for name in names:
        chart = STANDARD_CHARTS[name]
        mode = _CHART_MODES.get(name, "major")
        for pc in pcs:
            if not 0 <= pc <= 11:
                raise ValueError(f"key pitch class {pc} out of range 0..11")
            labels = tuple(chart_bar_names(chart, pc))
            out.append(
                ExpectedChart(
                    name=name,
                    key_pc=pc,
                    mode=mode,
                    choruses=choruses,
                    bars_per_chorus=chart.bars_per_chorus,
                    bar_labels=labels,
                )
            )
    return out


@dataclass
class FormResult:
    """Form and chord-position outcome, aggregated over the expected charts."""

    chord_position_error_rate: float | None
    chord_tone_agreement: float | None
    form_error_rate: float | None
    judged_beats: int
    form_markers_judged: int
    choruses: int
    units: int
    errors: int
    per_chart: dict = field(default_factory=dict)


def _distinct_chord_sets(chart: ExpectedChart) -> list[frozenset[int]]:
    seen: list[frozenset[int]] = []
    for b in range(chart.bars_per_chorus):
        s = chart.chord_pcs_for_bar(b)
        if s not in seen:
            seen.append(s)
    return seen


def _form_marker_errors(score: MultiPartScore, chart: ExpectedChart, bpb: int) -> tuple[int, int]:
    """Disagreements between the band's own place markers and the chart.

    A model that emits its position (``CHORD`` per beat, ``CHORUS`` per bar) is
    checked against where the chart says it is. A band that is simply handed the
    chart (the stub) matches by construction, so this is zero for it; it bites
    only a model that tracks the form itself.
    """
    errors = judged = 0
    for beat, label in score.chords.items():
        bar = beat // bpb
        if bar >= chart.total_bars:
            continue
        judged += 1
        if _normalise_label(label) != _normalise_label(chart.label_for_bar(bar)):
            errors += 1
    for bar, chorus in score.choruses.items():
        if bar >= chart.total_bars:
            continue
        judged += 1
        if chorus != chart.chorus_for_bar(bar):
            errors += 1
    return errors, judged


def _normalise_label(label: str) -> frozenset[int] | str:
    """Compare chord labels by their chord tones, so spelling differences agree."""
    try:
        return chord_pitch_classes(label)
    except ValueError:
        return label.strip()


def form_chord_position_error(
    score: MultiPartScore, chart: ExpectedChart, config: TokenizerConfig
) -> FormResult:
    """Score one band output against one expected chart.

    A beat is judged when the harmonic parts play there. Its played pitch classes
    are matched against every distinct chord in the progression; if some other
    chord fits strictly better than the chord the chart is on, the beat is a
    chord-position error. ``chord_tone_agreement`` is the mean fraction of played
    harmonic onsets that are chord tones of the expected chord.
    """
    bpb = config.beats_per_bar
    total_beats = chart.total_bars * bpb
    distinct = _distinct_chord_sets(chart)

    by_beat: dict[int, list[int]] = defaultdict(list)
    for part in HARMONIC_PARTS:
        for n in score.parts.get(part, []):
            beat = int(math.floor(n.start + 1e-9))
            if 0 <= beat < total_beats:
                by_beat[beat].append(n.pitch % 12)

    judged = errors = 0
    agree_sum = 0.0
    for beat, pcs in by_beat.items():
        bar = beat // bpb
        expected = chart.chord_pcs_for_bar(bar)
        judged += 1
        exp_frac = sum(1 for p in pcs if p in expected) / len(pcs)
        agree_sum += exp_frac
        best = max(sum(1 for p in pcs if p in s) / len(pcs) for s in distinct)
        if exp_frac < best - 1e-9:
            errors += 1

    form_errors, form_judged = _form_marker_errors(score, chart, bpb)

    return FormResult(
        chord_position_error_rate=(errors / judged) if judged else None,
        chord_tone_agreement=(agree_sum / judged) if judged else None,
        form_error_rate=(form_errors / form_judged) if form_judged else None,
        judged_beats=judged,
        form_markers_judged=form_judged,
        choruses=chart.choruses,
        units=1,
        errors=errors,
        per_chart={},
    )


def _aggregate_form(results: list[tuple[ExpectedChart, FormResult]]) -> FormResult:
    """Combine per-chart form results into one, with a per-progression breakdown."""
    tot_judged = tot_errors = 0
    tot_form_judged = tot_form_errors = 0
    agree_weighted = 0.0
    per_chart: dict[str, dict] = {}
    choruses = 0
    for chart, res in results:
        choruses = max(choruses, res.choruses)
        tot_judged += res.judged_beats
        tot_errors += res.errors
        tot_form_judged += res.form_markers_judged
        if res.form_error_rate is not None:
            tot_form_errors += round(res.form_error_rate * res.form_markers_judged)
        if res.chord_tone_agreement is not None:
            agree_weighted += res.chord_tone_agreement * res.judged_beats
        slot = per_chart.setdefault(
            chart.name,
            {"keys": 0, "judged": 0, "errors": 0, "agree_weighted": 0.0, "choruses": res.choruses},
        )
        slot["keys"] += 1
        slot["judged"] += res.judged_beats
        slot["errors"] += res.errors
        if res.chord_tone_agreement is not None:
            slot["agree_weighted"] += res.chord_tone_agreement * res.judged_beats

    for slot in per_chart.values():
        slot["chord_position_error_rate"] = (
            slot["errors"] / slot["judged"] if slot["judged"] else None
        )
        slot["chord_tone_agreement"] = (
            slot["agree_weighted"] / slot["judged"] if slot["judged"] else None
        )
        del slot["agree_weighted"]

    return FormResult(
        chord_position_error_rate=(tot_errors / tot_judged) if tot_judged else None,
        chord_tone_agreement=(agree_weighted / tot_judged) if tot_judged else None,
        form_error_rate=(tot_form_errors / tot_form_judged) if tot_form_judged else None,
        judged_beats=tot_judged,
        form_markers_judged=tot_form_judged,
        choruses=choruses,
        units=len(results),
        errors=tot_errors,
        per_chart=per_chart,
    )


def _chart_fn(chart: ExpectedChart, config: TokenizerConfig) -> Chart:
    spbar = config.steps_per_bar

    def fn(onset) -> frozenset[int] | None:
        bar = onset.step // spbar
        if bar >= chart.total_bars:
            return None
        return chart.chord_pcs_for_bar(bar)

    return fn


@dataclass
class PartStat:
    """One part's aggregated metrics and their comparison to reference ranges."""

    part: str
    kind_sources: list[str]
    metrics: dict[str, float]
    comparisons: dict[str, dict]
    sequence_count: int


def _reference_by_kind(reference: dict) -> dict[str, list[tuple[str, dict]]]:
    out: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for name, src in reference.get("sources", {}).items():
        out[src.get("kind", "")].append((src.get("name", name), src.get("metrics", {})))
    return out


def _part_reference_sources(
    part: str, by_kind: dict[str, list[tuple[str, dict]]]
) -> list[tuple[str, dict]]:
    sources: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for kind in PART_REFERENCE_KINDS.get(part, ()):
        for name, metrics in by_kind.get(kind, []):
            if name not in seen:
                seen.add(name)
                sources.append((name, metrics))
    return sources


def per_part_statistics(
    units: list[tuple[ExpectedChart, MultiPartScore]],
    config: TokenizerConfig,
    reference: dict,
) -> dict[str, PartStat]:
    """Aggregate per-part model-free metrics and compare them to reference ranges.

    Each part's metrics are computed per unit (like the reference stats are
    computed per sequence) and averaged. Harmonic parts are scored for in-key and
    chord-tone rate against the chart; drums are scored only for groove/timing.
    Each metric is then compared to the ranges of the reference sources that match
    the part's kind.
    """
    tokenizer = Tokenizer(config)
    collected: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[str, int] = defaultdict(int)

    for chart, score in units:
        cfn = _chart_fn(chart, config)
        for part, notes in score.parts.items():
            if not notes:
                continue
            counts[part] += 1
            onsets = list(iter_onsets(tokenizer.encode(list(notes)), config))
            harmonic = part in HARMONIC_PARTS
            res = model_free_metrics(
                onsets,
                config,
                key=chart.key if harmonic else None,
                chart=cfn if harmonic else None,
            )
            for name, metric in res.items():
                if metric.applicable and metric.value is not None:
                    collected[part][name].append(metric.value)

    by_kind = _reference_by_kind(reference)
    stats: dict[str, PartStat] = {}
    for part, metric_values in collected.items():
        means = {name: sum(vals) / len(vals) for name, vals in metric_values.items() if vals}
        sources = _part_reference_sources(part, by_kind)
        comparisons: dict[str, dict] = {}
        for name, value in means.items():
            entries = []
            for src_name, src_metrics in sources:
                rng = src_metrics.get(name)
                if rng and "low" in rng and "high" in rng:
                    entries.append(
                        {
                            "source": src_name,
                            "low": rng["low"],
                            "high": rng["high"],
                            "within": rng["low"] <= value <= rng["high"],
                        }
                    )
            if entries:
                comparisons[name] = {"value": value, "ranges": entries}
        stats[part] = PartStat(
            part=part,
            kind_sources=[name for name, _ in sources],
            metrics=means,
            comparisons=comparisons,
            sequence_count=counts[part],
        )
    return stats


@dataclass
class RealPairStats:
    """Per-part harmonic/groove ranges measured on the real-pair test subsets.

    The real rhythm-section ranges DEL5 compares the band against, computed from
    the real-source stage_c test split (FiloBass, JazzSAMBA, Groove). ``by_source``
    gives the per-source, per-part metric summaries (mean and a 10-90 percentile
    range) the real players produce; ``reference`` is the same ranges in the
    reference file's shape, keyed ``<source>:<part>`` and tagged with each part's
    kind, so :func:`per_part_statistics` can compare a band's output against them
    by kind exactly as it does the committed reference. These are real numbers and
    are reported separately: they are never mixed with the stub band's output or
    with synthetic-chart numbers.

    The aligned real stems carry no chord track, so their harmonic (chord-tone)
    agreement cannot be measured directly. When a charted real subset is supplied
    (FiloBass MusicXML), its bass harmonic agreement is folded in as a
    ``chord_tone_rate`` range on the charted source's harmonic part, so the real
    harmonic-agreement reference exists. ``harmonic_sources`` names the sources a
    harmonic range came from and ``groove_only_sources`` those that contribute
    groove statistics only (for example Groove drums, which have no harmony), per
    the DEL5 missing-source/available-ranges rule.
    """

    dataset_path: str
    sources: list[str]
    missing: list[str]
    sequence_counts: dict[str, int]
    real_sequences: int
    skipped_synthetic: int
    by_source: dict
    reference: dict
    harmonic_sources: list[str] = field(default_factory=list)
    groove_only_sources: list[str] = field(default_factory=list)
    harmonic: dict = field(default_factory=dict)


def _real_chart_fn(chords: dict[int, str], config: TokenizerConfig) -> Chart:
    """A chart over a real sequence's own embedded CHORD tokens (by beat)."""
    spb = config.steps_per_beat

    def fn(onset) -> frozenset[int] | None:
        label = chords.get(onset.step // spb)
        if not label:
            return None
        try:
            return chord_pitch_classes(label)
        except ValueError:
            return None

    return fn


def _read_real_pair_records(path: Path) -> list[dict]:
    """Read the per-sequence records (source/synthetic tags) beside a dataset.

    The multi-part dataset builder writes ``records.jsonl`` alongside the
    ``sequences.jsonl`` it tags, one record per sequence in the same order. When
    the file is absent every sequence is treated as an untagged real pair.
    """
    records_path = path / "records.jsonl"
    if not records_path.exists():
        return []
    out: list[dict] = []
    for line in records_path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _match_source_key(collected: dict, source: str) -> str:
    """The existing collected source key matching ``source`` (case-insensitive).

    So a charted harmonic range folds into the same source the dataset already
    carries (for example dataset ``"filobass"`` and charted ``"filobass"``),
    rather than splitting one real source across two keys. Returns ``source``
    unchanged when nothing matches.
    """
    lower = source.lower()
    for key in collected:
        if key.lower() == lower:
            return key
    return source


def real_pair_statistics(
    dataset_path: str | Path,
    *,
    filobass_charts_path: str | Path | None = None,
    filobass_limit: int | None = None,
) -> RealPairStats:
    """Measure the real rhythm-section ranges over a real-pair test subset.

    Reads the real-source stage_c test split (an ``accompanist-idseq-v1``
    multi-part dataset with a ``records.jsonl`` tagging each sequence's source and
    synthetic flag), keeps only the real pairs, decodes each to its parts, and
    summarises each part's chord-tone agreement and groove/timing statistics per
    source into mean-and-range entries. Harmonic agreement is scored against each
    sequence's own embedded chord track when it has one (the real key labels are
    not stored, so in-key rate is not computed).

    The aligned real stems carry no chord track, so when ``filobass_charts_path``
    is given the FiloBass bass harmonic agreement is measured from its charted
    MusicXML scores (:func:`accompanist.eval.real_harmony.filobass_harmonic_agreement`)
    and folded in as a ``chord_tone_rate`` range on the FiloBass bass part, so the
    real harmonic-agreement reference exists. The result carries both the
    per-source tables (what the real players do) and a reference-shaped map for
    comparing a band's output against these ranges by kind.
    """
    path = Path(dataset_path)
    dataset = read_dataset(path)
    config = dataset.config
    records = _read_real_pair_records(path)
    tokenizer = Tokenizer(config)

    # source -> part -> metric -> list of per-sequence values
    collected: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    sequence_counts: dict[str, int] = defaultdict(int)
    real_sequences = 0
    skipped_synthetic = 0

    for i, ids in enumerate(dataset.sequences):
        record = records[i] if i < len(records) else {}
        if record.get("synthetic"):
            skipped_synthetic += 1
            continue
        real_sequences += 1
        source = str(record.get("source") or "unknown")
        sequence_counts[source] += 1
        score = tokenizer.decode_parts_ids(list(ids))
        cfn = _real_chart_fn(score.chords, config)
        for part, notes in score.parts.items():
            if not notes:
                continue
            onsets = list(iter_onsets(tokenizer.encode(list(notes)), config))
            harmonic = part in HARMONIC_PARTS
            res = model_free_metrics(
                onsets, config, key=None, chart=cfn if harmonic else None
            )
            for name, metric in res.items():
                if metric.applicable and metric.value is not None:
                    collected[source][part][name].append(metric.value)

    # A charted real subset supplies the real harmonic-agreement range the aligned
    # stems cannot. Fold its per-track chord-tone rates into the charted source's
    # harmonic part so they summarise and compare like any other real range.
    harmonic_detail: dict[str, dict] = {}
    if filobass_charts_path is not None:
        agreement = filobass_harmonic_agreement(filobass_charts_path, limit=filobass_limit)
        if agreement.rates:
            src_key = _match_source_key(collected, agreement.source)
            collected[src_key][agreement.part][HARMONIC_METRIC].extend(agreement.rates)
            harmonic_detail[src_key] = {
                "part": agreement.part,
                "tracks": agreement.tracks,
                "judged_notes": agreement.judged_notes,
                "data_dir": agreement.data_dir,
                "rated_tracks": len(agreement.rates),
            }

    by_source: dict[str, dict] = {}
    reference_sources: dict[str, dict] = {}
    for source, parts in collected.items():
        by_source[source] = {}
        for part, metric_values in parts.items():
            summaries = {
                name: summarize(vals) for name, vals in metric_values.items() if vals
            }
            if not summaries:
                continue
            by_source[source][part] = summaries
            src_name = f"{source}:{part}"
            reference_sources[src_name] = {
                "name": src_name,
                "kind": PART_SOURCE_KIND.get(part, ""),
                "metrics": summaries,
            }

    # A source is present if it produced any statistics, from the dataset or from
    # the charted harmonic subset (FiloBass is available even when only its charts
    # are read). The DEL5 missing-source rule reports the rest.
    present_lower = {s.lower() for s in sequence_counts}
    present_lower |= {s.lower() for s in harmonic_detail}
    missing = [s for s in REAL_PAIR_SOURCES if s.lower() not in present_lower]

    harmonic_sources = sorted(
        source
        for source, parts in by_source.items()
        if any(HARMONIC_METRIC in summaries for summaries in parts.values())
    )
    groove_only_sources = sorted(
        source
        for source, parts in by_source.items()
        if all(HARMONIC_METRIC not in summaries for summaries in parts.values())
    )
    reference = {"schema": "accompanist-real-pair-stats/v1", "sources": reference_sources}

    return RealPairStats(
        dataset_path=str(path),
        sources=sorted(sequence_counts),
        missing=missing,
        sequence_counts=dict(sequence_counts),
        real_sequences=real_sequences,
        skipped_synthetic=skipped_synthetic,
        by_source=by_source,
        reference=reference,
        harmonic_sources=harmonic_sources,
        groove_only_sources=groove_only_sources,
        harmonic=harmonic_detail,
    )


def _responsiveness_chart(
    key: Key, performer_beats: float, config: TokenizerConfig
) -> ExpectedChart:
    """A ii-V-I context sized to cover a responsiveness stimulus."""
    chart = STANDARD_CHARTS["ii_V_I"]
    bars_needed = max(1, math.ceil((performer_beats + config.beats_per_bar) / config.beats_per_bar))
    choruses = max(1, math.ceil(bars_needed / chart.bars_per_chorus))
    labels = tuple(chart_bar_names(chart, key.tonic))
    return ExpectedChart(
        name="ii_V_I",
        key_pc=key.tonic,
        mode="major",
        choruses=choruses,
        bars_per_chorus=chart.bars_per_chorus,
        bar_labels=labels,
    )


def band_responsiveness(
    model: BandAccompanist, config: TokenizerConfig, key: Key
) -> dict:
    """Measure the band's reaction to the performer, per part, over DEL6 stimuli.

    For each applicable stimulus the band plays twice -- once for the real
    performer and once for a control in which the pre-change behaviour continues
    -- over a fixed harmonic context. A part's reaction lag is the beats from the
    change to the first onset that differs between the two runs (the DEL6
    definition, applied per part). A stimulus counts as responded-to when some
    part reacts within one bar.
    """
    performances = {p.name: p for p in scripted_performances(key)}
    threshold = max_reaction_lag_beats(config)
    per_stimulus: dict[str, dict] = {}
    responded_count = 0

    for name in RESPONSIVENESS_STIMULI:
        perf = performances.get(name)
        if perf is None:
            continue
        notes = list(perf.notes)
        cp = change_point(name, notes, config)
        span = max((n.end for n in notes), default=0.0)
        chart = _responsiveness_chart(key, span, config)
        control = control_performer(notes, cp, config)
        actual_score = model.accompany_chart(chart, config, notes)
        control_score = model.accompany_chart(chart, config, control)

        parts: dict[str, dict] = {}
        stimulus_responded = False
        for part in sorted(set(actual_score.parts) | set(control_score.parts)):
            lag = reaction_lag(
                actual_score.parts.get(part, []),
                control_score.parts.get(part, []),
                cp,
            )
            responded = lag is not None
            passed = responded and lag <= threshold + 1e-9
            parts[part] = {"lag_beats": lag, "responded": responded, "passed": passed}
            if passed:
                stimulus_responded = True
        if stimulus_responded:
            responded_count += 1
        per_stimulus[name] = {
            "change_beat": cp,
            "responded": stimulus_responded,
            "parts": parts,
        }

    total = len(per_stimulus)
    return {
        "stimuli": per_stimulus,
        "responded": responded_count,
        "total": total,
        "threshold_beats": threshold,
        "responded_fraction": (responded_count / total) if total else None,
        "passed": total > 0 and responded_count == total,
    }


@dataclass
class M2EvaluationResult:
    """The outcome of an M2 evaluation run and where it was written."""

    form: FormResult
    parts: dict[str, PartStat]
    responsiveness: dict
    record: RunRecord
    report_path: Path
    provenance: dict
    real_pairs: RealPairStats | None = None
    real_pair_parts: dict[str, PartStat] = field(default_factory=dict)


def _headline_metrics(
    form: FormResult, parts: dict[str, PartStat], responsiveness: dict
) -> dict[str, float | None]:
    flat: dict[str, float | None] = {
        "form.chord_position_error_rate": form.chord_position_error_rate,
        "form.chord_tone_agreement": form.chord_tone_agreement,
        "form.form_error_rate": form.form_error_rate,
        "responsiveness.responded_fraction": responsiveness.get("responded_fraction"),
    }
    for part, stat in parts.items():
        for name, value in stat.metrics.items():
            flat[f"part.{part}.{name}"] = value
    return flat


def _decoded_bars(score: MultiPartScore, bpb: int) -> int:
    """How many bars the band actually produced, from its forced chord markers.

    The decoder emits a chord marker on every beat of every bar it decodes, so
    the highest chord beat gives the number of bars realized -- which is capped
    below the chart's full length when a trained band's ``max_bars`` bites.
    """
    beats = [int(b) for b in score.chords]
    if not beats:
        onsets = [n.start for notes in score.parts.values() for n in notes]
        if not onsets:
            return 0
        return int(max(onsets)) // bpb + 1
    return max(beats) // bpb + 1


def _scan_coverage(
    units: list[tuple[ExpectedChart, MultiPartScore]],
    config: TokenizerConfig,
    choruses: int,
    max_decode_bars: int | None,
) -> dict:
    """Realized coverage of the form/chord-position scan.

    Records, per progression type and overall, how many bars and choruses were
    actually decoded and judged against how many were requested, so the report
    states the representative sample honestly rather than claiming the full
    ``choruses`` figure when a trained-band decode cap shortened it.
    """
    bpb = config.beats_per_bar
    per_chart: dict[str, dict] = {}
    decoded_total = requested_total = 0
    for chart, score in units:
        decoded = _decoded_bars(score, bpb)
        requested = chart.bars_per_chorus * choruses
        decoded_total += decoded
        requested_total += requested
        slot = per_chart.setdefault(
            chart.name,
            {
                "keys": 0,
                "bars_per_chorus": chart.bars_per_chorus,
                "requested_choruses": choruses,
                "decoded_bars_min": decoded,
                "decoded_bars_max": decoded,
            },
        )
        slot["keys"] += 1
        slot["decoded_bars_min"] = min(slot["decoded_bars_min"], decoded)
        slot["decoded_bars_max"] = max(slot["decoded_bars_max"], decoded)
    for slot in per_chart.values():
        bpc = slot["bars_per_chorus"]
        slot["decoded_choruses_min"] = round(slot["decoded_bars_min"] / bpc, 3)
        slot["decoded_choruses_max"] = round(slot["decoded_bars_max"] / bpc, 3)
    return {
        "requested_choruses_per_unit": choruses,
        "max_decode_bars": max_decode_bars,
        "units": len(units),
        "decoded_bars_total": decoded_total,
        "requested_bars_total": requested_total,
        "fully_decoded": decoded_total >= requested_total,
        "per_chart": per_chart,
    }


def _provenance(
    reference: dict,
    choruses: int,
    chart_names: list[str],
    n_keys: int,
    coverage: dict,
    real_pairs: RealPairStats | None = None,
    decode: dict | None = None,
) -> dict:
    present = sorted(
        {src.get("name", key) for key, src in reference.get("sources", {}).items()}
    )
    missing = [
        s
        for s in DEL5_RHYTHM_SOURCES
        if not any(s.lower() in name.lower() for name in present)
    ]
    decoded_bars = coverage["decoded_bars_total"]
    requested_bars = coverage["requested_bars_total"]
    if coverage["fully_decoded"]:
        realized = (
            f"full requested coverage decoded ({decoded_bars} bars over "
            f"{coverage['units']} units)"
        )
    else:
        realized = (
            f"representative sample: {decoded_bars} of {requested_bars} requested "
            f"bars decoded over {coverage['units']} units (trained-net decode cap "
            f"max_decode_bars={coverage['max_decode_bars']}); every decoded beat is "
            f"judged, only the chorus coverage is reduced"
        )
    prov = {
        "form_material": (
            f"standard-chart renders (exact): {len(chart_names)} progression "
            f"types x {n_keys} keys x {choruses} choruses requested; {realized}"
        ),
        "scan_coverage": coverage,
        "responsiveness_material": "DEL6 scripted stimuli",
        "reference_sources_present": present,
        "del5_rhythm_sources_missing": missing,
        "counts_as_progress": True,
        "synthetic_only_note": (
            "No synthetic-only (e.g. Weimar-over-MMA) numbers are included; such "
            "numbers must be reported separately and never counted as DEL5 progress."
        ),
    }
    if decode is not None:
        prov["decode"] = decode
    if real_pairs is not None:
        prov["real_pairs"] = {
            "dataset": real_pairs.dataset_path,
            "sources_present": real_pairs.sources,
            "real_pair_sources_missing": real_pairs.missing,
            "real_sequences": real_pairs.real_sequences,
            "skipped_synthetic": real_pairs.skipped_synthetic,
            "harmonic_sources": real_pairs.harmonic_sources,
            "groove_only_sources": real_pairs.groove_only_sources,
            "harmonic_detail": real_pairs.harmonic,
            "note": (
                "Real rhythm-section ranges from the stage_c real-source test "
                "subsets; the band's per-part output is compared against them "
                "separately and never conflated with the stub/synthetic numbers. "
                "Harmonic agreement comes from the charted sources named in "
                "harmonic_sources; the rest contribute groove statistics only "
                "(DEL5 missing-source/available-ranges rule)."
            ),
        }
    return prov


def evaluate_m2_checkpoint(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    history_path: str | Path,
    *,
    chart_names: list[str] | None = None,
    key_pcs: list[int] | None = None,
    choruses: int = 100,
    reference_path: str | Path | None = None,
    real_pairs_path: str | Path | None = None,
    filobass_charts_path: str | Path | None = None,
    max_decode_bars: int | None = None,
    decode_seed: int = 0,
    greedy_decode: bool = False,
) -> M2EvaluationResult:
    """Evaluate one M2 band checkpoint and write the three-group report.

    Builds the expected charts (progression types x keys x choruses), drives the
    checkpoint's band over each and over the DEL6 responsiveness stimuli, scores
    the three groups, writes ``report.md`` and ``metrics.json`` under
    ``out_dir/<run_id>`` and appends a line to ``history_path`` so runs compare.

    ``max_decode_bars`` caps how many bars a trained band decodes per unit, so the
    form/chord-position scan over the standard charts stays tractable (the
    trained-net decode is slow). The correctness check is unchanged -- every
    decoded beat is judged -- only the coverage shrinks, and the realized coverage
    (bars and choruses actually decoded) is recorded in the report. A
    representative sample across progression types and keys is chosen through
    ``chart_names``/``key_pcs``.

    The band decode is the de-degenerated rule (seeded sampling of the structural
    and rhythmic choices with a per-part onset-density floor; pitch greedy). It is
    reproducible: ``decode_seed`` fixes the sampling, and the seed and decode
    parameters are recorded in the report and metrics. ``greedy_decode`` selects
    the original argmax decode instead, for a before/after comparison.

    When ``real_pairs_path`` points at a real-source stage_c test subset, the real
    rhythm-section ranges are measured from it (FiloBass/JazzSAMBA/Groove) and the
    band's per-part output is compared against those real ranges in a separate
    section. ``filobass_charts_path`` adds the real harmonic-agreement range from
    the charted FiloBass scores, which the aligned stems cannot supply. These real
    numbers are reported apart and never conflated with the committed-reference or
    synthetic-chart numbers.
    """
    ckpt = load_band_checkpoint(checkpoint_path)
    config = ckpt.config
    reference = load_reference(reference_path)

    if max_decode_bars is not None and hasattr(ckpt.model, "max_bars"):
        ckpt.model.max_bars = max(1, int(max_decode_bars))
    decode_info: dict | None = None
    if hasattr(ckpt.model, "greedy"):
        model = ckpt.model
        if greedy_decode:
            model.greedy = True
        model.seed = int(decode_seed)
        decode_info = {
            "mode": "greedy" if model.greedy else "sampling",
            "seed": int(model.seed),
            "temperature": float(getattr(model, "temperature", 1.0)),
            "top_k": int(getattr(model, "top_k", 0)),
            "sample_pitch": bool(getattr(model, "sample_pitch", False)),
            "min_onsets_per_bar": float(getattr(model, "min_onsets_per_bar", 0.0)),
            "note": (
                "Band decode rule: structural/rhythmic choices sampled from the "
                "model's grammar-restricted distribution (seeded), pitch greedy "
                "unless sample_pitch, and a per-part minimum onset-density floor; "
                "a fixed seed reproduces the decode. Greedy mode is the original "
                "argmax decode, for comparison."
            ),
        }

    expectations = standard_chart_expectations(chart_names, key_pcs, choruses)
    units: list[tuple[ExpectedChart, MultiPartScore]] = []
    form_results: list[tuple[ExpectedChart, FormResult]] = []
    for chart in expectations:
        score = ckpt.model.accompany_chart(chart, config, None)
        units.append((chart, score))
        form_results.append((chart, form_chord_position_error(score, chart, config)))

    form = _aggregate_form(form_results)
    coverage = _scan_coverage(units, config, choruses, max_decode_bars)
    parts = per_part_statistics(units, config, reference)
    resp_key = ckpt.key or Key(0, "major")
    responsiveness = band_responsiveness(ckpt.model, config, resp_key)

    real_pairs: RealPairStats | None = None
    real_pair_parts: dict[str, PartStat] = {}
    if real_pairs_path is not None:
        real_pairs = real_pair_statistics(
            real_pairs_path, filobass_charts_path=filobass_charts_path
        )
        real_pair_parts = per_part_statistics(units, config, real_pairs.reference)

    names_used = sorted({c.name for c in expectations})
    n_keys = len({c.key_pc for c in expectations})
    provenance = _provenance(
        reference, choruses, names_used, n_keys, coverage, real_pairs, decode_info
    )

    run_id = f"{ckpt.name}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S-%f')}"
    record = RunRecord(
        run_id=run_id,
        timestamp=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        checkpoint=str(Path(checkpoint_path)),
        key=str(resp_key),
        metrics=_headline_metrics(form, parts, responsiveness),
        details={
            "units": form.units,
            "choruses": choruses,
            "progression_types": names_used,
            "keys": n_keys,
        },
    )

    history = load_history(history_path)
    previous = history[-1] if history else None
    report = render_m2_report(
        record, form, parts, responsiveness, provenance, previous, real_pairs, real_pair_parts
    )

    out = Path(out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.json"
    metrics_path.write_text(
        _metrics_json(
            record, form, parts, responsiveness, provenance, real_pairs, real_pair_parts
        )
    )
    report_path = out / "report.md"
    report_path.write_text(report)
    append_history(history_path, record)

    return M2EvaluationResult(
        form=form,
        parts=parts,
        responsiveness=responsiveness,
        record=record,
        report_path=report_path,
        provenance=provenance,
        real_pairs=real_pairs,
        real_pair_parts=real_pair_parts,
    )


def _metrics_json(
    record: RunRecord,
    form: FormResult,
    parts: dict[str, PartStat],
    responsiveness: dict,
    provenance: dict,
    real_pairs: RealPairStats | None = None,
    real_pair_parts: dict[str, PartStat] | None = None,
) -> str:
    payload = {
        "run": record.to_dict(),
        "provenance": provenance,
        "form": {
            "chord_position_error_rate": form.chord_position_error_rate,
            "chord_tone_agreement": form.chord_tone_agreement,
            "form_error_rate": form.form_error_rate,
            "judged_beats": form.judged_beats,
            "choruses": form.choruses,
            "units": form.units,
            "per_chart": form.per_chart,
        },
        "parts": {
            part: {
                "metrics": stat.metrics,
                "comparisons": stat.comparisons,
                "reference_sources": stat.kind_sources,
                "sequence_count": stat.sequence_count,
            }
            for part, stat in parts.items()
        },
        "responsiveness": responsiveness,
    }
    if real_pairs is not None:
        payload["real_pairs"] = {
            "dataset": real_pairs.dataset_path,
            "sources": real_pairs.sources,
            "missing": real_pairs.missing,
            "sequence_counts": real_pairs.sequence_counts,
            "real_sequences": real_pairs.real_sequences,
            "skipped_synthetic": real_pairs.skipped_synthetic,
            "harmonic_sources": real_pairs.harmonic_sources,
            "groove_only_sources": real_pairs.groove_only_sources,
            "harmonic_detail": real_pairs.harmonic,
            "ranges": real_pairs.by_source,
            "band_vs_real": {
                part: {
                    "metrics": stat.metrics,
                    "comparisons": stat.comparisons,
                    "reference_sources": stat.kind_sources,
                }
                for part, stat in (real_pair_parts or {}).items()
            },
        }
    return json.dumps(payload, indent=2) + "\n"


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _delta(current: float | None, previous: RunRecord | None, key: str) -> str:
    if previous is None or current is None:
        return ""
    prev = previous.metrics.get(key)
    if prev is None:
        return ""
    return f" (Δ {current - prev:+.4f})"


def render_m2_report(
    record: RunRecord,
    form: FormResult,
    parts: dict[str, PartStat],
    responsiveness: dict,
    provenance: dict,
    previous: RunRecord | None,
    real_pairs: RealPairStats | None = None,
    real_pair_parts: dict[str, PartStat] | None = None,
) -> str:
    lines: list[str] = []
    lines.append(f"# M2 evaluation report: {record.run_id}")
    lines.append("")
    lines.append(f"- Checkpoint: `{record.checkpoint}`")
    lines.append(f"- Run at: {record.timestamp}")
    if previous is not None:
        lines.append(f"- Previous run: `{previous.run_id}` ({previous.timestamp})")
    else:
        lines.append("- Previous run: none found")
    lines.append("")

    lines.append("## Provenance")
    lines.append("")
    lines.append(f"- Form material: {provenance['form_material']}")
    lines.append(f"- Responsiveness material: {provenance['responsiveness_material']}")
    present = ", ".join(provenance["reference_sources_present"]) or "none"
    lines.append(f"- Reference sources present: {present}")
    missing = ", ".join(provenance["del5_rhythm_sources_missing"]) or "none"
    lines.append(f"- DEL5 rhythm sources not found (missing-source rule): {missing}")
    if "decode" in provenance:
        d = provenance["decode"]
        lines.append(
            f"- Band decode: {d['mode']} (seed {d['seed']}, temperature "
            f"{d['temperature']:g}, top_k {d['top_k']}, sample_pitch "
            f"{d['sample_pitch']}, min_onsets_per_bar {d['min_onsets_per_bar']:g})."
        )
    lines.append(f"- {provenance['synthetic_only_note']}")
    if "real_pairs" in provenance:
        rp = provenance["real_pairs"]
        rp_present = ", ".join(rp["sources_present"]) or "none"
        rp_missing = ", ".join(rp["real_pair_sources_missing"]) or "none"
        lines.append(
            f"- Real-pair test subsets: {rp['real_sequences']} real sequences from "
            f"`{rp['dataset']}` (sources: {rp_present}; missing: {rp_missing})."
        )
        lines.append(f"- {rp['note']}")
    lines.append("")

    lines.append("## Group 1 — Form and chord-position (standard-chart renders)")
    lines.append("")
    cov = provenance.get("scan_coverage", {})
    if cov:
        if cov.get("fully_decoded"):
            lines.append(
                f"- Realized coverage: full requested coverage decoded "
                f"({cov['decoded_bars_total']} bars over {cov['units']} units, "
                f"{cov['requested_choruses_per_unit']} choruses/unit)."
            )
        else:
            lines.append(
                f"- Realized coverage: representative sample — "
                f"{cov['decoded_bars_total']} of {cov['requested_bars_total']} "
                f"requested bars decoded over {cov['units']} units "
                f"(decode cap max_decode_bars={cov['max_decode_bars']}). Every "
                f"decoded beat is judged; only the chorus coverage is reduced."
            )
        lines.append("")
    cpe = form.chord_position_error_rate
    lines.append(
        f"- Chord-position error rate: {_fmt(cpe)}"
        f"{_delta(cpe, previous, 'form.chord_position_error_rate')} "
        f"over {form.judged_beats} judged beats, {form.units} charts, "
        f"{form.choruses} choruses each (DEL5 target: 0)."
    )
    lines.append(
        f"- Chord-tone agreement: {_fmt(form.chord_tone_agreement)}"
        f"{_delta(form.chord_tone_agreement, previous, 'form.chord_tone_agreement')}."
    )
    lines.append(
        f"- Form-marker error rate: {_fmt(form.form_error_rate)} "
        f"over {form.form_markers_judged} markers."
    )
    lines.append("")
    if form.per_chart:
        per_cov = (provenance.get("scan_coverage") or {}).get("per_chart", {})
        lines.append(
            "| Progression | Keys | Choruses (req) | Decoded choruses | "
            "Chord-position error | Chord-tone agreement |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for name in sorted(form.per_chart):
            slot = form.per_chart[name]
            cslot = per_cov.get(name, {})
            if cslot:
                lo, hi = cslot["decoded_choruses_min"], cslot["decoded_choruses_max"]
                decoded = f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}"
            else:
                decoded = "n/a"
            lines.append(
                f"| {name} | {slot['keys']} | {slot['choruses']} | {decoded} | "
                f"{_fmt(slot['chord_position_error_rate'])} | "
                f"{_fmt(slot['chord_tone_agreement'])} |"
            )
        lines.append("")

    lines.append("## Group 2 — Per-part harmonic agreement and groove")
    lines.append("")
    if not parts:
        lines.append("No parts produced.")
        lines.append("")
    for part in sorted(parts):
        stat = parts[part]
        srcs = ", ".join(stat.kind_sources) or "none"
        lines.append(f"### {part} (reference: {srcs}; {stat.sequence_count} units)")
        lines.append("")
        lines.append("| Metric | Value | Reference range | Within? |")
        lines.append("| --- | --- | --- | --- |")
        for name in sorted(stat.metrics):
            value = stat.metrics[name]
            comp = stat.comparisons.get(name)
            if comp and comp["ranges"]:
                for rng in comp["ranges"]:
                    ref = f"[{rng['low']:.4f}, {rng['high']:.4f}] ({rng['source']})"
                    verdict = "within" if rng["within"] else "outside"
                    lines.append(f"| {name} | {_fmt(value)} | {ref} | {verdict} |")
            else:
                lines.append(f"| {name} | {_fmt(value)} | — | — |")
        lines.append("")

    lines.append("## Group 3 — Band responsiveness (DEL6 stimuli)")
    lines.append("")
    rf = responsiveness.get("responded_fraction")
    verdict = "PASS" if responsiveness.get("passed") else "FAIL"
    lines.append(
        f"- {verdict}: responded on {responsiveness['responded']}/{responsiveness['total']} "
        f"applicable stimuli (fraction {_fmt(rf)}"
        f"{_delta(rf, previous, 'responsiveness.responded_fraction')}), "
        f"pass criterion ≤ {responsiveness['threshold_beats']:.2f} beats."
    )
    lines.append("")
    lines.append("| Stimulus | Part | Reaction lag (beats) | Responded | Passed |")
    lines.append("| --- | --- | --- | --- | --- |")
    for sname in sorted(responsiveness["stimuli"]):
        sdata = responsiveness["stimuli"][sname]
        for part in sorted(sdata["parts"]):
            pdata = sdata["parts"][part]
            lag = "n/a" if pdata["lag_beats"] is None else f"{pdata['lag_beats']:.2f}"
            lines.append(
                f"| {sname} | {part} | {lag} | "
                f"{'yes' if pdata['responded'] else 'no'} | "
                f"{'yes' if pdata['passed'] else 'no'} |"
            )
    lines.append("")

    if real_pairs is not None:
        lines.extend(_render_real_pairs(real_pairs, real_pair_parts or {}))
    return "\n".join(lines)


def _render_real_pairs(
    real_pairs: RealPairStats, real_pair_parts: dict[str, PartStat]
) -> list[str]:
    """Render the real-pair section: the real ranges, then the band's comparison.

    These are real numbers from the real-source test subsets, kept apart from the
    standard-chart (Group 1/2) and stub/synthetic numbers above.
    """
    lines: list[str] = []
    lines.append("## Real-pair test subsets — real rhythm-section ranges (DEL5)")
    lines.append("")
    counts = ", ".join(
        f"{src} ({n})" for src, n in sorted(real_pairs.sequence_counts.items())
    )
    lines.append(
        f"- Measured on {real_pairs.real_sequences} real sequences: {counts or 'none'} "
        f"(skipped {real_pairs.skipped_synthetic} synthetic)."
    )
    lines.append(
        "- These are the real ranges; the band's per-part output is compared "
        "against them below. The authoritative DEL5 verdict is produced next "
        "cycle on the stage_c fine-tuned checkpoint, not on this one."
    )
    harm = ", ".join(real_pairs.harmonic_sources) or "none"
    groove_only = ", ".join(real_pairs.groove_only_sources) or "none"
    lines.append(
        f"- Harmonic (chord-tone) agreement range from: {harm}. Groove-only "
        f"sources (no harmony measured): {groove_only} (DEL5 "
        f"missing-source/available-ranges rule)."
    )
    if real_pairs.harmonic:
        for src, detail in sorted(real_pairs.harmonic.items()):
            lines.append(
                f"- {src} harmonic agreement from {detail['rated_tracks']} charted "
                f"{detail['part']} tracks ({detail['judged_notes']} judged notes)."
            )
    lines.append("")
    lines.append("### Real ranges by source and part")
    lines.append("")
    if not real_pairs.by_source:
        lines.append("No real-pair statistics produced.")
        lines.append("")
    for source in sorted(real_pairs.by_source):
        for part in sorted(real_pairs.by_source[source]):
            summaries = real_pairs.by_source[source][part]
            lines.append(f"#### {source} / {part}")
            lines.append("")
            lines.append("| Metric | Mean | Range (10–90 pct) | n |")
            lines.append("| --- | --- | --- | --- |")
            for name in sorted(summaries):
                s = summaries[name]
                lines.append(
                    f"| {name} | {_fmt(s['mean'])} | "
                    f"[{s['low']:.4f}, {s['high']:.4f}] | {s['n']} |"
                )
            lines.append("")

    lines.append("### Band output vs the real ranges")
    lines.append("")
    if not real_pair_parts:
        lines.append("No band parts to compare.")
        lines.append("")
        return lines
    for part in sorted(real_pair_parts):
        stat = real_pair_parts[part]
        srcs = ", ".join(stat.kind_sources) or "none"
        lines.append(f"#### {part} (real ranges: {srcs})")
        lines.append("")
        lines.append("| Metric | Band value | Real range | Within? |")
        lines.append("| --- | --- | --- | --- |")
        for name in sorted(stat.metrics):
            value = stat.metrics[name]
            comp = stat.comparisons.get(name)
            if comp and comp["ranges"]:
                for rng in comp["ranges"]:
                    ref = f"[{rng['low']:.4f}, {rng['high']:.4f}] ({rng['source']})"
                    verdict = "within" if rng["within"] else "outside"
                    lines.append(f"| {name} | {_fmt(value)} | {ref} | {verdict} |")
            else:
                lines.append(f"| {name} | {_fmt(value)} | — | — |")
        lines.append("")
    return lines
