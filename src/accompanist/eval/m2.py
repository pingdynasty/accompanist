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

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from accompanist.charts import STANDARD_CHARTS, chart_bar_names
from accompanist.tokenizer import MultiPartScore, Tokenizer, TokenizerConfig

from .band import BandAccompanist, load_band_checkpoint
from .metrics import Chart, model_free_metrics
from .reference import load_reference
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
    "DEL5_RHYTHM_SOURCES",
    "standard_chart_expectations",
    "form_chord_position_error",
    "FormResult",
    "per_part_statistics",
    "PartStat",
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


def _provenance(reference: dict, choruses: int, chart_names: list[str], n_keys: int) -> dict:
    present = sorted(
        {src.get("name", key) for key, src in reference.get("sources", {}).items()}
    )
    missing = [
        s
        for s in DEL5_RHYTHM_SOURCES
        if not any(s.lower() in name.lower() for name in present)
    ]
    return {
        "form_material": (
            f"standard-chart renders (exact): {len(chart_names)} progression "
            f"types x {n_keys} keys x {choruses} choruses"
        ),
        "responsiveness_material": "DEL6 scripted stimuli",
        "reference_sources_present": present,
        "del5_rhythm_sources_missing": missing,
        "counts_as_progress": True,
        "synthetic_only_note": (
            "No synthetic-only (e.g. Weimar-over-MMA) numbers are included; such "
            "numbers must be reported separately and never counted as DEL5 progress."
        ),
    }


def evaluate_m2_checkpoint(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    history_path: str | Path,
    *,
    chart_names: list[str] | None = None,
    key_pcs: list[int] | None = None,
    choruses: int = 100,
    reference_path: str | Path | None = None,
) -> M2EvaluationResult:
    """Evaluate one M2 band checkpoint and write the three-group report.

    Builds the expected charts (progression types x keys x choruses), drives the
    checkpoint's band over each and over the DEL6 responsiveness stimuli, scores
    the three groups, writes ``report.md`` and ``metrics.json`` under
    ``out_dir/<run_id>`` and appends a line to ``history_path`` so runs compare.
    """
    ckpt = load_band_checkpoint(checkpoint_path)
    config = ckpt.config
    reference = load_reference(reference_path)

    expectations = standard_chart_expectations(chart_names, key_pcs, choruses)
    units: list[tuple[ExpectedChart, MultiPartScore]] = []
    form_results: list[tuple[ExpectedChart, FormResult]] = []
    for chart in expectations:
        score = ckpt.model.accompany_chart(chart, config, None)
        units.append((chart, score))
        form_results.append((chart, form_chord_position_error(score, chart, config)))

    form = _aggregate_form(form_results)
    parts = per_part_statistics(units, config, reference)
    resp_key = ckpt.key or Key(0, "major")
    responsiveness = band_responsiveness(ckpt.model, config, resp_key)

    names_used = sorted({c.name for c in expectations})
    n_keys = len({c.key_pc for c in expectations})
    provenance = _provenance(reference, choruses, names_used, n_keys)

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
    report = render_m2_report(record, form, parts, responsiveness, provenance, previous)

    out = Path(out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.json"
    metrics_path.write_text(_metrics_json(record, form, parts, responsiveness, provenance))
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
    )


def _metrics_json(
    record: RunRecord,
    form: FormResult,
    parts: dict[str, PartStat],
    responsiveness: dict,
    provenance: dict,
) -> str:
    import json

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
    lines.append(f"- {provenance['synthetic_only_note']}")
    lines.append("")

    lines.append("## Group 1 — Form and chord-position (standard-chart renders)")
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
        lines.append(
            "| Progression | Keys | Choruses | Chord-position error | Chord-tone agreement |"
        )
        lines.append("| --- | --- | --- | --- | --- |")
        for name in sorted(form.per_chart):
            slot = form.per_chart[name]
            lines.append(
                f"| {name} | {slot['keys']} | {slot['choruses']} | "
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
    return "\n".join(lines)
