"""Evaluation report and run history.

A run writes a machine-readable ``metrics.json`` and a human-readable
``report.md`` into its output directory, and appends one line to a shared
``history.jsonl`` so later runs can show a trend. The report compares the run
against an optional baseline file (reference values or ranges, produced from
reference data by a later task) and against the most recent previous run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .metrics import MetricResult

__all__ = [
    "RunRecord",
    "load_history",
    "append_history",
    "load_baseline",
    "render_report",
    "write_outputs",
]


@dataclass
class RunRecord:
    """A compact summary of one evaluation run, for the history index."""

    run_id: str
    timestamp: str
    checkpoint: str
    key: str | None
    metrics: dict[str, float | None]
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_history(path: str | Path) -> list[RunRecord]:
    path = Path(path)
    if not path.exists():
        return []
    records: list[RunRecord] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(RunRecord(**json.loads(line)))
    return records


def append_history(path: str | Path, record: RunRecord) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(record.to_dict()) + "\n")


def load_baseline(path: str | Path | None) -> dict:
    """Load a baseline file: ``{metric: {"target": x}}`` or ``{"low","high"}``."""
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _fmt(value: float | None, unit: str = "") -> str:
    if value is None:
        return "n/a"
    suffix = f" {unit}" if unit else ""
    return f"{value:.4f}{suffix}"


def _baseline_cell(name: str, value: float | None, baseline: dict) -> str:
    entry = baseline.get(name)
    if not entry:
        return "—"
    if "low" in entry and "high" in entry:
        low, high = entry["low"], entry["high"]
        ref = f"[{low:.4f}, {high:.4f}]"
        if value is None:
            return ref
        inside = low <= value <= high
        return f"{ref} {'within' if inside else 'outside'}"
    if "target" in entry:
        target = entry["target"]
        if value is None:
            return f"{target:.4f}"
        return f"{target:.4f} (Δ {value - target:+.4f})"
    return "—"


def _previous_cell(name: str, value: float | None, previous: RunRecord | None) -> str:
    if previous is None:
        return "—"
    prev = previous.metrics.get(name)
    if prev is None:
        return "—"
    if value is None:
        return f"{prev:.4f}"
    return f"{prev:.4f} (Δ {value - prev:+.4f})"


def render_report(
    record: RunRecord,
    results: dict[str, MetricResult],
    baseline: dict,
    previous: RunRecord | None,
) -> str:
    lines: list[str] = []
    lines.append(f"# Evaluation report: {record.run_id}")
    lines.append("")
    lines.append(f"- Checkpoint: `{record.checkpoint}`")
    lines.append(f"- Key: {record.key or 'n/a'}")
    lines.append(f"- Run at: {record.timestamp}")
    if previous is not None:
        lines.append(f"- Previous run: `{previous.run_id}` ({previous.timestamp})")
    else:
        lines.append("- Previous run: none found")
    if not baseline:
        lines.append("- Baseline: none supplied (reference ranges not yet available)")
    lines.append("")
    lines.append("| Metric | Value | Baseline | Previous |")
    lines.append("| --- | --- | --- | --- |")
    for name in sorted(results):
        res = results[name]
        value_cell = _fmt(res.value, res.unit) if res.applicable else "n/a"
        lines.append(
            f"| {name} | {value_cell} | "
            f"{_baseline_cell(name, res.value, baseline)} | "
            f"{_previous_cell(name, res.value, previous)} |"
        )
    lines.append("")
    if "responsiveness" in results:
        lines.append(_responsiveness_summary(results["responsiveness"]))
        lines.append("")
    model_dependent = ["prediction_accuracy / NLL", "timing_error"]
    lines.append(
        "Model-dependent metrics not yet implemented: " + ", ".join(model_dependent) + "."
    )
    lines.append("")
    return "\n".join(lines)


def _responsiveness_summary(res: MetricResult) -> str:
    """One line reporting the responsiveness pass/fail and reaction lags."""
    details = res.details or {}
    responded = details.get("responded", 0)
    total = details.get("total", 0)
    verdict = "PASS" if details.get("passed") else "FAIL"
    mean = "n/a" if res.value is None else f"{res.value:.2f}"
    return (
        f"Responsiveness: {verdict} -- responded on {responded}/{total} applicable "
        f"stimuli, mean reaction lag {mean} beats, {_responsiveness_criterion(details)}."
    )


def _responsiveness_criterion(details: dict) -> str:
    """Describe the pass criterion: one bound, or per-stimulus when they differ."""
    stimuli = details.get("stimuli") or {}
    thresholds = {
        name: s.get("threshold_beats")
        for name, s in stimuli.items()
        if s.get("threshold_beats") is not None
    }
    distinct = set(thresholds.values())
    if len(distinct) == 1:
        return f"pass criterion <= {next(iter(distinct)):.2f} beats"
    if not distinct:
        thr = details.get("threshold_beats")
        thr_text = "n/a" if thr is None else f"{thr:.2f}"
        return f"pass criterion <= {thr_text} beats"
    per = ", ".join(
        f"{name} <= {thresholds[name]:.2f}" for name in sorted(thresholds)
    )
    return f"pass criterion per stimulus ({per}) beats"


def write_outputs(
    out_dir: str | Path,
    record: RunRecord,
    results: dict[str, MetricResult],
    baseline: dict,
    history_path: str | Path,
) -> Path:
    """Write metrics.json and report.md, then append to the history index."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    history = load_history(history_path)
    previous = history[-1] if history else None

    metrics_json = {
        "run": record.to_dict(),
        "metrics": {name: res.to_dict() for name, res in results.items()},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_json, indent=2) + "\n")

    report = render_report(record, results, baseline, previous)
    report_path = out_dir / "report.md"
    report_path.write_text(report)

    append_history(history_path, record)
    return report_path
