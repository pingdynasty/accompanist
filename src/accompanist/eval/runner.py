"""Orchestrate an evaluation run.

Load a checkpoint, accompany each scripted performance, tokenize the model's
output with the project tokenizer (so the metrics read the same grid and
vocabulary the rest of the system uses), compute the model-free metrics on the
combined output, and write the report and history.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

from accompanist.tokenizer import Note, Tokenizer

from .metrics import MetricResult, constant_chart, model_free_metrics
from .model import Checkpoint, load_checkpoint
from .reference import load_reference, reference_baseline
from .report import RunRecord, load_baseline, write_outputs
from .responsiveness import responsiveness
from .scripted import scripted_performances
from .sequences import OnsetEvent, iter_onsets
from .theory import chord_pitch_classes

__all__ = ["evaluate_checkpoint", "EvaluationResult"]


class EvaluationResult:
    """The outcome of an evaluation run: the results map and where it was written."""

    def __init__(
        self,
        results: dict[str, MetricResult],
        record: RunRecord,
        report_path: Path,
    ) -> None:
        self.results = results
        self.record = record
        self.report_path = report_path


def _run_id(checkpoint_name: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    return f"{checkpoint_name}-{stamp}"


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    history_path: str | Path,
    baseline_path: str | Path | None = None,
    context_window: int | None = None,
) -> EvaluationResult:
    ckpt = load_checkpoint(checkpoint_path, context_window=context_window)
    onsets = _collect_onsets(ckpt)

    chart = None
    if ckpt.chord_label:
        chart = constant_chart(chord_pitch_classes(ckpt.chord_label))

    results = model_free_metrics(onsets, ckpt.config, key=ckpt.key, chart=chart)
    if ckpt.key is not None:
        results["responsiveness"] = responsiveness(
            ckpt.model, ckpt.config, ckpt.key, per_stimulus=True
        )

    n_performances = len(scripted_performances(ckpt.key)) if ckpt.key else 0
    run_id = _run_id(ckpt.name)
    record = RunRecord(
        run_id=run_id,
        timestamp=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        checkpoint=str(Path(checkpoint_path)),
        key=str(ckpt.key) if ckpt.key else None,
        metrics={name: res.value for name, res in results.items()},
        details={"onsets": len(onsets), "performances": n_performances},
    )
    baseline = (
        load_baseline(baseline_path)
        if baseline_path is not None
        else reference_baseline(load_reference())
    )
    report_path = write_outputs(
        Path(out_dir) / run_id, record, results, baseline, history_path
    )
    return EvaluationResult(results, record, report_path)


def _collect_onsets(ckpt: Checkpoint) -> list[OnsetEvent]:
    """Accompany each performance and lay the outputs end-to-end on whole bars.

    Performances are concatenated on one continuous timeline so bar-based
    statistics (note density, swing) count every bar once, rather than every
    performance restarting at bar zero.
    """
    tokenizer = Tokenizer(ckpt.config)
    beats_per_bar = ckpt.config.beats_per_bar
    performances = scripted_performances(ckpt.key) if ckpt.key else []
    combined: list[Note] = []
    cursor = 0.0
    for perf in performances:
        accompaniment = ckpt.model.accompany(list(perf.notes), ckpt.config)
        if not accompaniment:
            continue
        combined.extend(
            Note(n.pitch, n.velocity, n.start + cursor, n.end + cursor, n.voice)
            for n in accompaniment
        )
        span = max(n.end for n in accompaniment)
        bars = max(1, math.ceil(span / beats_per_bar))
        cursor += bars * beats_per_bar
    if not combined:
        return []
    tokens = tokenizer.encode(combined)
    return list(iter_onsets(tokens, ckpt.config))
