"""Tests for the reference statistics on small in-repo material.

These run offline with no ``$DATA_DIR``: the stats-computation function is
exercised on a handful of sequences tokenised in the test, and the default
baseline wiring is checked against the committed reference file.
"""

import json
from pathlib import Path

import pytest

from accompanist.eval import (
    evaluate_checkpoint,
    load_reference,
    reference_baseline,
    source_statistics,
    summarize,
)
from accompanist.eval.metrics import constant_chart
from accompanist.eval.theory import Key, chord_pitch_classes
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig

FIXTURE_CHECKPOINT = Path(__file__).parent / "fixtures" / "stub_checkpoint"


def _tokenize(notes, config):
    return Tokenizer(config).encode(list(notes))


def _c_major_sequences(config):
    """A few short monophonic lines in C major, mostly on chord tones."""
    lines = [
        [Note(60, 80, 0.0, 0.5), Note(64, 80, 1.0, 1.5), Note(67, 80, 2.0, 2.5)],
        [Note(60, 80, 0.0, 0.5), Note(62, 80, 1.0, 1.5), Note(67, 80, 2.0, 2.5)],
        [Note(64, 80, 0.0, 0.5), Note(67, 80, 1.0, 1.5), Note(72, 80, 2.0, 2.5)],
    ]
    return [_tokenize(line, config) for line in lines]


def test_summarize_mean_and_spread():
    summary = summarize([0.0, 0.25, 0.5, 0.75, 1.0])
    assert summary["n"] == 5
    assert summary["mean"] == pytest.approx(0.5)
    assert summary["min"] == pytest.approx(0.0)
    assert summary["max"] == pytest.approx(1.0)
    # 10th/90th percentiles bracket the bulk inside the extremes.
    assert summary["min"] <= summary["low"] <= summary["high"] <= summary["max"]


def test_summarize_single_value():
    summary = summarize([0.3])
    assert summary == {
        "mean": 0.3,
        "low": 0.3,
        "high": 0.3,
        "min": 0.3,
        "max": 0.3,
        "n": 1,
    }


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([])


def test_source_statistics_melodic_fixture():
    config = TokenizerConfig()
    sequences = _c_major_sequences(config)
    key = Key(0, "major")
    chart = constant_chart(chord_pitch_classes("C"))
    stats = source_statistics(
        sequences, config, keys=[key] * len(sequences), charts=[chart] * len(sequences)
    )

    assert stats["sequence_count"] == len(sequences)
    metrics = stats["metrics"]
    # Melodic source: the key and chart enable the tonal metrics.
    assert "in_key_rate" in metrics
    assert "chord_tone_rate" in metrics
    assert "note_density" in metrics
    assert metrics["in_key_rate"]["mean"] == pytest.approx(1.0)
    assert metrics["in_key_rate"]["n"] == len(sequences)
    for summary in metrics.values():
        assert summary["low"] <= summary["mean"] <= summary["high"]


def test_source_statistics_without_key_or_chart_drops_tonal_metrics():
    config = TokenizerConfig()
    sequences = _c_major_sequences(config)
    stats = source_statistics(sequences, config)
    metrics = stats["metrics"]
    # A drums-like source without key or chart reports only groove statistics.
    assert "in_key_rate" not in metrics
    assert "chord_tone_rate" not in metrics
    assert "note_density" in metrics


def test_source_statistics_rejects_misaligned_keys():
    config = TokenizerConfig()
    sequences = _c_major_sequences(config)
    with pytest.raises(ValueError):
        source_statistics(sequences, config, keys=[Key(0, "major")])


def test_committed_reference_is_well_formed():
    reference = load_reference()
    assert reference["default_baseline_source"] in reference["sources"]
    for source in reference["sources"].values():
        assert source["sequence_count"] >= 1
        for summary in source["metrics"].values():
            assert summary["low"] <= summary["high"]
            assert summary["n"] >= 1


def test_reference_baseline_flattens_default_source():
    reference = load_reference()
    baseline = reference_baseline(reference)
    default = reference["sources"][reference["default_baseline_source"]]["metrics"]
    assert set(baseline) == set(default)
    for name, entry in baseline.items():
        assert entry == {"low": default[name]["low"], "high": default[name]["high"]}


def test_reference_baseline_empty_without_default():
    assert reference_baseline({"sources": {}}) == {}
    assert reference_baseline({}) == {}


def test_evaluation_uses_committed_reference_by_default(tmp_path):
    out = tmp_path / "eval"
    result = evaluate_checkpoint(FIXTURE_CHECKPOINT, out_dir=out, history_path=out / "h.jsonl")
    report = result.report_path.read_text()
    # The default baseline is the committed reference, not "none supplied".
    assert "none supplied" not in report

    baseline = reference_baseline(load_reference())
    low = baseline["in_key_rate"]["low"]
    assert f"[{low:.4f}" in report


def test_explicit_baseline_overrides_default(tmp_path):
    out = tmp_path / "eval"
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_text(json.dumps({"in_key_rate": {"low": 0.0, "high": 0.1}}))
    result = evaluate_checkpoint(
        FIXTURE_CHECKPOINT,
        out_dir=out,
        history_path=out / "h.jsonl",
        baseline_path=baseline_file,
    )
    report = result.report_path.read_text()
    # The supplied range, not the committed reference, drives the comparison.
    assert "[0.0000, 0.1000]" in report
