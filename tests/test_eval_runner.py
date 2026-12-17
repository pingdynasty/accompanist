"""Tests for checkpoint loading, the stub model, and the end-to-end runner."""

import json
from pathlib import Path

import pytest

from accompanist.eval import (
    StubAccompanist,
    evaluate_checkpoint,
    load_checkpoint,
    save_stub_checkpoint,
)
from accompanist.eval.theory import Key
from accompanist.tokenizer import TokenizerConfig

FIXTURE = Path(__file__).parent / "fixtures" / "stub_checkpoint"


def test_fixture_checkpoint_loads():
    ckpt = load_checkpoint(FIXTURE)
    assert ckpt.key == Key(0, "major")
    assert ckpt.chord_label == "C"
    assert isinstance(ckpt.model, StubAccompanist)


def test_fixture_checkpoint_is_tiny():
    assert (FIXTURE / "meta.json").stat().st_size < 1024


def test_unknown_format_rejected(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"format": "pytorch-real-v9"}))
    with pytest.raises(NotImplementedError):
        load_checkpoint(tmp_path)


def test_stub_plays_in_key_chord_tones():
    model = StubAccompanist(key=Key(0, "major"))
    notes = model.accompany([], TokenizerConfig())
    assert notes, "stub should play even against silence"
    c_major = {0, 4, 7}
    assert all((n.pitch % 12) in c_major for n in notes)


def test_evaluate_checkpoint_writes_report_and_history(tmp_path):
    out = tmp_path / "eval"
    history = out / "history.jsonl"
    result = evaluate_checkpoint(FIXTURE, out_dir=out, history_path=history)

    assert result.report_path.exists()
    report = result.report_path.read_text()
    assert "Evaluation report" in report
    assert "in_key_rate" in report

    metrics_json = json.loads((result.report_path.parent / "metrics.json").read_text())
    assert metrics_json["metrics"]["in_key_rate"]["value"] == pytest.approx(1.0)

    assert history.exists()
    assert len(history.read_text().splitlines()) == 1


def test_second_run_compares_against_previous(tmp_path):
    out = tmp_path / "eval"
    history = out / "history.jsonl"
    evaluate_checkpoint(FIXTURE, out_dir=out, history_path=history)
    second = evaluate_checkpoint(FIXTURE, out_dir=out, history_path=history)

    assert len(history.read_text().splitlines()) == 2
    report = second.report_path.read_text()
    assert "Previous run:" in report
    # The previous-run column carries a delta against the earlier run.
    assert "Δ" in report


def test_baseline_within_and_outside(tmp_path):
    out = tmp_path / "eval"
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "in_key_rate": {"low": 0.9, "high": 1.0},
                "note_density": {"low": 2.0, "high": 6.0},
            }
        )
    )
    result = evaluate_checkpoint(
        FIXTURE, out_dir=out, history_path=out / "history.jsonl", baseline_path=baseline
    )
    report = result.report_path.read_text()
    assert "within" in report
    assert "outside" in report


def test_save_stub_checkpoint_roundtrips(tmp_path):
    path = save_stub_checkpoint(tmp_path / "ck", Key(7, "minor"), chord="Gm")
    ckpt = load_checkpoint(path)
    assert ckpt.key == Key(7, "minor")
    assert ckpt.chord_label == "Gm"
