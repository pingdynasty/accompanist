"""Tests for the M2 (DEL5) evaluation: band, form/chord-position, per-part, responsiveness.

All fixtures are tiny synthetic ``Note``/``MultiPartScore`` objects and the
committed stub band checkpoint. No training, no dataset, no MMA, no audio and no
network: everything runs offline on CPU in well under the gate's time budget.
"""

import json
from pathlib import Path

import pytest

from accompanist.eval import (
    ExpectedChart,
    M2StubBand,
    band_responsiveness,
    evaluate_m2_checkpoint,
    form_chord_position_error,
    load_band_checkpoint,
    per_part_statistics,
    save_band_stub_checkpoint,
    standard_chart_expectations,
)
from accompanist.eval.band import BAND_STUB_FORMAT
from accompanist.eval.reference import load_reference
from accompanist.eval.theory import Key, chord_pitch_classes
from accompanist.tokenizer import MultiPartScore, Note, TokenizerConfig

FIXTURE = Path(__file__).parent / "fixtures" / "m2_eval" / "stub_band_checkpoint"

PART_NAMES = ("performer", "bass", "piano", "drums", "melodic")


def _band_config(**overrides):
    base = dict(steps_per_beat=4, beats_per_bar=4, num_voices=4, part_names=PART_NAMES)
    base.update(overrides)
    return TokenizerConfig(**base)


# -- ExpectedChart and the chart grid ------------------------------------------


def test_standard_chart_expectations_grid():
    units = standard_chart_expectations(["blues_major", "ii_V_I"], [0, 7], choruses=3)
    assert len(units) == 4  # 2 charts x 2 keys
    blues = next(u for u in units if u.name == "blues_major" and u.key_pc == 0)
    assert blues.bars_per_chorus == 12
    assert blues.total_bars == 36
    assert blues.label_for_bar(0) == "C7"
    assert blues.label_for_bar(12) == "C7"  # wraps to the next chorus
    assert blues.chorus_for_bar(12) == 1
    assert blues.chord_pcs_for_bar(0) == chord_pitch_classes("C7")


def test_standard_chart_expectations_defaults_cover_all_types_and_keys():
    units = standard_chart_expectations(choruses=1)
    assert len({u.name for u in units}) >= 6  # every G2 progression type
    assert len({u.key_pc for u in units}) == 12  # all keys


def test_expectations_reject_bad_key():
    with pytest.raises(ValueError):
        standard_chart_expectations(["ii_V_I"], [12], choruses=1)


# -- The stub band -------------------------------------------------------------


def test_stub_band_follows_the_chart():
    config = _band_config()
    band = M2StubBand()
    chart = standard_chart_expectations(["blues_major"], [0], choruses=1)[0]
    score = band.accompany_chart(chart, config, None)
    # Every harmonic onset is a chord tone of the bar it falls in.
    bpb = config.beats_per_bar
    for part in ("bass", "piano"):
        for n in score.parts[part]:
            bar = int(n.start) // bpb
            assert (n.pitch % 12) in chart.chord_pcs_for_bar(bar), (part, n.pitch, bar)
    # Chords and choruses are reported for the form.
    assert score.chords
    assert score.choruses[0] == 0


def test_stub_band_reacts_to_a_busy_performer():
    config = _band_config()
    band = M2StubBand()
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=2)[0]
    quiet = band.accompany_chart(chart, config, [])
    busy = [Note(72, 90, float(b) + 0.0, b + 0.4) for b in range(6)]
    busy += [Note(74, 90, b + 0.5, b + 0.9) for b in range(6)]
    reacted = band.accompany_chart(chart, config, busy)
    # A busy performer thins the comping, so the piano output differs.
    assert len(reacted.parts["piano"]) < len(quiet.parts["piano"])


# -- Group 1: form and chord-position ------------------------------------------


def test_form_error_zero_for_a_chart_following_band():
    config = _band_config()
    band = M2StubBand()
    chart = standard_chart_expectations(["blues_major"], [3], choruses=2)[0]
    score = band.accompany_chart(chart, config, None)
    result = form_chord_position_error(score, chart, config)
    assert result.chord_position_error_rate == 0.0
    assert result.chord_tone_agreement == pytest.approx(1.0)
    assert result.form_error_rate == 0.0
    assert result.judged_beats > 0


def test_form_error_detects_a_wrong_chord():
    # A band that plays C7 tones over every bar of a ii-V-I is wrong on the ii and
    # the V bars, so the chord-position error rate is above zero.
    config = _band_config()
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    c7 = sorted(chord_pitch_classes("C7"))
    bass = []
    for bar in range(chart.total_bars):
        for b in range(config.beats_per_bar):
            beat = bar * config.beats_per_bar + b
            bass.append(Note(36 + c7[b % len(c7)], 80, float(beat), beat + 0.5))
    score = MultiPartScore(parts={"bass": bass})
    result = form_chord_position_error(score, chart, config)
    assert result.chord_position_error_rate is not None
    assert result.chord_position_error_rate > 0.0


def test_form_marker_error_when_markers_disagree():
    config = _band_config()
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    # A score whose own CHORD/CHORUS markers disagree with the chart.
    score = MultiPartScore(
        parts={"bass": [Note(36, 80, 0.0, 0.5)]},
        chords={0: "F7"},  # chart bar 0 is Dm7
        choruses={0: 5},  # chart says chorus 0
    )
    result = form_chord_position_error(score, chart, config)
    assert result.form_error_rate == pytest.approx(1.0)


# -- Group 2: per-part statistics ----------------------------------------------


def test_per_part_statistics_compares_to_reference_ranges():
    config = _band_config()
    band = M2StubBand()
    units = [
        (c, band.accompany_chart(c, config, None))
        for c in standard_chart_expectations(["blues_major", "ii_V_I"], [0], choruses=1)
    ]
    reference = load_reference()
    stats = per_part_statistics(units, config, reference)
    assert set(stats) == {"bass", "piano", "drums"}
    # Harmonic parts get in-key and chord-tone metrics; drums do not.
    assert "chord_tone_rate" in stats["bass"].metrics
    assert "in_key_rate" in stats["bass"].metrics
    assert "chord_tone_rate" not in stats["drums"].metrics
    # Bass is judged against the bass reference, drums against Groove.
    assert any("bass" in s.lower() for s in stats["bass"].kind_sources)
    assert any("groove" in s.lower() for s in stats["drums"].kind_sources)
    # A comparison carries a within/outside verdict against a real range.
    drum_density = stats["drums"].comparisons.get("note_density")
    assert drum_density is not None
    assert "within" in drum_density["ranges"][0]


def test_per_part_statistics_handles_missing_reference():
    config = _band_config()
    band = M2StubBand()
    units = [
        (c, band.accompany_chart(c, config, None))
        for c in standard_chart_expectations(["ii_V_I"], [0], choruses=1)
    ]
    stats = per_part_statistics(units, config, {})  # no reference sources
    assert stats["bass"].metrics  # metrics still computed
    assert stats["bass"].comparisons == {}  # nothing to compare against


# -- Group 3: responsiveness ---------------------------------------------------


def test_band_responsiveness_reacts():
    config = _band_config()
    band = M2StubBand()
    result = band_responsiveness(band, config, Key(0, "major"))
    assert result["total"] == 3  # the three applicable DEL6 stimuli
    assert result["responded"] >= 1
    assert result["threshold_beats"] == float(config.beats_per_bar)


def test_static_band_does_not_respond():
    config = _band_config()

    class StaticBand:
        def accompany_chart(self, chart, config, performer=None):
            # Ignores the performer entirely: identical output every time.
            notes = [Note(36, 80, float(b), b + 0.5) for b in range(8)]
            return MultiPartScore(parts={"bass": notes})

    result = band_responsiveness(StaticBand(), config, Key(0, "major"))
    assert result["responded"] == 0
    assert result["passed"] is False


# -- Checkpoint loading --------------------------------------------------------


def test_fixture_band_checkpoint_loads():
    ckpt = load_band_checkpoint(FIXTURE)
    assert ckpt.meta["format"] == BAND_STUB_FORMAT
    assert isinstance(ckpt.model, M2StubBand)
    assert ckpt.key == Key(0, "major")
    assert ckpt.config.part_names == PART_NAMES


def test_unknown_band_format_rejected(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"format": "trained-m2-v9"}))
    with pytest.raises(NotImplementedError):
        load_band_checkpoint(tmp_path)


def test_save_band_stub_checkpoint_roundtrips(tmp_path):
    path = save_band_stub_checkpoint(tmp_path / "ck", key=Key(5, "minor"))
    ckpt = load_band_checkpoint(path)
    assert ckpt.key == Key(5, "minor")
    assert isinstance(ckpt.model, M2StubBand)


# -- End-to-end ----------------------------------------------------------------


def test_evaluate_m2_checkpoint_writes_three_group_report(tmp_path):
    out = tmp_path / "eval"
    history = out / "history.jsonl"
    result = evaluate_m2_checkpoint(
        FIXTURE,
        out_dir=out,
        history_path=history,
        chart_names=["blues_major", "ii_V_I"],
        key_pcs=[0],
        choruses=1,
    )
    assert result.report_path.exists()
    report = result.report_path.read_text()
    assert "M2 evaluation report" in report
    for heading in ("Group 1", "Group 2", "Group 3", "Provenance"):
        assert heading in report

    metrics = json.loads((result.report_path.parent / "metrics.json").read_text())
    assert "form" in metrics and "parts" in metrics and "responsiveness" in metrics
    assert metrics["provenance"]["del5_rhythm_sources_missing"]  # FiloSax etc named
    assert result.form.chord_position_error_rate == 0.0

    assert history.exists()
    assert len(history.read_text().splitlines()) == 1


def test_evaluate_m2_checkpoint_second_run_compares(tmp_path):
    out = tmp_path / "eval"
    history = out / "history.jsonl"
    evaluate_m2_checkpoint(
        FIXTURE, out_dir=out, history_path=history, chart_names=["ii_V_I"], key_pcs=[0], choruses=1
    )
    second = evaluate_m2_checkpoint(
        FIXTURE, out_dir=out, history_path=history, chart_names=["ii_V_I"], key_pcs=[0], choruses=1
    )
    assert len(history.read_text().splitlines()) == 2
    report = second.report_path.read_text()
    assert "Previous run:" in report
    assert "Δ" in report


def test_evaluate_m2_headline_metrics_in_history(tmp_path):
    out = tmp_path / "eval"
    history = out / "history.jsonl"
    result = evaluate_m2_checkpoint(
        FIXTURE, out_dir=out, history_path=history, chart_names=["ii_V_I"], key_pcs=[0], choruses=1
    )
    flat = result.record.metrics
    assert "form.chord_position_error_rate" in flat
    assert "responsiveness.responded_fraction" in flat
    assert any(k.startswith("part.bass.") for k in flat)


def test_evaluate_m2_from_synthetic_multipart_fixture(tmp_path):
    # A hand-built multi-part score scored directly, with no model involved: the
    # metric code works on any MultiPartScore, not only on the stub band.
    config = _band_config()
    chart = ExpectedChart(
        name="hand",
        key_pc=0,
        mode="major",
        choruses=1,
        bars_per_chorus=2,
        bar_labels=("C7", "F7"),
    )
    score = MultiPartScore(
        parts={
            "bass": [
                Note(36, 80, 0.0, 0.5),
                Note(43, 80, 1.0, 1.5),
                Note(41, 80, 4.0, 4.5),  # F in bar 1 (F7)
                Note(48, 80, 5.0, 5.5),  # C (fifth of F7)
            ],
            "drums": [Note(36, 90, float(b), b + 0.25) for b in range(8)],
        }
    )
    form = form_chord_position_error(score, chart, config)
    assert form.chord_position_error_rate == 0.0
    stats = per_part_statistics([(chart, score)], config, load_reference())
    assert "bass" in stats and "drums" in stats
