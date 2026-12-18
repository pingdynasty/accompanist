"""Gate-safe tests for the Aebersold tier-0 pipeline (accompanist.aebersold).

These cover the signal-segmentation, chart-alignment, token-emission and
measurement code on synthetic fixtures and stubbed models. They never read
``$DATA_DIR`` audio, the network or the large transcription models: the model
wrappers take injected callables, so the whole pipeline orchestration runs here
on a tiny synthetic stereo wav with stub beat/pitch outputs. The real tier-0 run
happens outside the gate in scripts/transcribe_aebersold.py.
"""

from __future__ import annotations

import wave
from pathlib import Path

import mido
import numpy as np

from accompanist import aebersold as A
from accompanist.tokenizer import Tokenizer


# ---------------------------------------------------------------------------
# Channel layout.
# ---------------------------------------------------------------------------
def test_split_channels_split_returns_distinct_sides():
    audio = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    bass, piano, separated = A.split_channels(audio, "split")
    assert separated is True
    assert np.allclose(bass, [1, 2, 3])
    assert np.allclose(piano, [4, 5, 6])


def test_split_channels_mixed_returns_mono_both_sides():
    audio = np.array([[1.0, 3.0], [3.0, 5.0]], dtype=np.float32)
    bass, piano, separated = A.split_channels(audio, "mixed")
    assert separated is False
    assert np.allclose(bass, piano)
    assert np.allclose(bass, [2.0, 4.0])


def test_split_channels_mono_input():
    bass, piano, separated = A.split_channels(np.array([1.0, 2.0]), "split")
    assert separated is False
    assert np.allclose(bass, piano)


# ---------------------------------------------------------------------------
# Bass f0 segmentation.
# ---------------------------------------------------------------------------
def test_f0_to_notes_splits_on_pitch_jump():
    hop = 0.01
    n = 100
    times = np.arange(n) * hop
    # 50 frames at A2 (110 Hz), then 50 at A3 (220 Hz).
    f0 = np.concatenate([np.full(50, 110.0), np.full(50, 220.0)])
    periodicity = np.full(n, 0.9)
    notes = A.f0_to_notes(f0, periodicity, times, confidence_threshold=0.5,
                          min_duration_s=0.05)
    assert len(notes) == 2
    assert notes[0].pitch == 45  # A2
    assert notes[1].pitch == 57  # A3
    assert notes[0].onset < notes[1].onset


def test_f0_to_notes_drops_unvoiced_and_short():
    hop = 0.01
    times = np.arange(20) * hop
    f0 = np.full(20, 110.0)
    periodicity = np.full(20, 0.2)  # all below threshold
    assert A.f0_to_notes(f0, periodicity, times) == []


# ---------------------------------------------------------------------------
# Piano events.
# ---------------------------------------------------------------------------
def test_piano_events_to_notes():
    events = [(0.0, 0.5, 60, 0.8, None), (0.5, 1.0, 64, 0.4, None)]
    notes = A.piano_events_to_notes(events)
    assert [n.pitch for n in notes] == [60, 64]
    assert notes[0].velocity > notes[1].velocity
    assert all(n.offset > n.onset for n in notes)


# ---------------------------------------------------------------------------
# MIDI in seconds.
# ---------------------------------------------------------------------------
def test_read_midi_notes_seconds(tmp_path: Path):
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 bpm
    track.append(mido.Message("note_on", note=40, velocity=90, time=480))  # at 0.5 s
    track.append(mido.Message("note_off", note=40, velocity=0, time=480))  # at 1.0 s
    path = tmp_path / "t.mid"
    mid.save(str(path))
    notes = A.read_midi_notes_seconds(path)
    assert len(notes) == 1
    assert notes[0].pitch == 40
    assert abs(notes[0].onset - 0.5) < 1e-3
    assert abs(notes[0].offset - 1.0) < 1e-3


# ---------------------------------------------------------------------------
# Beat / tempo helpers.
# ---------------------------------------------------------------------------
def test_seconds_to_beats_linear_and_extrapolates():
    beats = np.arange(0.0, 5.0, 0.5)  # 120 bpm
    assert abs(float(A.seconds_to_beats(1.0, beats)) - 2.0) < 1e-6
    assert abs(float(A.seconds_to_beats(1.25, beats)) - 2.5) < 1e-6
    # Before the first beat extrapolates negative.
    assert float(A.seconds_to_beats(-0.5, beats)) < 0.0


def test_tempo_drift_constant_and_accelerating():
    steady = np.arange(0.0, 10.0, 0.5)
    d = A.tempo_drift(steady)
    assert abs(d["mean_bpm"] - 120.0) < 1e-6
    assert abs(d["drift_bpm_per_min"]) < 1e-6
    # Accelerating: intervals shrink -> rising bpm -> positive drift.
    times = np.cumsum([0.6 - 0.01 * i for i in range(20)])
    accel = A.tempo_drift(times)
    assert accel["drift_bpm_per_min"] > 0


# ---------------------------------------------------------------------------
# Chord labels.
# ---------------------------------------------------------------------------
def test_chord_to_pitch_classes():
    assert A.chord_to_pitch_classes("C") == frozenset({0, 4, 7})
    assert A.chord_to_pitch_classes("Bb7") == frozenset({10, 2, 5, 8})
    assert A.chord_to_pitch_classes("Ebm7") == frozenset({3, 6, 10, 1})
    assert A.chord_to_pitch_classes("Ebmaj7") == frozenset({3, 7, 10, 2})
    assert A.chord_to_pitch_classes("Dm7b5") == frozenset({2, 5, 8, 0})
    assert A.chord_to_pitch_classes("") is None
    assert A.chord_to_pitch_classes("??") is None


def test_to_band_chord_label_reduces_extended_qualities():
    # Extended dominants collapse to the plain dominant; roots re-spell as flats.
    assert A.to_band_chord_label("C7b9") == "C7"
    assert A.to_band_chord_label("Bb13") == "Bb7"
    assert A.to_band_chord_label("F#maj9") == "Gbmaj7"
    assert A.to_band_chord_label("Am9") == "Am7"
    assert A.to_band_chord_label("Ddim7") == "Ddim7"
    assert A.to_band_chord_label("C") == "C"
    assert A.to_band_chord_label(None) is None
    assert A.to_band_chord_label("NC") is None


def test_build_score_reduces_chords_into_band_vocabulary():
    from accompanist.duet import band_chord_labels

    labels = set(band_chord_labels())
    beats = np.arange(0.0, 8.0, 0.5)
    downbeats = np.array([0.0, 2.0])
    # A FiloBass-style chart with an extended dominant.
    doc = {"bars_per_chorus": 1, "chart": {"measures": [["C7b9"]]}}
    al = A.align_chart(doc, downbeats, beats)
    bass = [A.TNote(40, 0.0, 0.5)]
    score, cfg = A.build_score(bass, [], beats, al)
    assert all(v in labels for v in score.chords.values())
    Tokenizer(cfg).encode_parts_ids(score)  # must not raise


# ---------------------------------------------------------------------------
# Chart bar labels and alignment.
# ---------------------------------------------------------------------------
def test_chart_bar_labels_coverage_bars_cycle():
    doc = {"chart": {"cycling": False, "bars": ["F7", "Bb7", "F7"]}}
    labels = A.chart_bar_labels(doc, 7)
    assert labels == ["F7", "Bb7", "F7", "F7", "Bb7", "F7", "F7"]


def test_chart_bar_labels_filobass_measures_with_period():
    doc = {"bars_per_chorus": 2, "chart": {"measures": [["A"], ["B"], ["A"], ["B"]]}}
    assert A.chart_bar_labels(doc, 5) == ["A", "B", "A", "B", "A"]


def test_chart_bar_labels_cycling_keys_advance_per_chorus():
    doc = {"chart": {"cycling": True, "keys": {"C": ["C7", "C7"], "F": ["F7", "F7"]}}}
    labels = A.chart_bar_labels(doc, 4)
    assert labels == ["C7", "C7", "F7", "F7"]


def test_chart_bar_labels_unresolved_is_none():
    assert A.chart_bar_labels({"chart": None}, 3) == [None, None, None]


# ---------------------------------------------------------------------------
# Sub-bar harmonic rhythm (upgraded complex forms).
# ---------------------------------------------------------------------------
def test_chart_bar_cells_mixes_single_and_sub_bar():
    doc = {"chart": {"cycling": False, "bars": ["F7", ["Am7", "D7"], "Gm7"]}}
    cells = A.chart_bar_cells(doc, 4)
    assert cells == [["F7"], ["Am7", "D7"], ["Gm7"], ["F7"]]
    # chart_bar_labels keeps the downbeat chord of each bar.
    assert A.chart_bar_labels(doc, 4) == ["F7", "Am7", "Gm7", "F7"]


def test_align_chart_chord_at_beat_picks_sub_bar_chord():
    beats = np.arange(0.0, 8.0, 0.5)  # 0.5 s/beat, 4 beats/bar
    downbeats = np.array([0.0, 2.0])
    # Bar 0 changes harmony mid-bar: Am7 (first half) then D7 (second half).
    doc = {"bars_per_chorus": 2, "chart": {"cycling": False, "bars": [["Am7", "D7"], "Gm7"]}}
    al = A.align_chart(doc, downbeats, beats)
    assert al.bar_cells == [["Am7", "D7"], ["Gm7"]]
    # Beat 0-1 -> Am7 pcs {9,0,4,7}; beat 2-3 -> D7 pcs {2,6,9,0}.
    assert al.chord_at_beat(0.0) == A.chord_to_pitch_classes("Am7")
    assert al.chord_at_beat(1.9) == A.chord_to_pitch_classes("Am7")
    assert al.chord_at_beat(2.0) == A.chord_to_pitch_classes("D7")
    assert al.chord_at_beat(3.5) == A.chord_to_pitch_classes("D7")


def test_build_score_emits_two_chords_for_sub_bar():
    beats = np.arange(0.0, 8.0, 0.5)
    downbeats = np.array([0.0, 2.0])
    doc = {"bars_per_chorus": 2, "chart": {"cycling": False, "bars": [["Am7", "D7"], "Gm7"]}}
    al = A.align_chart(doc, downbeats, beats)
    bass = [A.TNote(45, 0.0, 0.5), A.TNote(50, 1.0, 1.5)]
    score, cfg = A.build_score(bass, [], beats, al)
    # Bar 0 downbeat at beat 0 -> first chord; mid-bar at beat 2 -> second chord;
    # bar 1 downbeat at beat 4 -> its single chord.
    assert score.chords[0] == "Am7"
    assert score.chords[2] == "D7"
    assert score.chords[4] == "Gm7"
    Tokenizer(cfg).encode_parts_ids(score)  # must round-trip


def test_sub_bar_chord_tone_rate_improves_over_coarse_chart():
    # A bass that plays A on the bar's first half and D on its second half agrees
    # fully with a sub-bar Am7|D7 chart but only half with a whole-bar Am7 chart.
    beats = np.arange(0.0, 6.0, 0.5)
    downbeats = np.array([0.0, 2.0])
    notes = [A.TNote(57, 0.0, 0.5), A.TNote(62, 1.0, 1.5)]  # A3 then D4
    coarse = {"bars_per_chorus": 2, "chart": {"cycling": False, "bars": ["Am7", "Am7"]}}
    fine = {"bars_per_chorus": 2, "chart": {"cycling": False, "bars": [["Am7", "D7"], "Am7"]}}
    r_coarse = A.chord_tone_rate(notes, beats, A.align_chart(coarse, downbeats, beats))
    r_fine = A.chord_tone_rate(notes, beats, A.align_chart(fine, downbeats, beats))
    assert r_fine["rate"] > r_coarse["rate"]


def test_align_chart_sets_choruses_and_downbeat_beats():
    beats = np.arange(0.0, 8.0, 0.5)  # 0.5 s per beat
    downbeats = np.array([0.0, 2.0, 4.0, 6.0])  # every 4 beats
    doc = {"bars_per_chorus": 2, "chart": {"cycling": False, "bars": ["C7", "F7"]}}
    al = A.align_chart(doc, downbeats, beats)
    assert al.n_bars == 4
    assert al.bar_labels == ["C7", "F7", "C7", "F7"]
    assert al.downbeat_beats == [0, 4, 8, 12]
    assert al.choruses == {0: 0, 1: 0, 2: 1, 3: 1}
    assert al.anchor_bar == 0


# ---------------------------------------------------------------------------
# Count-in / intro phase anchoring.
# ---------------------------------------------------------------------------
def _roots_chart():
    """A 4-bar C-C-G-G form (bpc=4) and the root pitch of each form bar."""
    doc = {"bars_per_chorus": 4, "chart": {"cycling": False, "bars": ["C", "C", "G", "G"]}}
    roots = {"C": 48, "G": 55}  # chord roots an octave apart from the pitch classes
    return doc, roots


def _bass_on_form(downbeats, roots, labels_by_bar, start_bar):
    """A bass note on the root of each form bar from ``start_bar`` onward."""
    notes = []
    for idx in range(start_bar, len(downbeats)):
        label = labels_by_bar[(idx - start_bar) % len(labels_by_bar)]
        notes.append(A.TNote(roots[label], float(downbeats[idx]) + 0.01,
                             float(downbeats[idx]) + 0.5))
    return notes


def test_anchor_chart_phase_finds_two_bar_count_in():
    beats = np.arange(0.0, 20.0, 0.5)  # downbeats land on beats 0,4,8,...
    downbeats = np.arange(0.0, 20.0, 2.0)  # 10 bars
    doc, roots = _roots_chart()
    # Bass states the form only from detected bar 2 (a two-bar count-in).
    bass = _bass_on_form(downbeats, roots, ["C", "C", "G", "G"], start_bar=2)
    assert A.anchor_chart_phase(doc, downbeats, beats, bass) == 2


def test_anchor_chart_phase_zero_when_aligned_from_start():
    beats = np.arange(0.0, 20.0, 0.5)
    downbeats = np.arange(0.0, 20.0, 2.0)
    doc, roots = _roots_chart()
    bass = _bass_on_form(downbeats, roots, ["C", "C", "G", "G"], start_bar=0)
    assert A.anchor_chart_phase(doc, downbeats, beats, bass) == 0


def test_anchor_chart_phase_falls_back_to_piano():
    beats = np.arange(0.0, 20.0, 0.5)
    downbeats = np.arange(0.0, 20.0, 2.0)
    doc, roots = _roots_chart()
    piano = _bass_on_form(downbeats, roots, ["C", "C", "G", "G"], start_bar=2)
    assert A.anchor_chart_phase(doc, downbeats, beats, [], piano) == 2


def test_anchor_chart_phase_zero_without_period_or_evidence():
    beats = np.arange(0.0, 20.0, 0.5)
    downbeats = np.arange(0.0, 20.0, 2.0)
    doc, roots = _roots_chart()
    bass = _bass_on_form(downbeats, roots, ["C", "C", "G", "G"], start_bar=2)
    # No chorus length: nothing to phase-align.
    no_period = {"chart": {"cycling": False, "bars": ["C", "C", "G", "G"]}}
    assert A.anchor_chart_phase(no_period, downbeats, beats, bass) == 0
    # No harmonic evidence.
    assert A.anchor_chart_phase(doc, downbeats, beats, []) == 0


def test_anchor_chart_phase_respects_max_intro_bars():
    beats = np.arange(0.0, 20.0, 0.5)
    downbeats = np.arange(0.0, 20.0, 2.0)
    doc, roots = _roots_chart()
    bass = _bass_on_form(downbeats, roots, ["C", "C", "G", "G"], start_bar=2)
    # The default window reaches the real two-bar count-in; a one-bar window
    # bounds the search short of it (it can only reach bar 1).
    assert A.anchor_chart_phase(doc, downbeats, beats, bass) == 2
    assert A.anchor_chart_phase(doc, downbeats, beats, bass, max_intro_bars=1) <= 1


def test_align_chart_anchor_shifts_phase():
    # 4-bar form, a 2-bar count-in: chorus 1 opens at detected downbeat 2.
    beats = np.arange(0.0, 24.0, 0.5)
    downbeats = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    doc = {"bars_per_chorus": 2, "chart": {"cycling": False, "bars": ["C7", "F7"]}}
    al = A.align_chart(doc, downbeats, beats, anchor_bar=2)
    assert al.anchor_bar == 2
    # First two bars are the intro: no chart label, no chorus.
    assert al.bar_labels[:2] == [None, None]
    assert al.bar_labels[2:] == ["C7", "F7", "C7", "F7"]
    assert al.choruses == {2: 0, 3: 0, 4: 1, 5: 1}


def test_align_chart_anchor_clamped_past_end():
    beats = np.arange(0.0, 8.0, 0.5)
    downbeats = np.array([0.0, 2.0])
    doc = {"bars_per_chorus": 1, "chart": {"cycling": False, "bars": ["C"]}}
    al = A.align_chart(doc, downbeats, beats, anchor_bar=5)
    assert al.anchor_bar == 2
    assert al.bar_labels == [None, None]
    assert al.choruses == {}


def test_build_score_with_anchor_places_chords_after_intro():
    beats = np.arange(0.0, 24.0, 0.5)
    downbeats = np.array([0.0, 2.0, 4.0, 6.0])
    doc = {"bars_per_chorus": 1, "chart": {"cycling": False, "bars": ["C"]}}
    al = A.align_chart(doc, downbeats, beats, anchor_bar=1)
    # A note in the intro bar is not judged against any chord.
    intro_piano = [A.TNote(61, 0.0, 0.5)]
    ct = A.chord_tone_rate(intro_piano, beats, al)
    assert ct["judged"] == 0
    bass = [A.TNote(40, 2.0, 2.5)]
    score, cfg = A.build_score(bass, [], beats, al)
    # Chords only on the labelled (post-intro) bars.
    assert all(beat >= al.downbeat_beats[1] for beat in score.chords)
    Tokenizer(cfg).encode_parts_ids(score)  # must not raise


# ---------------------------------------------------------------------------
# Score building and token round trip.
# ---------------------------------------------------------------------------
def test_build_score_emits_decodable_tokens():
    beats = np.arange(0.0, 8.0, 0.5)
    downbeats = np.array([0.0, 2.0, 4.0, 6.0])
    doc = {"bars_per_chorus": 2, "chart": {"cycling": False, "bars": ["C", "F"]}}
    al = A.align_chart(doc, downbeats, beats)
    bass = [A.TNote(40, 0.0, 0.5), A.TNote(43, 0.5, 1.0)]
    piano = [A.TNote(60, 0.0, 0.5), A.TNote(64, 0.0, 0.5), A.TNote(67, 0.0, 0.5)]
    score, cfg = A.build_score(bass, piano, beats, al)
    assert "bass" in score.parts and "piano" in score.parts
    assert score.chords  # chords placed at downbeat beats
    tk = Tokenizer(cfg)
    ids = tk.encode_parts_ids(score)
    assert len(ids) > 0
    back = tk.decode_parts_ids(ids)
    assert "bass" in back.parts and "piano" in back.parts


# ---------------------------------------------------------------------------
# Measurements.
# ---------------------------------------------------------------------------
def test_onset_match_greedy_one_to_one():
    matched = A.onset_match([0.0, 1.0, 2.0], [0.02, 1.01, 5.0], tolerance=0.05)
    assert sorted(matched) == [(0, 0), (1, 1)]


def test_best_offset_recovers_shift():
    ref = [0.0, 1.0, 2.0, 3.0]
    pred = [x + 1.7 for x in ref]
    search = np.arange(1.0, 2.5, 0.05)
    off, n = A.best_offset(pred, ref, search=search, tolerance=0.03)
    assert abs(off - 1.7) < 0.06
    assert n == 4


def test_bass_onset_metrics_pitch_accuracy():
    ref = [A.TNote(40, 0.0, 0.5), A.TNote(45, 1.0, 1.5), A.TNote(50, 2.0, 2.5)]
    pred = [A.TNote(40, 0.01, 0.5), A.TNote(45, 1.0, 1.5), A.TNote(52, 2.0, 2.5)]
    m = A.bass_onset_metrics(pred, ref, offset=0.0, tolerance=0.05)
    assert m["n_matched"] == 3
    assert abs(m["f1"] - 1.0) < 1e-9
    assert abs(m["pitch_acc_exact"] - 2 / 3) < 1e-9
    assert abs(m["pitch_acc_pitch_class"] - 2 / 3) < 1e-9


def test_chord_tone_rate_over_judged_onsets():
    beats = np.arange(0.0, 8.0, 0.5)
    downbeats = np.array([0.0, 2.0])
    doc = {"bars_per_chorus": 1, "chart": {"cycling": False, "bars": ["C"]}}
    al = A.align_chart(doc, downbeats, beats)
    # C major triad pcs {0,4,7}: pitch 60 (C) is a chord tone, 61 (Db) is not.
    notes = [A.TNote(60, 0.0, 0.5), A.TNote(61, 0.5, 1.0)]
    ct = A.chord_tone_rate(notes, beats, al)
    assert ct["judged"] == 2
    assert ct["chord_tones"] == 1
    assert abs(ct["rate"] - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# Tier selection / loader.
# ---------------------------------------------------------------------------
def _write_manifest(path: Path) -> None:
    manifest = {
        "tracks": [
            {"volume": 2, "volume_title": "Blues", "file": "vol_002/a.mp3",
             "stereo_layout": "split", "seconds": 60.0, "tiers": [0],
             "why": ["filobass:7"]},
            {"volume": 42, "volume_title": "Blues All Keys", "file": "vol_042/b.mp3",
             "stereo_layout": "split", "seconds": 60.0, "tiers": [1], "why": []},
            {"volume": 54, "volume_title": "Maiden", "file": "vol_054/c.mp3",
             "stereo_layout": "split", "seconds": 60.0, "tiers": [0, 1],
             "why": ["coverage:modal"]},
        ]
    }
    (path / "aebersold").mkdir(parents=True, exist_ok=True)
    (path / "aebersold" / "manifest.json").write_text(__import__("json").dumps(manifest))


def test_load_tracks_filters_by_tier(tmp_path: Path):
    _write_manifest(tmp_path)
    assert {t.volume for t in A.load_tier0_tracks(tmp_path)} == {2, 54}
    assert {t.volume for t in A.load_tier1_tracks(tmp_path)} == {42, 54}
    assert len(A.load_tracks(tmp_path)) == 3
    t0 = A.load_tier0_tracks(tmp_path)[0]
    assert t0.filobass_id == "7"
    assert isinstance(t0, A.AebersoldTrack)


# ---------------------------------------------------------------------------
# Anchor-confidence detail and the quality gate.
# ---------------------------------------------------------------------------
def test_anchor_chart_phase_detail_reports_confidence():
    beats = np.arange(0.0, 20.0, 0.5)
    downbeats = np.arange(0.0, 20.0, 2.0)
    doc, roots = _roots_chart()
    bass = _bass_on_form(downbeats, roots, ["C", "C", "G", "G"], start_bar=2)
    conf = A.anchor_chart_phase_detail(doc, downbeats, beats, bass)
    assert conf.anchor == 2
    assert conf.source == "bass"
    assert conf.rate is not None and conf.rate > 0.9  # roots agree with the chart
    assert conf.judged > 0
    # Confidence equals anchor_chart_phase's choice.
    assert conf.anchor == A.anchor_chart_phase(doc, downbeats, beats, bass)


def test_anchor_chart_phase_detail_no_evidence():
    beats = np.arange(0.0, 20.0, 0.5)
    downbeats = np.arange(0.0, 20.0, 2.0)
    doc, _ = _roots_chart()
    conf = A.anchor_chart_phase_detail(doc, downbeats, beats, [])
    assert conf.anchor == 0
    assert conf.rate is None and conf.judged == 0 and conf.source == "none"


def _conf(rate, judged=100, anchor=0, margin=0.1, source="bass"):
    return A.AnchorConfidence(anchor=anchor, rate=rate, base_rate=rate,
                              margin=margin, judged=judged, source=source)


def test_quality_gate_includes_clean_track():
    g = A.quality_gate(_conf(0.75), chart_status="resolved", token_error=None,
                       n_bass_notes=200, drift_bpm_per_min=1.0)
    assert g["status"] == "included" and g["include"] is True
    assert g["reasons"] == []


def test_quality_gate_flags_review_band_and_drift():
    g = A.quality_gate(_conf(0.55), chart_status="resolved", token_error=None,
                       n_bass_notes=200, drift_bpm_per_min=1.0)
    assert g["status"] == "flagged" and g["include"] is True
    drifted = A.quality_gate(_conf(0.75), chart_status="resolved", token_error=None,
                             n_bass_notes=200, drift_bpm_per_min=42.0)
    assert drifted["status"] == "flagged" and drifted["include"] is True


def test_quality_gate_excludes_low_rate_and_unresolved_and_no_bass():
    low = A.quality_gate(_conf(0.30), chart_status="resolved", token_error=None,
                         n_bass_notes=200)
    assert low["status"] == "excluded" and low["include"] is False
    unresolved = A.quality_gate(_conf(0.80), chart_status="unresolved",
                                token_error=None, n_bass_notes=200)
    assert unresolved["include"] is False
    no_bass = A.quality_gate(_conf(0.80), chart_status="resolved", token_error=None,
                             n_bass_notes=0)
    assert no_bass["include"] is False
    few = A.quality_gate(_conf(0.80, judged=3), chart_status="resolved",
                         token_error=None, n_bass_notes=200)
    assert few["include"] is False and any("judged" in r for r in few["reasons"])
    tok = A.quality_gate(_conf(0.80), chart_status="resolved",
                         token_error="boom", n_bass_notes=200)
    assert tok["include"] is False


# ---------------------------------------------------------------------------
# Model wrappers with injected stubs (no torch / torchcrepe / beat_this / basic_pitch).
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Bass channel drum/transient pre-filter (hpss_harmonic / prefilter_bass_channel).
# ---------------------------------------------------------------------------
def _bass_plus_kick(sr: int = 16000, seconds: float = 4.0):
    """A sustained bass dyad with periodic broadband kick transients."""
    t = np.arange(int(sr * seconds)) / sr
    bass = 0.3 * np.sin(2 * np.pi * 110.0 * t) + 0.15 * np.sin(2 * np.pi * 220.0 * t)
    rng = np.random.default_rng(0)
    kick = np.zeros_like(t)
    env = np.exp(-np.arange(0, 800) / 60.0)
    for onset in np.arange(0.0, seconds, 0.5):
        i = int(onset * sr)
        burst = rng.standard_normal(800) * env * 0.8
        kick[i:i + 800] += burst[: len(kick) - i]
    return bass.astype(np.float32), kick.astype(np.float32)


def _tone_energy(sig: np.ndarray, freq: float, sr: int) -> float:
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), 1 / sr)
    return float(np.abs(spec[np.argmin(np.abs(freqs - freq))]))


def _band_rms(sig: np.ndarray, lo: float, hi: float, sr: int) -> float:
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), 1 / sr)
    mask = (freqs > lo) & (freqs < hi)
    return float(np.sqrt(np.mean(np.abs(spec[mask]) ** 2))) if mask.any() else 0.0


def test_hpss_harmonic_preserves_tone_and_suppresses_transient():
    sr = 16000
    bass, kick = _bass_plus_kick(sr)
    mix = bass + kick
    out = A.hpss_harmonic(mix)

    assert out.shape == mix.shape
    # The sustained bass partials survive almost intact.
    for f in (110.0, 220.0):
        before = _tone_energy(mix, f, sr)
        after = _tone_energy(out, f, sr)
        assert after > 0.9 * before
    # The kick's high-band energy (where the bass has none) is strongly reduced.
    assert _band_rms(out, 1500.0, 6000.0, sr) < 0.2 * _band_rms(mix, 1500.0, 6000.0, sr)


def test_hpss_harmonic_is_deterministic():
    sr = 16000
    bass, kick = _bass_plus_kick(sr, seconds=2.0)
    mix = bass + kick
    assert np.array_equal(A.hpss_harmonic(mix), A.hpss_harmonic(mix))


def test_prefilter_bass_channel_short_input_passthrough():
    assert A.prefilter_bass_channel(np.array([0.5], dtype=np.float32), 16000).shape == (1,)
    assert A.prefilter_bass_channel(np.zeros(0, dtype=np.float32), 16000).shape == (0,)


def test_transcribe_bass_prefilter_is_applied():
    calls = {"n": 0}

    def fake_prefilter(audio, sr):
        calls["n"] += 1
        return np.asarray(audio, dtype=np.float32)

    audio = np.zeros(1600, dtype=np.float32)
    A.transcribe_bass(
        audio, A.CREPE_SR,
        prefilter=True, prefilter_fn=fake_prefilter,
        predict_fn=lambda a: (np.full(10, 110.0), np.full(10, 0.9)),
        resample_fn=lambda a, orig_sr, target_sr: a,
    )
    assert calls["n"] == 1

    # Without the flag the pre-filter is never called.
    calls["n"] = 0
    A.transcribe_bass(
        audio, A.CREPE_SR,
        prefilter_fn=fake_prefilter,
        predict_fn=lambda a: (np.full(10, 110.0), np.full(10, 0.9)),
        resample_fn=lambda a, orig_sr, target_sr: a,
    )
    assert calls["n"] == 0


def test_run_torchcrepe_with_stubs():
    audio = np.zeros(32000, dtype=np.float32)

    def resample(a, orig_sr, target_sr):
        return a  # pretend already at target sr

    def predict(a):
        frames = 50
        return np.full(frames, 110.0), np.full(frames, 0.9)

    f0, pd, times = A.run_torchcrepe(audio, A.CREPE_SR, predict_fn=predict,
                                     resample_fn=resample, hop_length=160)
    assert len(f0) == 50 and len(times) == 50
    assert abs(times[1] - 160 / A.CREPE_SR) < 1e-9


def test_detect_beats_with_stub():
    def f2b(path):
        return np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0])

    beats, downbeats = A.detect_beats("ignored", file2beats=f2b)
    assert len(beats) == 3 and len(downbeats) == 2


def test_transcribe_piano_with_stub():
    def predict(path):
        return [(0.0, 0.5, 60, 0.7, None)]

    notes = A.transcribe_piano("ignored.wav", predict_fn=predict)
    assert len(notes) == 1 and notes[0].pitch == 60


def _write_stereo_wav(path: Path, sr: int = 16000, seconds: float = 0.5):
    n = int(sr * seconds)
    t = np.arange(n) / sr
    left = (0.3 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    right = (0.3 * np.sin(2 * np.pi * 261.6 * t)).astype(np.float32)
    inter = np.empty(n * 2, dtype=np.int16)
    inter[0::2] = np.clip(left * 32767, -32768, 32767).astype(np.int16)
    inter[1::2] = np.clip(right * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(inter.tobytes())


def test_full_pipeline_on_synthetic_wav_with_stubs(tmp_path: Path):
    """End-to-end orchestration on a synthetic stereo wav with stubbed models."""
    wav = tmp_path / "synthetic_stereo.wav"
    _write_stereo_wav(wav)
    sr = 16000

    with wave.open(str(wav), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    inter = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    audio = np.stack([inter[0::2], inter[1::2]])

    bass_ch, piano_ch, separated = A.split_channels(audio, "split")
    assert separated is True

    def crepe(a):
        frames = 50
        return np.full(frames, 110.0), np.full(frames, 0.9)

    bass = A.transcribe_bass(bass_ch, sr, predict_fn=crepe,
                             resample_fn=lambda a, orig_sr, target_sr: a)
    assert bass and bass[0].pitch == 45

    piano = A.transcribe_piano(wav, predict_fn=lambda p: [(0.0, 0.4, 60, 0.8, None)])
    assert piano

    beats, downbeats = A.detect_beats(
        wav, file2beats=lambda p: (np.arange(0.0, 2.0, 0.25), np.array([0.0, 1.0]))
    )
    doc = {"bars_per_chorus": 1, "chart": {"cycling": False, "bars": ["C"]}}
    al = A.align_chart(doc, downbeats, beats)
    score, cfg = A.build_score(bass, piano, beats, al)
    ids = Tokenizer(cfg).encode_parts_ids(score)
    assert len(ids) > 0
