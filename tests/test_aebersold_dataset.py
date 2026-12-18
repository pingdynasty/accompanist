"""Gate-safe tests for the Aebersold tier-1 chart and dataset builders.

These exercise the tier-1 chart resolution (scripts/build_aebersold_charts.py)
and the dataset assembly + quality gate (scripts/build_aebersold_dataset.py) on
synthetic manifests, charts and transcriptions written to a tmp directory. They
never read ``$DATA_DIR`` audio, the network or any model: the dataset builder
runs purely from saved per-track transcriptions, which is exactly the production
path. The one thing the real pipeline does that these do not is decode audio and
run the transcription models, which live behind ``scripts/transcribe_aebersold``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from accompanist.tokenizer import Tokenizer


def _load(name: str):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses introspect via sys.modules
    spec.loader.exec_module(module)
    return module


charts = _load("build_aebersold_charts")
dataset = _load("build_aebersold_dataset")


# ---------------------------------------------------------------------------
# Tier-1 chart resolution.
# ---------------------------------------------------------------------------
def test_track_key_from_title_leading_and_trailing():
    assert charts.track_key_from_title("Bb Rhytm") == ("Bb", 10)
    assert charts.track_key_from_title("D Minor Blues") == ("D", 2)
    assert charts.track_key_from_title("C# Minor Blues") == ("C#", 1)
    assert charts.track_key_from_title("Blues In F") == ("F", 5)
    assert charts.track_key_from_title("Jamey - Vol 42 - 03 - C") == ("C", 0)
    assert charts.track_key_from_title("Freddie Freeloader") is None


def test_title_form_keywords():
    assert charts._title_form("D Minor Blues") == "blues_minor"
    assert charts._title_form("Slow Blues In F") == "blues_major"
    assert charts._title_form("Bb Rhythm Changes") == "rhythm_changes"
    assert charts._title_form("Freddie Freeloader") is None


def test_tune_from_file_strips_multipart_index():
    # Tier-2 filenames carry a multi-part "vol.disc.track" index; it is stripped
    # so the tune matches a lead sheet. Plain "NN - Title" still works, and a
    # title that merely starts with a word is left alone.
    assert charts._tune_from_file("vol_025/25.1.03 - My Foolish Heart.mp3") == "My Foolish Heart"
    assert charts._tune_from_file("vol_025/25.2.02 - Summertime.mp3") == "Summertime"
    assert charts._tune_from_file("vol_027/27.04 - Naima.mp3") == "Naima"
    assert charts._tune_from_file("vol_047/01 - Bb Rhytm.mp3") == "Bb Rhytm"
    assert charts._tune_from_file("vol_050/02 - Freddie Freeloader.mp3") == "Freddie Freeloader"


def test_dataset_tune_from_stem_matches_chart_builder():
    # The dataset builder's fallback tune extractor agrees with the chart
    # builder's on the tier-2 multi-part index, so the split group is consistent.
    class _T:
        file = "vol_025/25.1.03 - My Foolish Heart.mp3"

    assert dataset._tune_from_stem(_T()) == charts._tune_from_file(_T().file)


def _trk(volume, file, why=None):
    return {"volume": volume, "file": file, "why": why or [], "volume_title": ""}


def test_build_tier1_chart_volume_form_and_key(tmp_path: Path):
    c = charts.build_tier1_chart(_trk(42, "vol_042/x - 03 - C.mp3"), tmp_path)
    assert c.status == "resolved" and c.form == "blues_major" and c.key == "C"
    assert c.bars_per_chorus == 12

    c = charts.build_tier1_chart(_trk(57, "vol_057/03 - D Minor Blues.mp3"), tmp_path)
    assert c.status == "resolved" and c.form == "blues_minor" and c.key == "D"

    c = charts.build_tier1_chart(_trk(47, "vol_047/01 - Bb Rhytm.mp3"), tmp_path)
    assert c.status == "resolved" and c.form == "rhythm_changes" and c.key == "Bb"


def test_build_tier1_chart_dominant_vamp(tmp_path: Path):
    c = charts.build_tier1_chart(_trk(84, "vol_084/01 - C7.mp3"), tmp_path)
    assert c.status == "resolved" and c.form == "dominant_vamp"
    assert c.bars_per_chorus == 1 and c.chart["bars"] == ["C7"]


def test_build_tier1_chart_cycling_when_all_keys(tmp_path: Path):
    c = charts.build_tier1_chart(
        _trk(57, "vol_057/13 - Final - One Chorus Of Each Key.mp3"), tmp_path
    )
    assert c.status == "resolved" and c.chart.get("cycling") is True
    assert set(c.chart["keys"]) and c.key == "all"


def test_build_tier1_chart_unresolved_standard(tmp_path: Path):
    c = charts.build_tier1_chart(_trk(50, "vol_050/02 - Freddie Freeloader.mp3"), tmp_path)
    assert c.status == "unresolved" and c.chart is None


def test_build_tier1_chart_routes_filobass_to_verified(tmp_path: Path):
    # A FiloBass-tagged tier-1 track keeps the authoritative FiloBass source even
    # when the MusicXML is absent here (then it is simply unresolved, not charted
    # from the generic volume form).
    c = charts.build_tier1_chart(
        _trk(54, "vol_054/14 - Autumn Leaves.mp3", why=["filobass:4"]), tmp_path
    )
    assert c.source == "filobass_musicxml"


# ---------------------------------------------------------------------------
# Upgraded (sub-bar) harmonic rhythm for the complex tier-1 forms.
# ---------------------------------------------------------------------------
def test_upgraded_bars_transposes_and_subdivides():
    # Jazz blues in F (key_pc 5): bar 8 is the iii-VI (Am7 D7) turnaround cell.
    bars = charts.upgraded_bars(charts.JAZZ_BLUES_FORM, 5)
    assert bars[0] == "F7"
    assert bars[7] == ["Am7", "D7"]
    assert bars[10] == ["F7", "D7"]
    assert bars[11] == ["Gm7", "C7"]
    assert len(bars) == 12


def test_vol42_blues_gets_jazz_blues_upgrade(tmp_path: Path):
    c = charts.build_tier1_chart(_trk(42, "vol_042/x - 08 - F.mp3"), tmp_path)
    assert c.form == "blues_major" and c.key == "F" and c.bars_per_chorus == 12
    assert "upgraded:jazz_blues" in c.source
    bars = c.chart["bars"]
    # The turnaround/ii-V bars carry two chords each (sub-bar harmonic rhythm).
    assert bars[7] == ["Am7", "D7"]
    assert bars[11] == ["Gm7", "C7"]


def test_non_vol42_blues_stays_coarse(tmp_path: Path):
    # A plain blues in another volume keeps the one-chord-per-bar basic form.
    c = charts.build_tier1_chart(_trk(2, "vol_002/04 - Slow Blues In F.mp3"), tmp_path)
    assert c.form == "blues_major" and "upgraded" not in c.source
    assert all(isinstance(bar, str) for bar in c.chart["bars"])


def test_rhythm_changes_gets_bebop_upgrade(tmp_path: Path):
    c = charts.build_tier1_chart(_trk(47, "vol_047/01 - Bb Rhytm.mp3"), tmp_path)
    assert c.form == "rhythm_changes" and c.key == "Bb" and c.bars_per_chorus == 32
    assert "upgraded:rhythm_changes_bebop" in c.source
    bars = c.chart["bars"]
    # A-section bars change harmony mid-bar (I-VI | ii-V in Bb).
    assert bars[0] == ["Bbmaj7", "G7"]
    assert bars[1] == ["Cm7", "F7"]
    # The bridge stays one dominant held two bars (III7 ... = D7 in Bb).
    assert bars[16] == "D7" and bars[17] == "D7"


def test_minor_blues_not_upgraded(tmp_path: Path):
    c = charts.build_tier1_chart(_trk(57, "vol_057/03 - D Minor Blues.mp3"), tmp_path)
    assert c.form == "blues_minor" and "upgraded" not in c.source
    assert all(isinstance(bar, str) for bar in c.chart["bars"])


# ---------------------------------------------------------------------------
# Lead-sheet matching for the tune-specific tracks (JHT / MMA-songs).
# ---------------------------------------------------------------------------
def test_leadsheet_symbol_to_canonical_translates_operators():
    f = charts.leadsheet_symbol_to_canonical
    # JHT leadsheet operators.
    assert f("C^7") == "Cmaj7"
    assert f("G^") == "Gmaj"
    assert f("B%7") == "Bm7b5"
    assert f("Eo7") == "Edim7"
    assert f("Co") == "Cdim"
    assert f("Dm^7") == "Dmmaj7"
    assert f("C+") == "Caug"
    assert f("A-7") == "Am7"
    # MMA major, and plain passthrough.
    assert f("BbM7") == "Bbmaj7"
    assert f("F7") == "F7"
    assert f("Dm7") == "Dm7"
    assert f("Gsus") == "Gsus"
    # Slash bass is dropped; a bare root keeps its empty quality; junk is None.
    assert f("C7/E") == "C7"
    assert f("Ab") == "Ab"
    assert f("") is None
    assert f("N.C.") is None


def test_leadsheet_symbols_parse_to_chord_tones():
    from accompanist import aebersold as A

    # Every translated symbol must parse to pitch classes and a band label so
    # the aligned chart judges chord tones and emits valid CHORD tokens.
    for raw in ("C^7", "B%7", "Eo7", "Dm^7", "C+", "A-7", "BbM7", "F7", "Dm7"):
        canon = charts.leadsheet_symbol_to_canonical(raw)
        assert A.chord_to_pitch_classes(canon) is not None, raw
        assert A.to_band_chord_label(canon) is not None, raw


def test_leadsheet_bars_to_cells_sustain_and_subbar():
    # A held chord is one label; a half-bar change is a two-label cell; a chord
    # that sustains into the next bar carries across.
    onsets = [(0, 1, "Dm7"), (1, 1, "Dm7"), (1, 3, "G7"), (3, 1, "Cmaj7")]
    cells = charts.leadsheet_bars_to_cells(onsets, 4, 4)
    assert cells == ["Dm7", ["Dm7", "G7"], "G7", "Cmaj7"]


def test_leadsheet_bars_to_cells_quarter_bar_and_empty_lead():
    # Four distinct beats -> four sub-cells; a bar before the first onset is None.
    onsets = [(1, 1, "C7"), (1, 2, "F7"), (1, 3, "G7"), (1, 4, "A7")]
    cells = charts.leadsheet_bars_to_cells(onsets, 2, 4)
    assert cells == [None, ["C7", "F7", "G7", "A7"]]


def test_leadsheet_bars_to_cells_non_four_meter_single_cell():
    # A 3/4 tune collapses each bar to its downbeat chord (no odd-meter sub-bar).
    onsets = [(0, 1, "G7"), (0, 3, "C7"), (1, 1, "G7")]
    cells = charts.leadsheet_bars_to_cells(onsets, 2, 3)
    assert cells == ["G7", "G7"]


def _leadsheet_index():
    # A tiny stand-in for load_leadsheet_index: one tune, two sub-bar bars.
    return {
        "satin doll": charts._leadsheet_entry(
            "jht", "Satin Doll", "C", 2, [["Dm7", "G7"], ["Em7", "A7"]]
        )
    }


def test_match_leadsheet_chart_resolves_and_skips_on_miss():
    base = charts.TrackChart(
        aebersold_file="vol_054/08 - Satin Doll.mp3", volume=54, volume_title="MV",
        tune="Satin Doll", source="volume_form", form=None, key=None, key_pc=None,
        tempo=None, bars_per_chorus=None, status="unresolved", note="",
    )
    out = charts.match_leadsheet_chart(base, _leadsheet_index())
    assert out is not None and out.status == "resolved"
    assert out.form == "leadsheet" and out.bars_per_chorus == 2
    assert out.chart["bars"] == [["Dm7", "G7"], ["Em7", "A7"]]
    assert out.chart["leadsheet_source"] == "jht"

    miss = charts.TrackChart(
        aebersold_file="x", volume=88, volume_title="", tune="Lame Duck",
        source="volume_form", form=None, key=None, key_pc=None, tempo=None,
        bars_per_chorus=None, status="unresolved", note="",
    )
    assert charts.match_leadsheet_chart(miss, _leadsheet_index()) is None


def test_build_tier1_chart_uses_leadsheet_index(tmp_path: Path):
    track = _trk(54, "vol_054/08 - Satin Doll.mp3")
    # Without an index the tune-specific track stays unresolved; with one it is
    # charted from the lead sheet and keeps its own harmonic rhythm (no upgrade).
    assert charts.build_tier1_chart(track, tmp_path).status == "unresolved"
    c = charts.build_tier1_chart(track, tmp_path, _leadsheet_index())
    assert c.status == "resolved" and c.form == "leadsheet"
    assert "upgraded" not in c.source
    assert c.chart["bars"] == [["Dm7", "G7"], ["Em7", "A7"]]


def test_leadsheet_matched_chart_encodes_to_band_tokens(tmp_path: Path):
    # A lead-sheet-matched chart drives the full align -> score -> encode path to
    # valid band tokens on a synthetic transcription (the production dataset path).
    from accompanist import aebersold as A
    from accompanist.duet import band_tokenizer_config

    chart_doc = {
        "status": "resolved", "tune": "Satin Doll", "form": "leadsheet",
        "key": "C", "bars_per_chorus": 2,
        "chart": {"cycling": False, "bars": [["Dm7", "G7"], ["Em7", "A7"]],
                  "leadsheet_source": "jht", "leadsheet_title": "Satin Doll"},
    }
    n_bars = 8
    beats = [0.5 * i for i in range(n_bars * 4 + 4)]
    downbeats = [2.0 * i for i in range(n_bars)]
    bass = [A.TNote(pitch=50, onset=2.0 * i + 0.01, offset=2.0 * i + 0.5)
            for i in range(n_bars)]
    config = band_tokenizer_config()
    conf = A.anchor_chart_phase_detail(chart_doc, downbeats, beats, bass, [])
    alignment = A.align_chart(chart_doc, downbeats, beats, anchor_bar=conf.anchor)
    score, _ = A.build_score(bass, [], beats, alignment, config=config)
    ids = Tokenizer(config).encode_parts_ids(score)
    assert ids
    # The mid-bar chord change emits more than one distinct chord in the stream.
    assert len(score.chords) >= 2


# ---------------------------------------------------------------------------
# Dataset assembly + quality gate.
# ---------------------------------------------------------------------------
def _setup_derived(tmp_path: Path):
    """A tiny tier-1 manifest, charts and transcriptions under a tmp data dir."""
    aeb = tmp_path / "aebersold"
    (aeb / "derived" / "charts").mkdir(parents=True, exist_ok=True)
    (aeb / "derived" / "transcriptions").mkdir(parents=True, exist_ok=True)
    manifest = {"tracks": [
        {"volume": 84, "volume_title": "Dominant", "file": "vol_084/01 - C7.mp3",
         "stereo_layout": "split", "seconds": 60.0, "tiers": [1], "why": []},
        {"volume": 50, "volume_title": "Miles", "file": "vol_050/02 - Nardis.mp3",
         "stereo_layout": "split", "seconds": 60.0, "tiers": [1], "why": []},
    ]}
    (aeb / "manifest.json").write_text(json.dumps(manifest))

    from accompanist import aebersold as A

    tracks = {t.file: t for t in A.load_tier1_tracks(tmp_path)}
    good = tracks["vol_084/01 - C7.mp3"]
    bad = tracks["vol_050/02 - Nardis.mp3"]

    # A resolved one-chord C7 vamp: bass stating the root C (pc 0) on every bar,
    # so chord-tone agreement is high and the track passes the gate.
    good_chart = {
        "status": "resolved", "tune": "C7", "form": "dominant_vamp", "key": "C",
        "bars_per_chorus": 1, "chart": {"cycling": False, "bars": ["C7"]},
    }
    (aeb / "derived" / "charts" / f"{A.track_stem(good)}.json").write_text(
        json.dumps(good_chart)
    )
    n_bars = 30
    beats = [0.5 * i for i in range(n_bars * 4 + 4)]
    downbeats = [2.0 * i for i in range(n_bars)]
    bass = [{"pitch": 48, "onset": 2.0 * i + 0.01, "offset": 2.0 * i + 0.5,
             "velocity": 80, "confidence": 0.9} for i in range(n_bars)]
    piano = [{"pitch": 60, "onset": 2.0 * i + 0.01, "offset": 2.0 * i + 0.5,
              "velocity": 70, "confidence": 0.8} for i in range(n_bars)]
    (aeb / "derived" / "transcriptions" / f"{A.track_stem(good)}.json").write_text(
        json.dumps({"stem": A.track_stem(good), "beats_s": beats,
                    "downbeats_s": downbeats, "bass": bass, "piano": piano})
    )

    # An unresolved chart: transcribed, but excluded by the gate.
    bad_chart = {"status": "unresolved", "tune": "Nardis", "form": None,
                 "key": None, "bars_per_chorus": None, "chart": None}
    (aeb / "derived" / "charts" / f"{A.track_stem(bad)}.json").write_text(
        json.dumps(bad_chart)
    )
    (aeb / "derived" / "transcriptions" / f"{A.track_stem(bad)}.json").write_text(
        json.dumps({"stem": A.track_stem(bad), "beats_s": beats,
                    "downbeats_s": downbeats, "bass": bass, "piano": piano})
    )
    return good, bad


def test_assemble_track_gate_includes_and_excludes(tmp_path: Path):
    from accompanist.duet import band_tokenizer_config

    good, bad = _setup_derived(tmp_path)
    derived = tmp_path / "aebersold" / "derived"
    config = band_tokenizer_config()
    tk = Tokenizer(config)

    rec_good = dataset.assemble_track(good, derived, config, tk, min_len=4,
                                      min_rate=0.5, review_rate=0.6,
                                      min_judged=5, max_drift=5.0)
    assert rec_good["gate"]["include"] is True
    assert rec_good["gate"]["status"] == "included"
    assert "bass" in rec_good["parts"] and rec_good["ids"]
    assert rec_good["gate"]["anchor"] == 0  # one-chord vamp: no phase to recover

    rec_bad = dataset.assemble_track(bad, derived, config, tk, min_len=4,
                                     min_rate=0.5, review_rate=0.6,
                                     min_judged=5, max_drift=5.0)
    assert rec_bad["gate"]["include"] is False
    assert any("chart_status" in r for r in rec_bad["gate"]["reasons"])
    assert "ids" not in rec_bad


def test_assemble_track_missing_transcription_returns_none(tmp_path: Path):
    from accompanist import aebersold as A
    from accompanist.duet import band_tokenizer_config

    good, _ = _setup_derived(tmp_path)
    derived = tmp_path / "aebersold" / "derived"
    # Remove the transcription so the track is "not done yet".
    (derived / "transcriptions" / f"{A.track_stem(good)}.json").unlink()
    config = band_tokenizer_config()
    assert dataset.assemble_track(good, derived, config, Tokenizer(config),
                                  min_len=4, min_rate=0.5, review_rate=0.6,
                                  min_judged=5, max_drift=5.0) is None


def test_main_writes_split_dataset_and_quality_manifest(tmp_path: Path):
    from accompanist.dataset import read_dataset
    from accompanist.splits import SPLITS

    _setup_derived(tmp_path)
    out = tmp_path / "dataset"
    rc = dataset.main([
        "--data-dir", str(tmp_path), "--tier", "1", "--out", str(out),
        "--min-len", "4", "--min-judged", "5",
    ])
    assert rc == 0

    summary = json.loads((out / "summary.json").read_text())
    assert summary["coverage"]["transcribed"] == 2
    assert summary["coverage"]["included"] == 1
    assert summary["coverage"]["excluded"] == 1
    assert summary["totals"]["real_pairs"] == 1
    assert summary["totals"]["synthetic_pairs"] == 0

    quality = json.loads((out / "quality_manifest.json").read_text())
    assert len(quality["tracks"]) == 2
    statuses = {t["gate"]["status"] for t in quality["tracks"]}
    assert "included" in statuses and "excluded" in statuses

    # Every written split is readable with the band tokenizer meta.
    for split in SPLITS:
        if (out / split / "meta.json").is_file():
            read_dataset(out / split)


def test_default_out_dir_is_tier_aware(tmp_path: Path):
    derived = tmp_path / "aebersold" / "derived"
    # Tier 1 keeps the canonical path; other tiers get their own dir so a
    # tier-2 build never overwrites the tier-1 dataset.
    assert dataset.default_out_dir(derived, 1) == derived / "dataset"
    assert dataset.default_out_dir(derived, 2) == derived / "dataset_tier2"
    assert dataset.default_out_dir(derived, 0) == derived / "dataset_tier0"


def _setup_derived_tier2(tmp_path: Path):
    """A tiny tier-2 manifest, lead-sheet chart and transcription under tmp."""
    from accompanist import aebersold as A

    aeb = tmp_path / "aebersold"
    (aeb / "derived" / "charts").mkdir(parents=True, exist_ok=True)
    (aeb / "derived" / "transcriptions").mkdir(parents=True, exist_ok=True)
    manifest = {"tracks": [
        {"volume": 7, "volume_title": "Miles Davis", "file": "vol_007/02 - Four.mp3",
         "stereo_layout": "split", "seconds": 60.0, "tiers": [2],
         "why": ["chart:jht"]},
    ]}
    (aeb / "manifest.json").write_text(json.dumps(manifest))

    track = A.load_tracks(tmp_path, 2)[0]
    # A resolved lead-sheet-matched chart (tier-2's path): a one-chord C7 bar the
    # bass states cleanly, so chord-tone agreement clears the gate.
    chart = {
        "status": "resolved", "tune": "Four", "form": "leadsheet", "key": "C",
        "bars_per_chorus": 1,
        "chart": {"cycling": False, "bars": ["C7"],
                  "leadsheet_source": "jht", "leadsheet_title": "Four"},
    }
    (aeb / "derived" / "charts" / f"{A.track_stem(track)}.json").write_text(
        json.dumps(chart)
    )
    n_bars = 30
    beats = [0.5 * i for i in range(n_bars * 4 + 4)]
    downbeats = [2.0 * i for i in range(n_bars)]
    bass = [{"pitch": 48, "onset": 2.0 * i + 0.01, "offset": 2.0 * i + 0.5,
             "velocity": 80, "confidence": 0.9} for i in range(n_bars)]
    (aeb / "derived" / "transcriptions" / f"{A.track_stem(track)}.json").write_text(
        json.dumps({"stem": A.track_stem(track), "beats_s": beats,
                    "downbeats_s": downbeats, "bass": bass, "piano": []})
    )
    return track


def test_main_tier2_writes_separate_dataset_dir(tmp_path: Path):
    from accompanist.dataset import read_dataset
    from accompanist.splits import SPLITS

    _setup_derived_tier2(tmp_path)
    derived = tmp_path / "aebersold" / "derived"
    rc = dataset.main([
        "--data-dir", str(tmp_path), "--tier", "2",
        "--min-len", "4", "--min-judged", "5",
    ])
    assert rc == 0

    # Tier 2 lands in its own dir; the tier-1 dataset dir is left untouched.
    out = derived / "dataset_tier2"
    assert out.is_dir()
    assert not (derived / "dataset").exists()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["tier"] == 2
    assert summary["coverage"]["transcribed"] == 1
    assert summary["coverage"]["included"] == 1
    assert summary["totals"]["real_pairs"] == 1

    for split in SPLITS:
        if (out / split / "meta.json").is_file():
            read_dataset(out / split)


# ---------------------------------------------------------------------------
# FiloBass-verified holdout resolution (no home-relative fallback).
# ---------------------------------------------------------------------------
def test_default_holdout_path_prefers_env_then_data_then_sibling(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("AEBERSOLD_HOLDOUT", raising=False)
    data_dir = tmp_path / "data"
    (data_dir / "aebersold").mkdir(parents=True)
    assert dataset._default_holdout_path(data_dir) is None

    # Operator-reports copy beside $DATA_DIR (resolved from data_dir.parent).
    sibling = tmp_path / "operator-reports" / "aebersold"
    sibling.mkdir(parents=True)
    (sibling / "filobass_verified.json").write_text("[]")
    assert dataset._default_holdout_path(data_dir) == str(sibling / "filobass_verified.json")

    # A $DATA_DIR copy wins over the sibling.
    data_copy = data_dir / "aebersold" / "filobass_verified.json"
    data_copy.write_text("[]")
    assert dataset._default_holdout_path(data_dir) == str(data_copy)

    # An explicit env override wins over everything.
    env_file = tmp_path / "explicit.json"
    env_file.write_text("[]")
    monkeypatch.setenv("AEBERSOLD_HOLDOUT", str(env_file))
    assert dataset._default_holdout_path(data_dir) == str(env_file)


def test_default_holdout_path_has_no_home_relative_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("AEBERSOLD_HOLDOUT", raising=False)
    # A home tree that still holds the old hardcoded path must be ignored.
    fake_home = tmp_path / "home"
    legacy = fake_home / "devel" / "jazz-10km" / "operator-reports" / "aebersold"
    legacy.mkdir(parents=True)
    (legacy / "filobass_verified.json").write_text("[]")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    data_dir = tmp_path / "data"
    (data_dir / "aebersold").mkdir(parents=True)
    assert dataset._default_holdout_path(data_dir) is None
