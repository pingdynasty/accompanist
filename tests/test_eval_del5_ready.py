"""Gate-safe tests for the DEL5-ready M2 evaluation.

Two gaps are closed here and both are covered: the real harmonic-agreement path
(measured against a charted real subset, since the aligned real stems carry no
chord track) and the tractable form/chord-position scan (a documented decode cap
whose realized coverage is reported, without weakening the correctness check).

Everything runs on CPU, offline, with no ``$DATA_DIR`` and no network. The
charted real subset is a handful of hand-built MusicXML strings; the trained
band is a tiny freshly-built transformer saved to a temp file.
"""

import json
from pathlib import Path

import torch

from accompanist.eval import (
    chord_tones_from_kind,
    evaluate_m2_checkpoint,
    filobass_harmonic_agreement,
    real_pair_statistics,
    save_band_stub_checkpoint,
    score_bass_chord_tone_rate,
)
from accompanist.eval.theory import Key
from accompanist.model import ModelConfig, build_model
from accompanist.tokenizer import MultiPartScore, Note, Tokenizer, TokenizerConfig, Vocabulary

PART_NAMES = ("performer", "bass", "piano", "drums", "melodic")
CHORD_LABELS = ("C7", "F7", "G7", "Dm7", "Cmaj7", "Cm7", "Fm7")


def _band_config(**overrides) -> TokenizerConfig:
    base = dict(
        steps_per_beat=4,
        beats_per_bar=4,
        num_voices=4,
        chord_labels=CHORD_LABELS,
        max_choruses=4,
        part_names=PART_NAMES,
    )
    base.update(overrides)
    return TokenizerConfig(**base)


def _tokenizer_dict(config: TokenizerConfig) -> dict:
    return {
        "steps_per_beat": config.steps_per_beat,
        "beats_per_bar": config.beats_per_bar,
        "num_voices": config.num_voices,
        "min_pitch": config.min_pitch,
        "max_pitch": config.max_pitch,
        "velocity_bins": config.velocity_bins,
        "microtiming_bins": config.microtiming_bins,
        "chord_labels": list(config.chord_labels),
        "max_choruses": config.max_choruses,
        "part_names": list(config.part_names),
        "ticks_per_beat": config.ticks_per_beat,
    }


def _write_trained_band(path: Path, config: TokenizerConfig, key: Key | None = None) -> Path:
    key = key or Key(0, "major")
    vocab_size = len(Vocabulary(config))
    model_config = ModelConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        max_seq_len=128,
        position="rotary",
    )
    net = build_model(model_config, seed=0)
    data = {
        "format": "accompanist-model-v1",
        "tokenizer": _tokenizer_dict(config),
        "model": model_config.as_dict(),
        "state_dict": net.state_dict(),
        "key": {"tonic": key.tonic, "mode": key.mode},
        "train_seq_len": 128,
    }
    torch.save(data, path)
    return path


def _write_real_pair_dataset(path: Path, config: TokenizerConfig, pairs: list[tuple]) -> Path:
    tokenizer = Tokenizer(config)
    path.mkdir(parents=True, exist_ok=True)
    seqs = [tokenizer.encode_parts_ids(score) for (_, _, score) in pairs]
    (path / "sequences.jsonl").write_text("".join(json.dumps(s) + "\n" for s in seqs))
    records = [
        {"source": src, "synthetic": synth, "tune_id": f"tune-{i}", "stage": "c"}
        for i, (src, synth, _) in enumerate(pairs)
    ]
    (path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    meta = {
        "format": "accompanist-idseq-v1",
        "split": "test",
        "num_sequences": len(seqs),
        "tokenizer": _tokenizer_dict(config),
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def _score_xml(measures: list[tuple[str | None, list[str]]]) -> str:
    """A one-part MusicXML score. Each measure is (chord-or-None, [pitch names]).

    A pitch name is like ``C3``/``F#3``/``Eb2``; a chord is a ``(step, kind)``
    pair written as ``"C:maj7"`` (``None`` leaves the previous chord in force).
    """
    out = ['<score-partwise><part id="P1">']
    for i, (chord, pitches) in enumerate(measures, start=1):
        out.append(f'<measure number="{i}">')
        if chord is not None:
            step, alter, kind = _parse_chord_spec(chord)
            alter_el = f"<root-alter>{alter}</root-alter>" if alter else ""
            out.append(
                f"<harmony><root><root-step>{step}</root-step>{alter_el}</root>"
                f'<kind text="{kind}">other</kind></harmony>'
            )
        for p in pitches:
            step, alter, octave = _parse_pitch(p)
            alter_el = f"<alter>{alter}</alter>" if alter else ""
            out.append(
                f"<note><pitch><step>{step}</step>{alter_el}"
                f"<octave>{octave}</octave></pitch></note>"
            )
        out.append("</measure>")
    out.append("</part></score-partwise>")
    return "".join(out)


def _parse_chord_spec(spec: str) -> tuple[str, int, str]:
    name, kind = spec.split(":", 1)
    step = name[0]
    alter = 0
    if len(name) > 1:
        alter = 1 if name[1] == "#" else -1
    return step, alter, kind


def _parse_pitch(p: str) -> tuple[str, int, int]:
    step = p[0]
    rest = p[1:]
    alter = 0
    if rest and rest[0] in "#b":
        alter = 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return step, alter, int(rest)


# -- Real harmonic-agreement path ---------------------------------------------


def test_chord_tones_from_kind_covers_filobass_qualities():
    # The common FiloBass kinds reduce to the base chord tones used for the band.
    assert sorted(chord_tones_from_kind(0, "maj7")) == [0, 4, 7, 11]
    assert sorted(chord_tones_from_kind(0, "m7")) == [0, 3, 7, 10]
    assert sorted(chord_tones_from_kind(0, "7")) == [0, 4, 7, 10]
    assert sorted(chord_tones_from_kind(0, "m7b5")) == [0, 3, 6, 10]
    # An extended/altered dominant reduces to its base dominant seventh.
    assert chord_tones_from_kind(0, "7b9") == chord_tones_from_kind(0, "7")
    assert chord_tones_from_kind(0, "7#11") == chord_tones_from_kind(0, "7")
    # A slash bass is dropped; the tones are the chord's.
    assert chord_tones_from_kind(5, "maj7/Eb") == chord_tones_from_kind(5, "maj7")
    # An unknown kind falls back to a dominant seventh, not an error.
    assert chord_tones_from_kind(0, "weird") == chord_tones_from_kind(0, "7")


def test_score_bass_chord_tone_rate_counts_against_document_order():
    # Cmaj7 {0,4,7,11}: C yes, E yes, F# no. D7b9->D7 {2,6,9,0}: D yes, F# yes.
    xml = _score_xml([("C:maj7", ["C3", "E3", "F#3"]), ("D:7b9", ["D3", "F#3"])])
    chord_tones, judged = score_bass_chord_tone_rate(xml)
    assert (chord_tones, judged) == (4, 5)


def test_score_bass_skips_notes_before_first_chord():
    # Notes before any chord are not judged; a rest is never counted.
    xml = _score_xml([(None, ["C3", "E3"]), ("C:maj7", ["C3"])])
    chord_tones, judged = score_bass_chord_tone_rate(xml)
    assert (chord_tones, judged) == (1, 1)


def _write_charts_dir(path: Path, scores: dict[str, str]) -> Path:
    musicxml = path / "musicxml"
    musicxml.mkdir(parents=True, exist_ok=True)
    for name, xml in scores.items():
        (musicxml / f"{name}.xml").write_text(xml)
    return path


def test_filobass_harmonic_agreement_reads_charts(tmp_path):
    root = _write_charts_dir(
        tmp_path / "filobass",
        {
            "tune-a": _score_xml([("C:maj7", ["C3", "E3"]), ("D:7", ["D3", "A3"])]),
            "tune-b": _score_xml([("F:m7", ["F3", "Ab3", "B3"])]),  # one non-chord-tone
        },
    )
    ha = filobass_harmonic_agreement(root)
    assert ha.source == "filobass" and ha.part == "bass"
    assert ha.tracks == 2
    assert len(ha.rates) == 2
    assert ha.summary is not None
    assert 0.0 <= ha.summary["low"] <= ha.summary["high"] <= 1.0
    assert ha.data_dir.endswith("musicxml")


def test_filobass_harmonic_agreement_no_harmony_yields_no_range(tmp_path):
    root = _write_charts_dir(
        tmp_path / "fb", {"no-chords": _score_xml([(None, ["C3", "E3", "G3"])])}
    )
    ha = filobass_harmonic_agreement(root)
    assert ha.rates == []
    assert ha.summary is None
    assert ha.judged_notes == 0


def _real_pairs_without_chords(tmp_path) -> tuple[TokenizerConfig, Path]:
    config = _band_config()
    bpb = config.beats_per_bar
    # No chords dict on the real stems: harmonic agreement is not measurable here.
    bass = [Note(36, 80, float(b), b + 0.9) for b in range(2 * bpb)]
    drums = [Note(36, 90, float(b), b + 0.25) for b in range(2 * bpb)]
    drums += [Note(42, 70, b + 0.5, b + 0.75) for b in range(2 * bpb)]
    pairs = [
        ("filobass", False, MultiPartScore(parts={"bass": bass})),
        ("groove", False, MultiPartScore(parts={"drums": drums})),
    ]
    path = _write_real_pair_dataset(tmp_path / "real_pairs", config, pairs)
    return config, path


def test_real_pair_statistics_folds_charted_harmonic(tmp_path):
    _, data = _real_pairs_without_chords(tmp_path)
    charts = _write_charts_dir(
        tmp_path / "fb",
        {
            "a": _score_xml([("C:7", ["C3", "E3", "G3", "Bb3"]), ("F:7", ["F3", "A3"])]),
            "b": _score_xml([("G:m7", ["G3", "Bb3", "D3"])]),
        },
    )
    rp = real_pair_statistics(data, filobass_charts_path=charts)

    # The aligned stems alone give groove-only ranges; the charts add the real
    # harmonic (chord-tone) range on the FiloBass bass.
    assert "chord_tone_rate" in rp.by_source["filobass"]["bass"]
    assert "chord_tone_rate" not in rp.by_source["groove"]["drums"]
    assert rp.reference["sources"]["filobass:bass"]["metrics"].get("chord_tone_rate")
    assert rp.harmonic_sources == ["filobass"]
    assert "groove" in rp.groove_only_sources
    assert "filobass" in rp.harmonic
    assert rp.harmonic["filobass"]["rated_tracks"] == 2
    # FiloBass is present (its charts were read), so it is not reported missing.
    assert "FiloBass" not in rp.missing


def test_real_pair_statistics_harmonic_marks_source_present(tmp_path):
    # A dataset carrying no FiloBass at all, but FiloBass charts supplied: the
    # harmonic range exists and FiloBass counts as present.
    config = _band_config()
    bpb = config.beats_per_bar
    drums = [Note(36, 90, float(b), b + 0.25) for b in range(2 * bpb)]
    pairs = [("groove", False, MultiPartScore(parts={"drums": drums}))]
    data = _write_real_pair_dataset(tmp_path / "rp", config, pairs)
    charts = _write_charts_dir(
        tmp_path / "fb", {"a": _score_xml([("C:7", ["C3", "E3", "G3"])])}
    )
    rp = real_pair_statistics(data, filobass_charts_path=charts)
    assert "FiloBass" not in rp.missing
    assert rp.reference["sources"]["filobass:bass"]["kind"] == "bass"
    assert "chord_tone_rate" in rp.by_source["filobass"]["bass"]


# -- Tractable form/chord-position scan ---------------------------------------


def test_max_decode_bars_caps_scan_and_reports_coverage(tmp_path):
    config = _band_config()
    ckpt_path = _write_trained_band(tmp_path / "band.ckpt", config)
    out = tmp_path / "eval"
    # A 12-bar blues over 3 choruses requests 36 bars; the cap decodes only 2.
    result = evaluate_m2_checkpoint(
        ckpt_path,
        out_dir=out,
        history_path=out / "history.jsonl",
        chart_names=["blues_major"],
        key_pcs=[0],
        choruses=3,
        max_decode_bars=2,
    )
    cov = result.provenance["scan_coverage"]
    assert cov["max_decode_bars"] == 2
    assert cov["requested_bars_total"] == 36
    assert cov["decoded_bars_total"] == 2
    assert cov["fully_decoded"] is False
    # The correctness check is still computed over the decoded beats.
    assert result.form.chord_position_error_rate is not None
    report = result.report_path.read_text()
    assert "representative sample" in report
    metrics = json.loads((result.report_path.parent / "metrics.json").read_text())
    assert metrics["provenance"]["scan_coverage"]["decoded_bars_total"] == 2


def test_stub_scan_reports_full_coverage(tmp_path):
    config = _band_config()
    stub = save_band_stub_checkpoint(tmp_path / "stub", config=config, key=Key(0, "major"))
    out = tmp_path / "eval"
    result = evaluate_m2_checkpoint(
        stub,
        out_dir=out,
        history_path=out / "history.jsonl",
        chart_names=["ii_V_I"],
        key_pcs=[0, 5],
        choruses=2,
    )
    cov = result.provenance["scan_coverage"]
    # ii_V_I is 4 bars/chorus x 2 choruses x 2 keys = 16 bars, all decoded.
    assert cov["fully_decoded"] is True
    assert cov["decoded_bars_total"] == cov["requested_bars_total"] == 16
    report = result.report_path.read_text()
    assert "full requested coverage" in report


def test_evaluate_m2_with_filobass_charts_end_to_end(tmp_path):
    config = _band_config()
    _, data = _real_pairs_without_chords(tmp_path)
    charts = _write_charts_dir(
        tmp_path / "fb",
        {"a": _score_xml([("C:7", ["C3", "E3", "G3", "Bb3"]), ("F:7", ["F3", "A3", "C3"])])},
    )
    stub = save_band_stub_checkpoint(tmp_path / "stub", config=config, key=Key(0, "major"))
    out = tmp_path / "eval"
    result = evaluate_m2_checkpoint(
        stub,
        out_dir=out,
        history_path=out / "history.jsonl",
        chart_names=["ii_V_I"],
        key_pcs=[0],
        choruses=1,
        real_pairs_path=data,
        filobass_charts_path=charts,
    )
    assert result.real_pairs is not None
    assert result.real_pairs.harmonic_sources == ["filobass"]
    report = result.report_path.read_text()
    assert "Harmonic (chord-tone) agreement range from: filobass" in report
    metrics = json.loads((result.report_path.parent / "metrics.json").read_text())
    assert metrics["real_pairs"]["harmonic_sources"] == ["filobass"]
    # The band's bass is compared against the real harmonic range.
    bass_cmp = result.real_pair_parts.get("bass")
    assert bass_cmp is not None
    assert "chord_tone_rate" in bass_cmp.comparisons
