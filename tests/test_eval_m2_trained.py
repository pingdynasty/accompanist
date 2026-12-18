"""Gate-safe tests for the trained-net M2 band decoder and real-pair wiring.

Everything here runs on CPU, offline, with no ``$DATA_DIR`` and no network. The
trained band is a tiny freshly-built transformer saved to a temp file (not a
committed binary), and the real-pair test subset is a handful of hand-built
multi-part sequences written as an ``accompanist-idseq-v1`` dataset with a
``records.jsonl`` -- the same shape as the stage_c real-source split, in
miniature. Musical quality is never asserted: the point is well-formed output
and correct wiring.
"""

import json
from pathlib import Path

import pytest
import torch

from accompanist.eval import (
    M2StubBand,
    TrainedBand,
    evaluate_m2_checkpoint,
    load_band_checkpoint,
    real_pair_statistics,
    save_band_stub_checkpoint,
    standard_chart_expectations,
)
from accompanist.eval.theory import Key
from accompanist.model import ModelConfig, build_model
from accompanist.tokenizer import MultiPartScore, Note, Tokenizer, TokenizerConfig, Vocabulary

PART_NAMES = ("performer", "bass", "piano", "drums", "melodic")
# Chord labels covering the charts the tests decode over (ii_V_I and blues in C).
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
    """The tokenizer config as the trainer records it (part_names included)."""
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


def _write_trained_band(
    path: Path, config: TokenizerConfig, key: Key | None = None, train_seq_len: int = 128
) -> Path:
    """Build a tiny multi-part transformer and save it in the trained format."""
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
        "train_seq_len": train_seq_len,
    }
    torch.save(data, path)
    return path


def _write_real_pair_dataset(path: Path, config: TokenizerConfig, pairs: list[tuple]) -> Path:
    """Write a multi-part idseq dataset with a records.jsonl (source/synthetic).

    ``pairs`` is a list of ``(source, synthetic, MultiPartScore)``. The meta's
    tokenizer dict keeps ``part_names`` so :func:`read_dataset` reads the stream
    back with the right vocabulary.
    """
    tokenizer = Tokenizer(config)
    path.mkdir(parents=True, exist_ok=True)
    seqs = [tokenizer.encode_parts_ids(score) for (_, _, score) in pairs]
    (path / "sequences.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in seqs)
    )
    records = [
        {"source": src, "synthetic": synth, "tune_id": f"tune-{i}", "stage": "c"}
        for i, (src, synth, _) in enumerate(pairs)
    ]
    (path / "records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    meta = {
        "format": "accompanist-idseq-v1",
        "split": "test",
        "num_sequences": len(seqs),
        "tokenizer": _tokenizer_dict(config),
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def _chorded_bars(config: TokenizerConfig, label: str, bars: int) -> dict[int, str]:
    """A chord label on every beat of ``bars`` bars, so chord-tone rate applies."""
    bpb = config.beats_per_bar
    return {beat: label for beat in range(bars * bpb)}


# -- Trained band decoder ------------------------------------------------------


def test_trained_band_decodes_wellformed(tmp_path):
    config = _band_config()
    ckpt_path = _write_trained_band(tmp_path / "band.ckpt", config)
    ckpt = load_band_checkpoint(ckpt_path)
    assert isinstance(ckpt.model, TrainedBand)
    assert ckpt.key == Key(0, "major")
    assert tuple(ckpt.config.part_names) == PART_NAMES

    ckpt.model.max_bars = 2
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    score = ckpt.model.accompany_chart(chart, ckpt.config, None)

    # Only accompaniment parts, each a valid part name; performer dropped.
    assert "performer" not in score.parts
    assert set(score.parts).issubset({"bass", "piano", "drums", "melodic"})
    # Every decoded note is grid-valid and within the configured pitch range.
    bpb = config.beats_per_bar
    for notes in score.parts.values():
        for n in notes:
            assert config.min_pitch <= n.pitch <= config.max_pitch
            assert n.start >= 0.0
            assert n.end > n.start
            assert n.end <= 2 * bpb + 1e-6  # within the capped two bars


def test_trained_band_recovers_chart_form(tmp_path):
    # The chart's chord/chorus conditioning is forced, so the decoded score's
    # own place markers agree with the chart (the chart is known-future input).
    config = _band_config()
    ckpt = load_band_checkpoint(_write_trained_band(tmp_path / "b.ckpt", config))
    ckpt.model.max_bars = 2
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    score = ckpt.model.accompany_chart(chart, ckpt.config, None)
    for beat, label in score.chords.items():
        bar = beat // config.beats_per_bar
        assert label == chart.label_for_bar(bar)
    assert score.choruses  # a chorus marker was emitted


def test_trained_band_respects_max_bars(tmp_path):
    config = _band_config()
    ckpt = load_band_checkpoint(_write_trained_band(tmp_path / "b.ckpt", config))
    ckpt.model.max_bars = 1
    # A blues chorus is 12 bars; the cap limits the decode to one bar.
    chart = standard_chart_expectations(["blues_major"], [0], choruses=1)[0]
    score = ckpt.model.accompany_chart(chart, ckpt.config, None)
    max_beat = max((int(b) for b in score.chords), default=0)
    assert max_beat < config.beats_per_bar  # only bar 0's beats carry a chord


def test_trained_band_places_performer_blocks(tmp_path):
    # The performer is forced into the stream before the band at each tick it
    # sounds, so the model conditions on it (the training ordering).
    config = _band_config()
    ckpt = load_band_checkpoint(_write_trained_band(tmp_path / "b.ckpt", config))
    band = ckpt.model
    performer = [Note(72, 90, float(b), b + 0.4) for b in range(4)]
    blocks = band._performer_blocks(performer)
    assert blocks  # at least one tick carries a performer block
    from accompanist.tokenizer import TokenType

    for block in blocks.values():
        assert block[0].type is TokenType.PART
        assert block[0].value == "performer"


def test_trained_band_runs_through_evaluate_m2(tmp_path):
    # The trained decoder drives the full M2 three-group harness end to end.
    config = _band_config()
    ckpt_path = _write_trained_band(tmp_path / "b.ckpt", config)
    out = tmp_path / "eval"
    result = evaluate_m2_checkpoint(
        ckpt_path,
        out_dir=out,
        history_path=out / "history.jsonl",
        chart_names=["ii_V_I"],
        key_pcs=[0],
        choruses=1,
    )
    assert result.report_path.exists()
    report = result.report_path.read_text()
    for heading in ("Group 1", "Group 2", "Group 3"):
        assert heading in report
    assert result.form.chord_position_error_rate is not None


# -- De-degenerated decode (sampling + per-part density floor) ------------------


def _score_signature(score) -> dict:
    """A comparable summary of a decoded score (pitches and times per part)."""
    return {
        part: [(n.pitch, round(n.start, 6), round(n.end, 6), n.velocity) for n in notes]
        for part, notes in sorted(score.parts.items())
    }


def test_sampling_decode_is_reproducible(tmp_path):
    # The default decode samples, but a fixed seed reproduces it exactly, so the
    # gate and the authoritative score are deterministic.
    config = _band_config()
    ckpt = load_band_checkpoint(_write_trained_band(tmp_path / "b.ckpt", config))
    assert not ckpt.model.greedy  # the de-degenerated decode is the default
    ckpt.model.max_bars = 3
    ckpt.model.seed = 7
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    first = ckpt.model.accompany_chart(chart, ckpt.config, None)
    second = ckpt.model.accompany_chart(chart, ckpt.config, None)
    assert _score_signature(first) == _score_signature(second)


def test_density_floor_keeps_melodic_voice_sounding(tmp_path):
    # The per-part minimum-density floor forces the melodic voice (last in the
    # part order, so the greedy decode could skip it every tick) to sound at
    # least about once per bar, so it is never left near-silent.
    config = _band_config()
    ckpt = load_band_checkpoint(_write_trained_band(tmp_path / "b.ckpt", config))
    band = ckpt.model
    band.max_bars = 4
    band.min_onsets_per_bar = 1.0
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    score = band.accompany_chart(chart, ckpt.config, None)
    melodic = score.parts.get("melodic", [])
    # Four decoded bars with a one-onset-per-bar floor: at least one per bar
    # (minus a boundary allowance).
    assert len(melodic) >= 3


def test_density_floor_off_is_allowed(tmp_path):
    # With the floor disabled the decode still produces well-formed output; the
    # floor is an independent, switchable lever.
    config = _band_config()
    ckpt = load_band_checkpoint(_write_trained_band(tmp_path / "b.ckpt", config))
    band = ckpt.model
    band.max_bars = 2
    band.min_onsets_per_bar = 0.0
    assert band.floor_gap == 0
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    score = band.accompany_chart(chart, ckpt.config, None)
    for notes in score.parts.values():
        for n in notes:
            assert config.min_pitch <= n.pitch <= config.max_pitch
            assert n.end > n.start


def test_greedy_decode_selectable_and_deterministic(tmp_path):
    # Greedy stays selectable for the before/after comparison and is deterministic
    # by construction (argmax, no sampling).
    config = _band_config()
    ckpt = load_band_checkpoint(_write_trained_band(tmp_path / "b.ckpt", config))
    band = ckpt.model
    band.greedy = True
    band.max_bars = 3
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    first = band.accompany_chart(chart, ckpt.config, None)
    second = band.accompany_chart(chart, ckpt.config, None)
    assert _score_signature(first) == _score_signature(second)


def test_evaluate_m2_records_decode_provenance(tmp_path):
    # The eval records the decode mode and seed so the authoritative score states
    # the exact decode it used; --greedy-decode toggles the mode.
    config = _band_config()
    ckpt_path = _write_trained_band(tmp_path / "b.ckpt", config)
    out = tmp_path / "eval"
    result = evaluate_m2_checkpoint(
        ckpt_path,
        out_dir=out,
        history_path=out / "history.jsonl",
        chart_names=["ii_V_I"],
        key_pcs=[0],
        choruses=1,
        decode_seed=11,
    )
    decode = result.provenance["decode"]
    assert decode["mode"] == "sampling"
    assert decode["seed"] == 11
    assert decode["min_onsets_per_bar"] > 0
    metrics = json.loads((result.report_path.parent / "metrics.json").read_text())
    assert metrics["provenance"]["decode"]["seed"] == 11
    assert "Band decode: sampling (seed 11" in result.report_path.read_text()

    greedy = evaluate_m2_checkpoint(
        ckpt_path,
        out_dir=out,
        history_path=out / "history.jsonl",
        chart_names=["ii_V_I"],
        key_pcs=[0],
        choruses=1,
        greedy_decode=True,
    )
    assert greedy.provenance["decode"]["mode"] == "greedy"


# -- Loader dispatch -----------------------------------------------------------


def test_loader_dispatches_trained_and_stub(tmp_path):
    trained = load_band_checkpoint(_write_trained_band(tmp_path / "t.ckpt", _band_config()))
    assert isinstance(trained.model, TrainedBand)
    stub_dir = save_band_stub_checkpoint(tmp_path / "stub", key=Key(0, "major"))
    stub = load_band_checkpoint(stub_dir)
    assert isinstance(stub.model, M2StubBand)


def test_trained_checkpoint_without_part_names_rejected(tmp_path):
    # A single-part (M1) trained model is not a band.
    config = TokenizerConfig()  # no part_names
    vocab_size = len(Vocabulary(config))
    mc = ModelConfig(vocab_size=vocab_size, d_model=16, n_layers=1, n_heads=2, position="rotary")
    net = build_model(mc, seed=0)
    path = tmp_path / "m1.ckpt"
    torch.save(
        {
            "format": "accompanist-model-v1",
            "tokenizer": {
                "steps_per_beat": 4,
                "beats_per_bar": 4,
                "num_voices": 4,
                "min_pitch": 21,
                "max_pitch": 108,
                "velocity_bins": 32,
                "microtiming_bins": 8,
                "chord_labels": [],
                "max_choruses": 0,
                "part_names": [],
                "ticks_per_beat": 480,
            },
            "model": mc.as_dict(),
            "state_dict": net.state_dict(),
        },
        path,
    )
    with pytest.raises(ValueError):
        load_band_checkpoint(path)


def test_unknown_trained_format_rejected(tmp_path):
    path = tmp_path / "x.ckpt"
    torch.save({"format": "something-else", "model": {}}, path)
    with pytest.raises(NotImplementedError):
        load_band_checkpoint(path)


# -- Real-pair test subsets ----------------------------------------------------


def _real_pair_fixture(tmp_path) -> tuple[TokenizerConfig, Path]:
    config = _band_config()
    bpb = config.beats_per_bar
    c7 = [0, 4, 7, 10]  # C7 chord tones as pitch classes -> pick MIDI in range
    bass = [Note(36 + c7[b % len(c7)], 80, float(b), b + 0.9) for b in range(2 * bpb)]
    piano = [Note(60 + c7[b % len(c7)], 70, float(b), b + 0.8) for b in range(2 * bpb)]
    drums = [Note(36, 90, float(b), b + 0.25) for b in range(2 * bpb)]
    drums += [Note(42, 70, b + 0.5, b + 0.75) for b in range(2 * bpb)]
    performer = [Note(72, 95, float(b), b + 0.5) for b in range(2 * bpb)]
    chords = _chorded_bars(config, "C7", 2)
    pairs = [
        ("filobass", False, MultiPartScore(parts={"bass": bass}, chords=chords)),
        ("groove", False, MultiPartScore(parts={"drums": drums})),
        (
            "jazzsamba",
            False,
            MultiPartScore(
                parts={"bass": bass, "piano": piano, "performer": performer}, chords=chords
            ),
        ),
        ("filobass", True, MultiPartScore(parts={"bass": bass}, chords=chords)),  # synthetic
    ]
    path = _write_real_pair_dataset(tmp_path / "real_pairs", config, pairs)
    return config, path


def test_real_pair_statistics_measures_ranges(tmp_path):
    _, path = _real_pair_fixture(tmp_path)
    rp = real_pair_statistics(path)
    assert set(rp.sources) == {"filobass", "groove", "jazzsamba"}
    assert rp.real_sequences == 3  # the synthetic pair is excluded
    assert rp.skipped_synthetic == 1
    assert rp.sequence_counts == {"filobass": 1, "groove": 1, "jazzsamba": 1}
    # None of the DEL5 real-pair sources are missing from this fixture.
    assert rp.missing == []
    # The bass part carries chord-tone agreement (a chord track was supplied) and
    # groove statistics; drums carry only groove statistics.
    assert "chord_tone_rate" in rp.by_source["filobass"]["bass"]
    assert "note_density" in rp.by_source["groove"]["drums"]
    assert "chord_tone_rate" not in rp.by_source["groove"]["drums"]
    # The reference map is keyed <source>:<part> and tagged with the part's kind.
    ref = rp.reference["sources"]
    assert ref["filobass:bass"]["kind"] == "bass"
    assert ref["groove:drums"]["kind"] == "drums"
    assert ref["jazzsamba:piano"]["kind"] == "harmony"


def test_real_pair_statistics_missing_source(tmp_path):
    config = _band_config()
    chords = _chorded_bars(config, "C7", 2)
    bass = [Note(36, 80, float(b), b + 0.9) for b in range(8)]
    pairs = [("filobass", False, MultiPartScore(parts={"bass": bass}, chords=chords))]
    path = _write_real_pair_dataset(tmp_path / "rp", config, pairs)
    rp = real_pair_statistics(path)
    assert "JazzSAMBA" in rp.missing and "Groove" in rp.missing
    assert "FiloBass" not in rp.missing


def test_evaluate_m2_with_real_pairs(tmp_path):
    config = _band_config()
    _, real_path = _real_pair_fixture(tmp_path)
    stub = save_band_stub_checkpoint(tmp_path / "stub", config=config, key=Key(0, "major"))
    out = tmp_path / "eval"
    result = evaluate_m2_checkpoint(
        stub,
        out_dir=out,
        history_path=out / "history.jsonl",
        chart_names=["ii_V_I"],
        key_pcs=[0],
        choruses=1,
        real_pairs_path=real_path,
    )
    assert result.real_pairs is not None
    assert set(result.real_pairs.sources) == {"filobass", "groove", "jazzsamba"}
    assert result.real_pair_parts  # band output compared against real ranges
    report = result.report_path.read_text()
    assert "Real-pair test subsets" in report
    assert "Band output vs the real ranges" in report
    metrics = json.loads((result.report_path.parent / "metrics.json").read_text())
    assert "real_pairs" in metrics
    assert metrics["real_pairs"]["real_sequences"] == 3
    # The real-pair numbers are kept apart from the committed-reference Group 2.
    assert "ranges" in metrics["real_pairs"]


def test_evaluate_m2_without_real_pairs_has_no_real_section(tmp_path):
    config = _band_config()
    stub = save_band_stub_checkpoint(tmp_path / "stub", config=config, key=Key(0, "major"))
    out = tmp_path / "eval"
    result = evaluate_m2_checkpoint(
        stub,
        out_dir=out,
        history_path=out / "history.jsonl",
        chart_names=["ii_V_I"],
        key_pcs=[0],
        choruses=1,
    )
    assert result.real_pairs is None
    report = result.report_path.read_text()
    assert "Real-pair test subsets" not in report
    metrics = json.loads((result.report_path.parent / "metrics.json").read_text())
    assert "real_pairs" not in metrics
