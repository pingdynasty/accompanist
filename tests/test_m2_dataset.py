"""Offline tests for the DEL5 M2 band dataset builder (scripts/build_m2_dataset.py).

These exercise the builder's assembly on tiny synthetic inputs: stage (a) and
(b) are driven by an injected fake renderer (so no MMA binary is launched), and
the stage (c) adapters run on in-memory fake tracks (so no ``$DATA_DIR`` and no
network). No training happens. The one thing the real builder does that these
never do is call MMA; everything else -- chart/solo chord derivation, coupling,
scoring, splitting, dataset writing -- is the production code path.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import mido
import pytest

from accompanist.charts import make_render_set
from accompanist.dataset import read_dataset
from accompanist.duet import (
    band_tokenizer_config,
    make_band_pair,
    make_band_score,
    split_band_pairs,
    write_band_dataset,
)
from accompanist.splits import SPLITS
from accompanist.tokenizer import Note, Token, Tokenizer, TokenType, Vocabulary


def _load_builder():
    path = Path(__file__).resolve().parent.parent / "scripts" / "build_m2_dataset.py"
    spec = importlib.util.spec_from_file_location("build_m2_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


@pytest.fixture
def config():
    return band_tokenizer_config(max_choruses=4)


@pytest.fixture
def tokenizer(config):
    return Tokenizer(config)


def fake_band(_mma_text: str) -> dict[str, list[Note]]:
    """A fixed synthetic band, standing in for an MMA render (no subprocess)."""
    return {
        "bass": [Note(40 + i, 85, float(i), float(i) + 1.0) for i in range(8)],
        "piano": [Note(60, 65, float(2 * i), 2 * i + 1.0) for i in range(4)]
        + [Note(64, 65, float(2 * i), 2 * i + 1.0) for i in range(4)],
        "drums": [Note(36, 100, float(i), i + 0.25) for i in range(8)]
        + [Note(42, 70, i + 0.5, i + 0.75) for i in range(8)],
    }


# -- offline chord / solo helpers -------------------------------------------
def test_chart_chords_and_choruses():
    chords, choruses, total_beats = builder.chart_chords_and_choruses(
        "ii_V_I", key_pc=0, choruses=2, beats_per_bar=4
    )
    # ii-V-I in C: Dm7 G7 Cmaj7 Cmaj7, every beat of a bar carries its chord.
    assert chords[0] == "Dm7"
    assert chords[4] == "G7"
    assert chords[8] == "Cmaj7"
    # Two choruses of a 4-bar form -> 8 bars, 32 beats, chorus index per bar.
    assert total_beats == 32
    assert choruses[0] == 0 and choruses[4] == 1


def _solo_stream(tokenizer, melody, raw_chords, choruses_by_bar):
    """Weave CHORD/CHORUS markers into an encoded melody, as the Weimar loader does."""
    config = tokenizer.config
    spb = config.steps_per_beat
    spbar = config.steps_per_bar
    chord_at = {beat * spb: sym for beat, sym in raw_chords.items()}
    out: list[Token] = []
    bar = -1
    for tok in tokenizer.encode(melody):
        if tok.type is TokenType.BAR:
            bar += 1
            out.append(tok)
            if bar in choruses_by_bar:
                out.append(Token(TokenType.CHORUS, choruses_by_bar[bar]))
        elif tok.type is TokenType.POSITION:
            out.append(tok)
            step = bar * spbar + tok.value
            if step in chord_at:
                out.append(Token(TokenType.CHORD, chord_at[step]))
        else:
            out.append(tok)
    return out


def test_solo_chart_and_mapped_chords(tokenizer):
    melody = [Note(72, 80, 0.0, 0.5), Note(74, 80, 1.0, 1.5)]
    # Weimar shorthand: "C-7" is Cm7, "F7" stays F7.
    tokens = _solo_stream(tokenizer, melody, {0: "C-7", 4: "F7"}, {0: 0})
    solo = SimpleNamespace(tokens=tokens, title="Blue Train", melid=1)
    mel, raw, choruses, total_beats = builder.solo_chart(solo, tokenizer)
    assert [n.pitch for n in mel] == [72, 74]
    assert raw[0] == "C-7"
    assert choruses == {0: 0}
    per_beat = builder.mapped_chords(raw, total_beats)
    assert per_beat[0] == "Cm7"  # mapped from the Weimar symbol
    text = builder.mma_text_from_chords(per_beat, 4, tempo=160, groove="Swing")
    assert "Tempo 160" in text and "Groove Swing" in text


# -- stage (a) --------------------------------------------------------------
def test_build_stage_a_empty_performer_band(config, tokenizer):
    specs = make_render_set(tempos=[160], charts=["ii_V_I"], keys=[0, 2], choruses=2, seed=0)
    pairs, stats = builder.build_stage_a(specs, config, tokenizer, fake_band, min_len=8)
    assert len(pairs) == 2
    assert stats["units"] == 2
    # The tune is the chart (all keys share it); stage and tag are set.
    assert {p.tune_id for p in pairs} == {"ii_V_I"}
    assert all(p.stage == "a" and p.synthetic for p in pairs)
    # No performer part in stage (a); the band carries chords.
    score = tokenizer.decode_parts_ids(pairs[0].ids)
    assert "performer" not in score.parts
    assert set(score.parts) <= {"bass", "piano", "drums"}
    assert score.chords


# -- stage (b) --------------------------------------------------------------
def test_build_stage_b_couples_and_transposes(config, tokenizer):
    melody = [Note(72, 80, 0.0, 0.25), Note(74, 80, 0.5, 0.75), Note(76, 80, 1.0, 1.25)]
    tokens = _solo_stream(tokenizer, melody, {0: "C-7", 1: "F7"}, {0: 0})
    solo = SimpleNamespace(tokens=tokens, title="Solar", melid=7)
    pairs, stats = builder.build_stage_b(
        [solo], config, tokenizer, fake_band, offsets=[0, 2], tempo=160,
        groove="Swing", min_len=8,
    )
    # One pair per transposition key, all tagged stage (b), synthetic, same tune.
    assert len(pairs) == 2
    assert {p.key for p in pairs} == {"C", "D"}
    assert all(p.stage == "b" and p.synthetic for p in pairs)
    assert {p.tune_id for p in pairs} == {"solar"}
    assert all(p.split_group == "tune:solar" for p in pairs)
    # The coupling ran over the whole band.
    assert set(stats["coupling"]) == {"bass", "piano", "drums"}
    score = tokenizer.decode_parts_ids(pairs[0].ids)
    assert "performer" in score.parts


# -- stage (c) adapters -----------------------------------------------------
def test_filobass_adapter_bass_only(config, tokenizer):
    tracks = [
        SimpleNamespace(
            notes=[Note(40, 85, 0.0, 1.0), Note(43, 85, 1.0, 2.0)],
            name="Doxy",
            title="Doxy",
        )
    ]
    pairs = builder.filobass_band_pairs(tracks, config, tokenizer, min_len=4)
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.source == "filobass" and not pair.synthetic and pair.stage == "c"
    assert pair.split_group == "tune:doxy"
    assert set(tokenizer.decode_parts_ids(pair.ids).parts) == {"bass"}


def test_groove_adapter_drums_only_grouped_by_drummer(config, tokenizer):
    perfs = [
        SimpleNamespace(
            notes=[Note(36, 100, float(i), i + 0.25) for i in range(8)],
            id="drummer1/session1/5",
        )
    ]
    pairs = builder.groove_band_pairs(perfs, config, tokenizer, min_len=4)
    assert len(pairs) == 1
    assert pairs[0].tune_id == "drummer1"  # split groups by drummer
    assert pairs[0].split_group == ""  # Groove has no cross-source tune identity
    assert set(tokenizer.decode_parts_ids(pairs[0].ids).parts) == {"drums"}


def test_jazzsamba_adapter_horns_and_bass(config, tokenizer):
    take = Path("async/songs/song_x/preferred")
    tracks = [
        SimpleNamespace(
            notes=[Note(72, 90, 0.0, 0.5), Note(74, 90, 1.0, 1.5)],
            instrument="trumpet",
            title="Song X",
            midi_path=take / "trumpet.transcribed.derived.mid",
        ),
        SimpleNamespace(
            notes=[Note(60, 80, 0.0, 0.5), Note(62, 80, 1.0, 1.5)],
            instrument="saxophone_tenor",
            title="Song X",
            midi_path=take / "sax.transcribed.derived.mid",
        ),
        SimpleNamespace(
            notes=[Note(40, 85, float(i), float(i) + 1.0) for i in range(4)],
            instrument="bass",
            title="Song X",
            midi_path=take / "bass.transcribed.derived.mid",
        ),
    ]
    pairs = builder.jazzsamba_band_pairs(tracks, config, tokenizer, min_len=4)
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.source == "jazzsamba" and not pair.synthetic
    assert pair.split_group == "tune:song x"
    parts = tokenizer.decode_parts_ids(pair.ids).parts
    # First horn is the performer, second horn the melodic voice, plus the bass.
    assert set(parts) == {"performer", "melodic", "bass"}


# -- stage (c) over the real loaders (no MMA, no $DATA_DIR) -----------------
def _write_drum_midi(path: Path, *, beats: int = 4, stack: int = 5) -> None:
    """A drum MIDI with ``stack`` simultaneous hits on each of ``beats`` beats.

    Written with raw MIDI so ``load_groove`` reads it through its own tokenizer:
    a beat with five coincident hits needs more than the band's four voices,
    which is exactly the drum polyphony the Groove loader's wider voice budget
    exists for.
    """
    pitches = [36, 38, 42, 46, 49][:stack]
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    for beat in range(beats):
        for i, pitch in enumerate(pitches):
            gap = 240 if (beat > 0 and i == 0) else 0
            track.append(mido.Message("note_on", note=pitch, velocity=100, channel=9, time=gap))
        for i, pitch in enumerate(pitches):
            dur = 240 if i == 0 else 0
            track.append(mido.Message("note_off", note=pitch, velocity=0, channel=9, time=dur))
    mid.save(str(path))


def test_build_stage_c_groove_polyphony_uses_loader_voice_budget(
    tmp_path, config, tokenizer
):
    """build_stage_c must not force the 4-voice band tokenizer on Groove.

    A real drum performance stacks more than four coincident hits; the Groove
    loader reads it with its own wider voice budget, and the builder thins each
    part to the band budget only when it assembles the score. Forcing the band
    tokenizer onto the loader (the earlier bug) rejected the performance while
    merely reading its notes.
    """
    groove_dir = tmp_path / "groove"
    groove_dir.mkdir()
    _write_drum_midi(groove_dir / "perf.mid", beats=4, stack=5)
    (groove_dir / "info.csv").write_text(
        "id,style,bpm,time_signature,split,midi_filename\n"
        "drummerX/s1/1,jazz/swing,140,4-4,train,perf.mid\n"
    )

    # No filobass/ or jazzsamba/ under tmp_path, so only Groove contributes.
    pairs, stats = builder.build_stage_c(tmp_path, config, tokenizer, min_len=4)

    assert stats["filobass"] == "not present"
    assert stats["jazzsamba"] == "not present"
    assert stats["groove"] == {"performances": 1, "pairs": 1}
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.source == "groove" and not pair.synthetic and pair.stage == "c"
    assert pair.tune_id == "drummerX"
    # The drums survive, thinned to the band's voice budget.
    score = tokenizer.decode_parts_ids(pair.ids)
    assert set(score.parts) == {"drums"}
    starts: dict[float, int] = {}
    for note in score.parts["drums"]:
        starts[note.start] = starts.get(note.start, 0) + 1
    assert max(starts.values()) <= config.num_voices


# -- holdout + full dataset write -------------------------------------------
def test_resolve_dataset_holdout(tmp_path, config, tokenizer):
    tracks = [SimpleNamespace(notes=[Note(40, 85, 0.0, 1.0)], name="Doxy", title="Doxy")]
    pairs = builder.filobass_band_pairs(tracks, config, tokenizer, min_len=1)
    holdout_file = tmp_path / "filobass_verified.json"
    holdout_file.write_text(json.dumps([{"tune": "Doxy", "status": "verified"}]))
    holdout = builder.resolve_dataset_holdout(pairs, holdout_file)
    assert holdout == frozenset({"tune:doxy"})
    # No file -> empty holdout.
    assert builder.resolve_dataset_holdout(pairs, None) == frozenset()


def test_full_staged_write_has_all_stages(tmp_path, config, tokenizer):
    specs = make_render_set(tempos=[160], charts=["ii_V_I"], keys=[0], choruses=2, seed=0)
    pairs = []
    pairs += builder.build_stage_a(specs, config, tokenizer, fake_band, min_len=8)[0]
    melody = [Note(72, 80, 0.0, 0.25), Note(74, 80, 1.0, 1.25)]
    solo = SimpleNamespace(
        tokens=_solo_stream(tokenizer, melody, {0: "C-7"}, {0: 0}),
        title="Solar",
        melid=7,
    )
    pairs += builder.build_stage_b(
        [solo], config, tokenizer, fake_band, offsets=[0], tempo=160, groove="Swing",
        min_len=8,
    )[0]
    pairs += builder.filobass_band_pairs(
        [SimpleNamespace(notes=[Note(40, 85, 0.0, 2.0)], name="Doxy", title="Doxy")],
        config,
        tokenizer,
        min_len=4,
    )
    summary = write_band_dataset(tmp_path / "m2", pairs, config)
    stages = set(summary["by_stage_source_split"])
    assert stages == {"a", "b", "c"}
    # Every split dir reads back with the band vocabulary intact.
    for split in SPLITS:
        ds = read_dataset(tmp_path / "m2" / split)
        assert len(Vocabulary(ds.config)) == len(tokenizer.vocab)


# -- Aebersold tier-1 fold into stage (c) -----------------------------------
def _aeb_pair(config, tokenizer, name, *, part="bass", n=12):
    """One synthetic aebersold-tagged band pair for a named tune."""
    notes = [Note(40 + (i % 12), 85, float(i), float(i) + 1.0) for i in range(n)]
    score = make_band_score({part: notes}, config)
    return make_band_pair(
        score,
        tokenizer,
        source="aebersold",
        tune_id=name,
        synthetic=False,
        stage="c",
        split_group=f"tune:{name.casefold()}",
    )


def _write_aebersold_fixture(path, config, tokenizer, names, *, holdout=frozenset()):
    """Write a tiny pre-built aebersold tier-1 dataset (real pipeline output shape)."""
    pairs = [_aeb_pair(config, tokenizer, name) for name in names]
    return write_band_dataset(path, pairs, config, seed=0, holdout=holdout)


def test_aebersold_tier1_pairs_roundtrip_preserves_split(tmp_path, config, tokenizer):
    names = [f"Tune {i}" for i in range(12)]
    summary = _write_aebersold_fixture(
        tmp_path / "aeb", config, tokenizer, names, holdout=frozenset({"tune:tune 0"})
    )

    pairs, stats = builder.aebersold_tier1_pairs(tmp_path / "aeb", config, tokenizer)

    # Every written pair comes back, tagged aebersold / stage c / not synthetic.
    assert stats["pairs"] == len(names) == len(pairs)
    assert all(p.source == "aebersold" and p.stage == "c" and not p.synthetic for p in pairs)
    # Per-split counts and tokens match the pre-built summary.
    for split in SPLITS:
        assert stats["by_prebuilt_split"][split]["pairs"] == summary["splits"][split]["pairs"]
        assert stats["by_prebuilt_split"][split]["tokens"] == summary["splits"][split]["tokens"]
    # The recorded holdout groups are surfaced for the caller to reapply.
    assert stats["holdout_groups"] == summary["holdout_groups"] == ["tune:tune 0"]

    # Re-splitting the reconstructed pairs with the recorded holdout reproduces
    # the pre-built train/validation/test assignment exactly.
    rebuilt = split_band_pairs(
        pairs, seed=0, holdout=frozenset(stats["holdout_groups"])
    )
    for split in SPLITS:
        assert len(rebuilt[split]) == summary["splits"][split]["pairs"]


def test_aebersold_tier1_pairs_vocab_mismatch_fails_loudly(tmp_path, config, tokenizer):
    _write_aebersold_fixture(tmp_path / "aeb", config, tokenizer, ["A", "B", "C"])
    # Corrupt one split's tokenizer meta so part_names/vocab no longer match.
    meta_path = tmp_path / "aeb" / "train" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["tokenizer"]["part_names"] = ["performer", "bass", "piano", "drums"]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="tokenizer meta does not match"):
        builder.aebersold_tier1_pairs(tmp_path / "aeb", config, tokenizer)


def test_aebersold_tier1_pairs_rejects_non_aebersold_record(tmp_path, config, tokenizer):
    _write_aebersold_fixture(tmp_path / "aeb", config, tokenizer, ["A", "B", "C"])
    rec_path = tmp_path / "aeb" / "train" / "records.jsonl"
    lines = rec_path.read_text().splitlines()
    first = json.loads(lines[0])
    first["source"] = "filobass"
    lines[0] = json.dumps(first)
    rec_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="non-aebersold record"):
        builder.aebersold_tier1_pairs(tmp_path / "aeb", config, tokenizer)


def test_build_stage_c_folds_aebersold(tmp_path, config, tokenizer):
    _write_aebersold_fixture(
        tmp_path / "aebersold" / "derived" / "dataset",
        config,
        tokenizer,
        [f"Tune {i}" for i in range(6)],
    )
    # No filobass/jazzsamba/groove under tmp_path, so only Aebersold contributes.
    pairs, stats = builder.build_stage_c(tmp_path, config, tokenizer, min_len=4)

    assert stats["filobass"] == "not present"
    assert isinstance(stats["aebersold"], dict)
    assert stats["aebersold"]["pairs"] == 6
    assert len(pairs) == 6
    assert all(p.source == "aebersold" for p in pairs)


def test_build_stage_c_no_aebersold_opt_out(tmp_path, config, tokenizer):
    _write_aebersold_fixture(
        tmp_path / "aebersold" / "derived" / "dataset",
        config,
        tokenizer,
        ["A", "B", "C"],
    )
    pairs, stats = builder.build_stage_c(
        tmp_path, config, tokenizer, min_len=4, include_aebersold=False
    )
    assert pairs == []
    assert stats["aebersold"] == "disabled (--no-aebersold)"


def test_aebersold_fold_stays_tune_disjoint_across_sources(tmp_path, config, tokenizer):
    """A verified tune held out of Aebersold keeps its stage-c copy in test too.

    This is the disjointness the main build enforces by unioning the Aebersold
    recorded holdout groups into the write holdout: a cross-source copy of a
    held-out tune follows it to the test split rather than leaking into train.
    """
    aeb = _aeb_pair(config, tokenizer, "Autumn Leaves")
    # A FiloBass copy of the same tune (same cross-source split group).
    fb_notes = [Note(45, 80, float(i), float(i) + 1.0) for i in range(12)]
    fb = make_band_pair(
        make_band_score({"bass": fb_notes}, config),
        tokenizer,
        source="filobass",
        tune_id="Autumn Leaves",
        synthetic=False,
        stage="c",
        split_group="tune:autumn leaves",
    )
    holdout = frozenset({"tune:autumn leaves"})
    by_split = split_band_pairs([aeb, fb], seed=0, holdout=holdout)
    assert {p.source for p in by_split["test"]} == {"aebersold", "filobass"}
    assert by_split["train"] == [] and by_split["validation"] == []


# -- Mixed/replay fine-tune split (DEL5 lever (b)) --------------------------
def _syn_pair(config, tokenizer, name, *, source="weimar", stage="b", n=12):
    """One synthetic band pair for a named tune (a stand-in stage (a)/(b) pair)."""
    notes = [Note(50 + (i % 10), 80, float(i), float(i) + 1.0) for i in range(n)]
    score = make_band_score({"bass": notes, "piano": notes}, config)
    return make_band_pair(
        score,
        tokenizer,
        source=source,
        tune_id=name,
        synthetic=True,
        stage=stage,
        split_group=f"tune:{name.casefold()}",
    )


def _write_stage_fixture(path, config, tokenizer, pairs):
    return write_band_dataset(path, pairs, config, seed=0)


def test_build_mixed_split_composition_and_readback(tmp_path, config, tokenizer):
    real = [_aeb_pair(config, tokenizer, f"Real {i}") for i in range(12)]
    synth = [_syn_pair(config, tokenizer, f"Synth {i}") for i in range(40)]
    real_summary = _write_stage_fixture(tmp_path / "real", config, tokenizer, real)
    _write_stage_fixture(tmp_path / "synth", config, tokenizer, synth)

    out = tmp_path / "mix"
    summary = builder.build_mixed_split(
        tmp_path / "real", [tmp_path / "synth"], out, config, tokenizer, ratio=1.0, seed=0
    )

    # Real pairs are taken whole per split; synthetic is sampled at ratio 1:1.
    for split in ("train", "validation"):
        real_n = real_summary["splits"][split]["pairs"]
        assert summary["splits"][split]["real_pairs"] == real_n
        assert summary["splits"][split]["synth_pairs"] == round(1.0 * real_n)
        assert not summary["splits"][split]["synth_oversampled"]
        assert summary["splits"][split]["real_by_source"].get("aebersold") == real_n
        assert set(summary["splits"][split]["synth_by_source"]) <= {"weimar"}
    # The test split is the real test pairs unchanged (no synthetic).
    assert summary["splits"]["test"]["synth_pairs"] == 0
    assert summary["splits"]["test"]["pairs"] == real_summary["splits"]["test"]["pairs"]

    # Every mixed split dir reads back with the band vocabulary and part set intact.
    for split in ("train", "validation", "test"):
        ds = read_dataset(out / split)
        assert len(Vocabulary(ds.config)) == len(tokenizer.vocab)
        assert list(ds.config.part_names) == list(tokenizer.config.part_names)
        assert all(0 <= i < len(tokenizer.vocab) for s in ds.sequences for i in s)


def test_build_mixed_split_oversamples_a_small_synth_pool(tmp_path, config, tokenizer):
    real = [_aeb_pair(config, tokenizer, f"Real {i}") for i in range(12)]
    synth = [_syn_pair(config, tokenizer, f"Synth {i}") for i in range(4)]
    _write_stage_fixture(tmp_path / "real", config, tokenizer, real)
    _write_stage_fixture(tmp_path / "synth", config, tokenizer, synth)

    summary = builder.build_mixed_split(
        tmp_path / "real", [tmp_path / "synth"], tmp_path / "mix", config, tokenizer,
        ratio=3.0, seed=0,
    )
    train = summary["splits"]["train"]
    # Target 3x the real count exceeds the tiny synthetic pool, so it oversamples.
    assert train["synth_pairs"] == round(3.0 * train["real_pairs"])
    assert train["synth_pairs"] > train["synth_pool"]
    assert train["synth_oversampled"] is True


def test_build_mixed_split_vocab_mismatch_fails_loudly(tmp_path, config, tokenizer):
    real = [_aeb_pair(config, tokenizer, f"Real {i}") for i in range(6)]
    synth = [_syn_pair(config, tokenizer, f"Synth {i}") for i in range(6)]
    _write_stage_fixture(tmp_path / "real", config, tokenizer, real)
    _write_stage_fixture(tmp_path / "synth", config, tokenizer, synth)
    # Corrupt the synthetic train tokenizer meta so the vocab/part set no longer
    # matches the band config; the mix must refuse rather than fold bad ids.
    meta_path = tmp_path / "synth" / "train" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["tokenizer"]["max_pitch"] = meta["tokenizer"]["max_pitch"] + 1
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="does not match"):
        builder.build_mixed_split(
            tmp_path / "real", [tmp_path / "synth"], tmp_path / "mix", config,
            tokenizer, ratio=1.0, seed=0,
        )


def test_build_mixed_split_rejects_tune_leak_across_train_val(tmp_path, config, tokenizer):
    # Hand-build stage dirs that put the SAME tune in both train and validation,
    # which must never survive into the mix. (write_band_dataset would never do
    # this; this exercises the guard directly.)
    leak = _aeb_pair(config, tokenizer, "Leak Tune")
    other = _aeb_pair(config, tokenizer, "Other Tune")
    builder._write_band_split_dir(tmp_path / "real" / "train", "train", [leak], config)
    builder._write_band_split_dir(
        tmp_path / "real" / "validation", "validation", [leak], config
    )
    builder._write_band_split_dir(tmp_path / "real" / "test", "test", [other], config)
    synth = [_syn_pair(config, tokenizer, f"Synth {i}") for i in range(6)]
    _write_stage_fixture(tmp_path / "synth", config, tokenizer, synth)
    with pytest.raises(ValueError, match="leak across train/validation"):
        builder.build_mixed_split(
            tmp_path / "real", [tmp_path / "synth"], tmp_path / "mix", config,
            tokenizer, ratio=1.0, seed=0,
        )
