"""Offline tests for duet-pair encoding, tagging, splitting and the dataset.

These use tiny pre-rendered MIDI fixtures under ``tests/fixtures/duet/`` (a
performer melody and a bass line) and never launch MMA, a subprocess, the
network or ``$DATA_DIR``.
"""

from pathlib import Path

import pytest

from accompanist.dataset import DATASET_FORMAT, read_dataset
from accompanist.duet import (
    ACCOMPANIMENT_VOICE,
    PERFORMER_VOICE,
    SOURCE_FILOBASS,
    SOURCE_MMA,
    SOURCE_WEIMAR,
    DuetPair,
    band_chord_labels,
    band_tokenizer_config,
    clamp_pitches,
    fit_polyphony,
    key_offsets,
    make_band_pair,
    make_band_score,
    make_pair,
    monophonic,
    pair_ids,
    read_records,
    split_band_pairs,
    split_pairs,
    transpose_chord_label,
    transpose_notes,
    transpose_score,
    transposed_pairs,
    write_band_dataset,
    write_duet_dataset,
)
from accompanist.eval.sequences import iter_onsets
from accompanist.splits import SPLITS, resolve_holdout
from accompanist.tokenizer import (
    Note,
    Tokenizer,
    TokenizerConfig,
    TokenType,
    Vocabulary,
)

FIXTURES = Path(__file__).parent / "fixtures" / "duet"


@pytest.fixture
def tokenizer() -> Tokenizer:
    return Tokenizer(TokenizerConfig())


@pytest.fixture
def performer(tokenizer: Tokenizer) -> list[Note]:
    return tokenizer.read_midi(FIXTURES / "performer.mid")


@pytest.fixture
def bass(tokenizer: Tokenizer) -> list[Note]:
    return tokenizer.read_midi(FIXTURES / "bass.mid")


def _voice_order_sorted(tokens) -> bool:
    """Every tick's VOICE tokens appear in ascending voice index."""
    voices: list[int] = []
    ok = True
    for tok in tokens:
        if tok.type is TokenType.POSITION:
            if voices != sorted(voices):
                ok = False
            voices = []
        elif tok.type is TokenType.VOICE:
            voices.append(tok.value)
    if voices != sorted(voices):
        ok = False
    return ok


def test_fixtures_load(performer, bass):
    assert len(performer) == 5
    assert len(bass) == 4


def test_pair_places_parts_on_distinct_voices(tokenizer, performer, bass):
    ids = pair_ids(performer, bass, tokenizer)
    tokens = tokenizer.vocab.decode_ids(ids)
    onsets = list(iter_onsets(tokens, tokenizer.config))

    performer_pitches = {n.pitch for n in performer}
    bass_pitches = {n.pitch for n in bass}
    for ev in onsets:
        if ev.pitch in performer_pitches and ev.pitch not in bass_pitches:
            assert ev.voice == PERFORMER_VOICE
        if ev.pitch in bass_pitches and ev.pitch not in performer_pitches:
            assert ev.voice == ACCOMPANIMENT_VOICE
    # Both parts are represented.
    voices = {ev.voice for ev in onsets}
    assert PERFORMER_VOICE in voices
    assert ACCOMPANIMENT_VOICE in voices


def test_performer_precedes_accompaniment_each_tick(tokenizer, performer, bass):
    ids = pair_ids(performer, bass, tokenizer)
    tokens = tokenizer.vocab.decode_ids(ids)
    assert _voice_order_sorted(tokens)


def test_pair_requires_performer_voice_below_accompaniment(tokenizer, performer, bass):
    with pytest.raises(ValueError):
        pair_ids(performer, bass, tokenizer, performer_voice=1, accompaniment_voice=0)


def test_pair_round_trips_notes(tokenizer, performer, bass):
    ids = pair_ids(performer, bass, tokenizer)
    notes = tokenizer.decode_ids(ids)
    by_voice: dict[int, list[Note]] = {}
    for n in notes:
        by_voice.setdefault(n.voice, []).append(n)
    assert len(by_voice[PERFORMER_VOICE]) == len(performer)
    assert len(by_voice[ACCOMPANIMENT_VOICE]) == len(bass)
    assert {n.pitch for n in by_voice[ACCOMPANIMENT_VOICE]} == {n.pitch for n in bass}


def test_make_pair_tags_synthetic_and_real(tokenizer, performer, bass):
    syn = make_pair(
        performer, bass, tokenizer, source=SOURCE_WEIMAR, tune_id="Blue Monk", synthetic=True
    )
    real = make_pair(
        performer, bass, tokenizer, source=SOURCE_FILOBASS, tune_id="Doxy", synthetic=False
    )
    assert syn.synthetic is True
    assert real.synthetic is False
    assert syn.source == SOURCE_WEIMAR
    assert real.source == SOURCE_FILOBASS


def test_key_offsets_distinct_and_nearest():
    offsets = key_offsets(12)
    assert len(offsets) == 12
    assert len({o % 12 for o in offsets}) == 12
    assert max(offsets) <= 6
    assert min(offsets) >= -5
    assert key_offsets(1) == [0]
    with pytest.raises(ValueError):
        key_offsets(13)


def test_transpose_notes_fold_into_range(tokenizer):
    config = tokenizer.config
    notes = [Note(config.max_pitch, 80, 0.0, 1.0), Note(config.min_pitch, 80, 1.0, 2.0)]
    up = transpose_notes(notes, 5, config)
    for n in up:
        assert config.min_pitch <= n.pitch <= config.max_pitch
    # Pitch class is preserved under octave folding.
    assert up[0].pitch % 12 == (config.max_pitch + 5) % 12
    down = transpose_notes(notes, -5, config)
    for n in down:
        assert config.min_pitch <= n.pitch <= config.max_pitch


def test_transposed_pairs_same_tune_one_per_key(tokenizer, performer, bass):
    pairs = list(
        transposed_pairs(
            performer,
            bass,
            tokenizer,
            source=SOURCE_WEIMAR,
            tune_id="Blue Monk",
            synthetic=True,
            offsets=key_offsets(12),
            key_name=lambda o: str(o),
        )
    )
    assert len(pairs) == 12
    assert {p.tune_id for p in pairs} == {"Blue Monk"}
    assert len({p.key for p in pairs}) == 12
    # Transposition changes the ids, so keys are genuinely different renditions.
    assert len({tuple(p.ids) for p in pairs}) > 1


def test_monophonic_drops_overlap_and_shared_onset():
    notes = [
        Note(60, 80, 0.0, 2.0),
        Note(64, 80, 0.0, 1.0),  # shares onset -> dropped
        Note(67, 80, 1.0, 3.0),  # overlaps the first -> clipped by ordering
    ]
    mono = monophonic(notes)
    assert len(mono) == 2
    for a, b in zip(mono, mono[1:], strict=False):
        assert a.end <= b.start + 1e-9


def _distinct_tunes_across_sources():
    tk = Tokenizer(TokenizerConfig())
    perf = tk.read_midi(FIXTURES / "performer.mid")
    bs = tk.read_midi(FIXTURES / "bass.mid")
    pairs: list[DuetPair] = []
    for i in range(30):
        pairs.append(
            make_pair(
                perf, bs, tk, source=SOURCE_WEIMAR, tune_id=f"tune-{i}", synthetic=True
            )
        )
    for i in range(10):
        pairs.append(
            make_pair(
                perf, bs, tk, source=SOURCE_FILOBASS, tune_id=f"real-{i}", synthetic=False
            )
        )
    return pairs


def test_split_by_tune_is_disjoint():
    pairs = _distinct_tunes_across_sources()
    by_split = split_pairs(pairs)
    assert set(by_split) == set(SPLITS)
    tune_to_split: dict[tuple[str, str], str] = {}
    for split, items in by_split.items():
        for p in items:
            key = (p.source, p.tune_id)
            if key in tune_to_split:
                assert tune_to_split[key] == split
            else:
                tune_to_split[key] = split
    # Every tune placed exactly once, and all three splits used with enough tunes.
    assert len(tune_to_split) == 40
    assert sum(len(v) for v in by_split.values()) == len(pairs)


def test_transpositions_of_a_tune_share_a_split(tokenizer, performer, bass):
    pairs = list(
        transposed_pairs(
            performer,
            bass,
            tokenizer,
            source=SOURCE_WEIMAR,
            tune_id="Solar",
            synthetic=True,
            offsets=key_offsets(12),
            key_name=lambda o: str(o),
        )
    )
    by_split = split_pairs(pairs)
    non_empty = [s for s, items in by_split.items() if items]
    assert len(non_empty) == 1


def test_write_duet_dataset_round_trips(tmp_path, tokenizer):
    pairs = _distinct_tunes_across_sources()
    summary = write_duet_dataset(tmp_path / "ds", pairs, tokenizer.config)
    assert summary["format"] == DATASET_FORMAT
    assert summary["totals"]["pairs"] == len(pairs)

    total = 0
    for split in SPLITS:
        split_dir = tmp_path / "ds" / split
        ds = read_dataset(split_dir)  # raises if not accompanist-idseq-v1
        records = read_records(split_dir)
        assert len(records) == len(ds)  # sidecar aligns with sequences
        total += len(ds)
        for ids, rec in zip(ds.sequences, records, strict=True):
            assert ids  # non-empty id sequence
            assert "synthetic" in rec and "source" in rec and "tune_id" in rec
    assert total == len(pairs)


def test_real_test_subset_selectable(tmp_path, tokenizer):
    pairs = _distinct_tunes_across_sources()
    write_duet_dataset(tmp_path / "ds", pairs, tokenizer.config)
    real_total = 0
    for split in SPLITS:
        ds = read_dataset(tmp_path / "ds" / split)
        records = read_records(tmp_path / "ds" / split)
        real_ids = [
            ids
            for ids, rec in zip(ds.sequences, records, strict=True)
            if not rec["synthetic"]
        ]
        real_total += len(real_ids)
        # The sidecar lets the evaluation pick the real subset of any split.
        assert all(
            rec["source"] == SOURCE_FILOBASS
            for rec in records
            if not rec["synthetic"]
        )
    assert real_total == 10


# ---------------------------------------------------------------------------
# Milestone 2: multi-part band pairs. Tiny in-memory scores only; no MMA, no
# subprocess, no network, no $DATA_DIR.
# ---------------------------------------------------------------------------
BAND_PARTS = ("performer", "bass", "piano", "drums", "melodic")


@pytest.fixture
def band_tokenizer() -> Tokenizer:
    return Tokenizer(band_tokenizer_config(max_choruses=4))


def _onset_pitch_set(notes):
    return sorted((round(n.start, 6), n.pitch) for n in notes)


def _band_score():
    performer = [Note(72, 95, 0.0, 0.5), Note(74, 95, 1.0, 1.5)]
    bass = [Note(40 + i, 85, float(i), float(i) + 1.0) for i in range(8)]
    piano = [Note(60, 65, 0.0, 1.0), Note(64, 65, 0.0, 1.0), Note(67, 65, 0.0, 1.0)]
    drums = [Note(36, 100, float(i), float(i) + 0.25) for i in range(8)]
    return {"performer": performer, "bass": bass, "piano": piano, "drums": drums}


def test_band_config_reserves_parts_and_chords():
    config = band_tokenizer_config(max_choruses=4)
    assert config.part_names == BAND_PARTS
    assert config.num_voices == 4
    labels = band_chord_labels()
    # Every chart and Weimar chord quality, in all 12 keys, is representable.
    for label in ("C7", "Gbm7", "Abmaj7", "Dm7b5", "Esus4", "F"):
        assert label in labels
    assert set(config.chord_labels) == set(labels)


def test_make_band_score_round_trips_every_part(band_tokenizer):
    score = make_band_score(
        _band_score(), band_tokenizer.config, chords={0: "C7", 4: "F7"}, choruses={0: 0}
    )
    pair = make_band_pair(
        score, band_tokenizer, source=SOURCE_MMA, tune_id="blues", synthetic=True, stage="a"
    )
    assert all(0 <= i < len(band_tokenizer.vocab) for i in pair.ids)
    recovered = band_tokenizer.decode_parts_ids(pair.ids)
    for name in ("performer", "bass", "piano", "drums"):
        assert _onset_pitch_set(recovered.parts[name]) == _onset_pitch_set(
            score.parts[name]
        ), name
    assert recovered.chords == score.chords


def test_make_band_score_rejects_unknown_part(band_tokenizer):
    with pytest.raises(ValueError):
        make_band_score({"guitar": [Note(40, 85, 0.0, 1.0)]}, band_tokenizer.config)


def test_make_band_score_drops_empty_parts(band_tokenizer):
    score = make_band_score(
        {"bass": [Note(40, 85, 0.0, 1.0)], "piano": []}, band_tokenizer.config
    )
    assert set(score.parts) == {"bass"}


def test_fit_polyphony_caps_simultaneous_voices():
    # Six notes share an onset; a 4-voice budget keeps only four.
    notes = [Note(60 + i, 70, 0.0, 1.0) for i in range(6)]
    kept = fit_polyphony(notes, 4)
    assert len(kept) == 4
    # A within-budget chord is untouched.
    assert len(fit_polyphony(notes[:3], 4)) == 3


def test_clamp_pitches_into_range(band_tokenizer):
    config = band_tokenizer.config
    notes = [Note(200, 80, 0.0, 1.0), Note(1, 80, 1.0, 2.0)]
    clamped = clamp_pitches(notes, config)
    assert all(config.min_pitch <= n.pitch <= config.max_pitch for n in clamped)


def test_make_band_score_fits_drum_polyphony(band_tokenizer):
    # Eight simultaneous drum hits must fit the 4-voice band budget and encode.
    drums = [Note(35 + i, 100, 0.0, 0.25) for i in range(8)]
    score = make_band_score({"drums": drums}, band_tokenizer.config)
    pair = make_band_pair(
        score, band_tokenizer, source=SOURCE_MMA, tune_id="x", synthetic=True, stage="a"
    )
    recovered = band_tokenizer.decode_parts_ids(pair.ids)
    assert len(recovered.parts["drums"]) == 4


def test_transpose_chord_label_moves_root_keeps_quality():
    assert transpose_chord_label("C7", 2) == "D7"
    assert transpose_chord_label("Bbm7", 2) == "C7"[:1] + "m7"  # Bb -> C
    assert transpose_chord_label("Gbmaj7", 1) == "Gmaj7"
    assert transpose_chord_label("F", -5) == "C"
    # An unparseable label is returned unchanged.
    assert transpose_chord_label("N.C.", 3) == "N.C."


def test_transpose_score_moves_pitched_leaves_drums(band_tokenizer):
    score = make_band_score(_band_score(), band_tokenizer.config, chords={0: "C7"})
    moved = transpose_score(score, 2, band_tokenizer.config)
    # Chord transposed.
    assert moved.chords[0] == "D7"
    # Drums are key-independent: their pitches are untouched.
    assert _onset_pitch_set(moved.parts["drums"]) == _onset_pitch_set(
        score.parts["drums"]
    )
    # A pitched part moved up two semitones (pitch classes shifted).
    orig_bass = {n.pitch % 12 for n in score.parts["bass"]}
    moved_bass = {n.pitch % 12 for n in moved.parts["bass"]}
    assert moved_bass == {(pc + 2) % 12 for pc in orig_bass}


def _band_pairs_across_tunes(tk):
    pairs = []
    score = make_band_score(_band_score(), tk.config, chords={0: "C7"})
    for i in range(24):
        pairs.append(
            make_band_pair(
                score,
                tk,
                source=SOURCE_MMA,
                tune_id=f"chart-{i}",
                synthetic=True,
                stage="a",
            )
        )
    for i in range(12):
        pairs.append(
            make_band_pair(
                score,
                tk,
                source=SOURCE_FILOBASS,
                tune_id=f"tune-{i}",
                synthetic=False,
                stage="c",
                split_group=f"tune:tune-{i}",
            )
        )
    return pairs


def test_split_band_pairs_disjoint_by_tune(band_tokenizer):
    pairs = _band_pairs_across_tunes(band_tokenizer)
    by_split = split_band_pairs(pairs)
    assert set(by_split) == set(SPLITS)
    tune_to_split: dict[tuple[str, str], str] = {}
    for split, items in by_split.items():
        for p in items:
            tune_to_split.setdefault((p.source, p.tune_id), split)
            assert tune_to_split[(p.source, p.tune_id)] == split
    assert sum(len(v) for v in by_split.values()) == len(pairs)


def test_split_band_pairs_honours_holdout(band_tokenizer):
    pairs = _band_pairs_across_tunes(band_tokenizer)
    groups = {p.split_group for p in pairs if p.split_group}
    holdout = resolve_holdout(["tune-3", "tune-7"], groups)
    assert holdout  # the two FiloBass tunes resolved to groups
    by_split = split_band_pairs(pairs, holdout=holdout)
    held = {("filobass", "tune-3"), ("filobass", "tune-7")}
    test_tunes = {(p.source, p.tune_id) for p in by_split["test"]}
    assert held <= test_tunes
    # Held-out tunes never leak into train or validation.
    for split in ("train", "validation"):
        assert not held & {(p.source, p.tune_id) for p in by_split[split]}


def test_write_band_dataset_round_trips_with_part_names(tmp_path, band_tokenizer):
    pairs = _band_pairs_across_tunes(band_tokenizer)
    summary = write_band_dataset(tmp_path / "m2", pairs, band_tokenizer.config)
    assert summary["format"] == DATASET_FORMAT
    assert summary["totals"]["pairs"] == len(pairs)
    assert "by_stage_source_split" in summary

    total = 0
    for split in SPLITS:
        split_dir = tmp_path / "m2" / split
        ds = read_dataset(split_dir)  # raises unless accompanist-idseq-v1
        # The meta carries part_names, so the rebuilt vocabulary matches and the
        # PART/CHORD ids stay in range -- the trainer can read it unchanged.
        assert tuple(ds.config.part_names) == BAND_PARTS
        assert len(Vocabulary(ds.config)) == len(band_tokenizer.vocab)
        records = read_records(split_dir)
        assert len(records) == len(ds)
        for ids, rec in zip(ds.sequences, records, strict=True):
            assert all(0 <= i < len(band_tokenizer.vocab) for i in ids)
            assert "stage" in rec and "synthetic" in rec and "split_group" in rec
        total += len(ds)
    assert total == len(pairs)


def test_write_band_dataset_counts_per_stage_and_source(tmp_path, band_tokenizer):
    pairs = _band_pairs_across_tunes(band_tokenizer)
    summary = write_band_dataset(tmp_path / "m2", pairs, band_tokenizer.config)
    # Stage (a) is all synthetic MMA; stage (c) is all real FiloBass.
    assert summary["by_stage_source_split"]["a"]["mma"]
    assert summary["by_stage_source_split"]["c"]["filobass"]
    assert summary["totals"]["synthetic_pairs"] == 24
    assert summary["totals"]["real_pairs"] == 12
