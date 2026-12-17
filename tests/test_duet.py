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
    SOURCE_WEIMAR,
    DuetPair,
    key_offsets,
    make_pair,
    monophonic,
    pair_ids,
    read_records,
    split_pairs,
    transpose_notes,
    transposed_pairs,
    write_duet_dataset,
)
from accompanist.eval.sequences import iter_onsets
from accompanist.splits import SPLITS
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig, TokenType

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
