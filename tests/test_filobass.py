"""Tests for the FiloBass loader on the committed fixture slice.

The fixture under ``tests/fixtures/filobass`` mirrors the dataset layout with two
tiny bass tracks: Tune-One has a score file and a bassist, Tune-Two has neither,
so these run under ``make test`` with no access to ``$DATA_DIR`` while covering
both the present and the missing-metadata paths.
"""

from pathlib import Path

import pytest

from accompanist.filobass import (
    FiloBassTrack,
    default_tokenizer,
    find_filobass_root,
    load_filobass,
)
from accompanist.tokenizer import TokenType

FIXTURE = Path(__file__).parent / "fixtures" / "filobass"


def test_loads_all_tracks_in_stem_order():
    tracks = list(load_filobass(FIXTURE))
    assert [t.name for t in tracks] == ["Tune-One", "Tune-Two"]
    assert all(isinstance(t, FiloBassTrack) for t in tracks)


def test_title_metadata_and_tempo_where_available():
    by_name = {t.name: t for t in load_filobass(FIXTURE)}

    one = by_name["Tune-One"]
    assert one.title == "Tune One"
    assert one.bassist == "Jane Bass"
    assert one.tempo == pytest.approx(132.0)
    assert one.time_signature == "4/4"

    # Tune-Two has no score file and no note_data row: metadata falls back.
    two = by_name["Tune-Two"]
    assert two.title == "Tune Two"
    assert two.bassist == ""
    assert two.tempo is None
    assert two.time_signature == "4/4"


def test_produces_tokenized_bass_sequences():
    tk = default_tokenizer()
    for track in load_filobass(FIXTURE, tokenizer=tk):
        assert track.notes, f"{track.name} should contain bass notes"
        assert track.tokens, f"{track.name} should tokenize to a non-empty stream"
        kinds = {t.type for t in track.tokens}
        assert TokenType.BAR in kinds
        assert TokenType.POSITION in kinds
        assert TokenType.NOTE in kinds
        ids = tk.vocab.encode_ids(track.tokens)
        assert all(0 <= i < len(tk.vocab) for i in ids)
        pitches = {n.pitch for n in track.notes}
        assert pitches
        assert all(tk.config.min_pitch <= p <= tk.config.max_pitch for p in pitches)


def test_tokens_round_trip_to_bass_notes():
    tk = default_tokenizer()
    track = next(load_filobass(FIXTURE, titles=["Tune-One"]))
    decoded = tk.decode(track.tokens)
    # The overlapping pair is preserved, so decoding recovers every onset.
    assert len(decoded) == len(track.notes)
    assert {n.pitch for n in decoded} == {n.pitch for n in track.notes}


def test_title_filter_and_limit():
    assert {t.name for t in load_filobass(FIXTURE, titles=["Tune-Two"])} == {"Tune-Two"}
    assert len(list(load_filobass(FIXTURE, limit=1))) == 1


def test_find_root_accepts_parent_dir():
    assert find_filobass_root(FIXTURE) == FIXTURE
    assert find_filobass_root(FIXTURE.parent) == FIXTURE
