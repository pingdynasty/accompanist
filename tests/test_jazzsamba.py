"""Tests for the JazzSAMBA loader on the committed fixture slice.

The fixture under ``tests/fixtures/jazzsamba`` mirrors the dataset layout with a
two-row catalog and a few short AMT stems: Blue Bossa has a tempo and preferred
and alternate takes, So What leaves its tempo blank, and its saxophone stem packs
five simultaneous notes. These run under ``make test`` with no access to
``$DATA_DIR`` while covering the present and missing-metadata paths, the polyphony
fit and the stems the loader must not read.
"""

from pathlib import Path

import pytest

from accompanist.jazzsamba import (
    JazzSambaTrack,
    default_tokenizer,
    find_jazzsamba_root,
    load_jazzsamba,
)
from accompanist.tokenizer import TokenType

FIXTURE = Path(__file__).parent / "fixtures" / "jazzsamba"


def test_loads_amt_stems_in_order():
    tracks = list(load_jazzsamba(FIXTURE))
    assert all(isinstance(t, JazzSambaTrack) for t in tracks)
    # Ordered by song basename, then take quality, then instrument filename; only
    # the AMT stems of preferred/alternate takes, never piano.mid or extras/.
    assert [(t.protocol, t.title, t.quality, t.instrument) for t in tracks] == [
        ("async", "Blue Bossa", "preferred", "bass"),
        ("async", "Blue Bossa", "preferred", "trumpet"),
        ("async", "Blue Bossa", "alternate", "bass"),
        ("async", "So What", "preferred", "saxophone_alto"),
    ]


def test_catalog_metadata_and_tempo_where_available():
    tracks = list(load_jazzsamba(FIXTURE))
    blue = next(t for t in tracks if t.title == "Blue Bossa")
    assert blue.song_id == 0
    assert blue.genre == "latin"
    assert blue.tempo == pytest.approx(160.0)
    assert blue.time_signature == "4/4"
    assert blue.is_swung is False

    # So What leaves its catalog tempo blank: tempo falls back to None.
    so_what = next(t for t in tracks if t.title == "So What")
    assert so_what.song_id == 1
    assert so_what.tempo is None
    assert so_what.time_signature == "4/4"
    assert so_what.is_swung is True


def test_never_reads_ground_truth_or_extras():
    tracks = list(load_jazzsamba(FIXTURE))
    paths = [t.midi_path.name for t in tracks]
    # No ground-truth piano MIDI, and every stem read is an AMT stem.
    assert "piano.mid" not in paths
    assert all("transcribed.derived" in name for name in paths)
    # The extras/ saxophone stem is not a take, so only the take stems surface.
    assert {(t.quality, t.instrument) for t in tracks} == {
        ("alternate", "bass"),
        ("preferred", "bass"),
        ("preferred", "trumpet"),
        ("preferred", "saxophone_alto"),
    }


def test_produces_tokenized_sequences_on_grid():
    tk = default_tokenizer()
    for track in load_jazzsamba(FIXTURE, tokenizer=tk):
        assert track.notes, f"{track.instrument} should contain notes"
        assert track.tokens, f"{track.instrument} should tokenize to a non-empty stream"
        kinds = {t.type for t in track.tokens}
        assert TokenType.BAR in kinds
        assert TokenType.POSITION in kinds
        assert TokenType.NOTE in kinds
        ids = tk.vocab.encode_ids(track.tokens)
        assert all(0 <= i < len(tk.vocab) for i in ids)
        pitches = {n.pitch for n in track.notes}
        assert pitches
        assert all(tk.config.min_pitch <= p <= tk.config.max_pitch for p in pitches)


def test_polyphony_fit_keeps_stem_within_voice_budget():
    tk = default_tokenizer()
    sax = next(load_jazzsamba(FIXTURE, instruments=["saxophone_alto"], tokenizer=tk))
    # Five notes start together in the fixture; the fit drops the surplus so no
    # grid instant holds more than the voice budget, and encoding still succeeds.
    onsets = [n for n in sax.notes if n.start == pytest.approx(0.0)]
    assert len(onsets) == tk.config.num_voices
    assert tk.encode(sax.notes) == sax.tokens


def test_tokens_round_trip_to_notes():
    tk = default_tokenizer()
    bass = next(load_jazzsamba(FIXTURE, instruments=["bass"], tokenizer=tk))
    decoded = tk.decode(bass.tokens)
    assert {n.pitch for n in decoded} == {n.pitch for n in bass.notes}


def test_instrument_filter_and_limit():
    only_bass = list(load_jazzsamba(FIXTURE, instruments=["bass"]))
    assert only_bass
    assert {t.instrument for t in only_bass} == {"bass"}
    assert len(list(load_jazzsamba(FIXTURE, limit=1))) == 1


def test_protocol_filter_skips_absent():
    # The fixture has no sync protocol; restricting to it yields nothing.
    assert list(load_jazzsamba(FIXTURE, protocols=["sync"])) == []


def test_find_root_accepts_parent_dir():
    assert find_jazzsamba_root(FIXTURE) == FIXTURE
    assert find_jazzsamba_root(FIXTURE.parent) == FIXTURE
