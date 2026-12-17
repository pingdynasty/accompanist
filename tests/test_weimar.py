"""Tests for the Weimar Jazz Database loader on a committed SQLite fixture.

The fixture (``fixtures/wjazzd_sample.db``, built by ``make_wjazzd_fixture.py``)
holds two solos, one blues-template and one not, each with a few beats carrying
chords and a short monophonic melody. These tests need no ``$DATA_DIR``.
"""

from pathlib import Path

import pytest

from accompanist.tokenizer import Tokenizer, TokenizerConfig, TokenType
from accompanist.weimar import (
    BLUES_TEMPLATE,
    count_blues_template,
    load_solos,
)

FIXTURE = Path(__file__).parent / "fixtures" / "wjazzd_sample.db"


@pytest.fixture(scope="module")
def solos():
    return {s.melid: s for s in load_solos(FIXTURE)}


def _chords(tokens):
    return [t.value for t in tokens if t.type is TokenType.CHORD]


def _of_type(tokens, token_type):
    return [t for t in tokens if t.type is token_type]


def test_loads_all_solos(solos):
    assert set(solos) == {1, 2}


def test_blues_template_marked(solos):
    assert solos[1].is_blues_template is True
    assert solos[1].template == BLUES_TEMPLATE
    assert solos[2].is_blues_template is False
    assert solos[2].template == ""


def test_count_blues_template(solos):
    counted = count_blues_template(FIXTURE)
    assert counted == 1
    assert counted == sum(1 for s in solos.values() if s.is_blues_template)


def test_blues_only_filter():
    blues = list(load_solos(FIXTURE, blues_only=True))
    assert [s.melid for s in blues] == [1]


def test_melids_filter():
    picked = list(load_solos(FIXTURE, melids=[2]))
    assert [s.melid for s in picked] == [2]
    assert list(load_solos(FIXTURE, melids=[])) == []


def test_metadata_carried(solos):
    blues = solos[1]
    assert blues.performer == "Fixture Blues Player"
    assert blues.title == "Fixture Blues"
    assert blues.instrument == "ts"
    assert blues.key == "C"
    assert blues.avg_tempo == pytest.approx(120.0)
    assert blues.chord_changes
    assert blues.chorus_count == 2


def test_tokens_carry_beats_and_notes(solos):
    tokens = solos[1].tokens
    assert _of_type(tokens, TokenType.BAR), "stream should open bars"
    assert _of_type(tokens, TokenType.POSITION), "stream should carry beat positions"
    notes = _of_type(tokens, TokenType.NOTE)
    assert len(notes) == solos[1].num_notes == 6


def test_tokens_carry_chords(solos):
    # Chord changes from the beats spine, in order, at the beats where they begin.
    assert _chords(solos[1].tokens) == ["C7", "F7", "C7"]
    assert _chords(solos[2].tokens) == ["G-7", "C7"]


def test_tokens_carry_chorus(solos):
    chorus = [t.value for t in solos[1].tokens if t.type is TokenType.CHORUS]
    assert chorus == [1, 2]


def test_chords_precede_grid_notes(solos):
    # A CHORD marker sits immediately after a POSITION, before that step's notes.
    tokens = solos[1].tokens
    for i, tok in enumerate(tokens):
        if tok.type is TokenType.CHORD:
            assert tokens[i - 1].type in (TokenType.POSITION, TokenType.CHORUS)


def test_stream_decodes_to_monophonic_notes(solos):
    # The tokenizer ignores CHORD/CHORUS on decode; the melody survives as one
    # voice (no overlapping notes).
    tokenizer = Tokenizer(TokenizerConfig())
    notes = tokenizer.decode(solos[1].tokens)
    assert notes, "melody should decode to notes"
    assert all(n.voice == 0 for n in notes)
    by_start = sorted(notes, key=lambda n: n.start)
    for earlier, later in zip(by_start, by_start[1:], strict=False):
        assert earlier.end <= later.start + 1e-6, "notes must not overlap"
