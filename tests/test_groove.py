"""Tests for the Groove MIDI loader on the committed fixture slice.

The fixture under ``tests/fixtures/groove`` is three tiny drum performances with
distinct styles, tempos and splits, so these run under ``make test`` with no
access to ``$DATA_DIR``.
"""

from pathlib import Path

import pytest

from accompanist.groove import (
    GROOVE_VOICES,
    GroovePerformance,
    default_tokenizer,
    find_info_csv,
    load_groove,
)
from accompanist.tokenizer import TokenType

FIXTURE = Path(__file__).parent / "fixtures" / "groove"


def test_loads_all_performances_with_style_and_tempo():
    perfs = list(load_groove(FIXTURE))
    assert len(perfs) == 3
    assert all(isinstance(p, GroovePerformance) for p in perfs)

    by_id = {p.id: p for p in perfs}
    rock = by_id["drummer1/session1/1"]
    assert rock.style == "rock"
    assert rock.genre == "rock"
    assert rock.tempo == pytest.approx(120.0)
    assert rock.time_signature == "4-4"
    assert rock.split == "train"

    jazz = by_id["drummer2/session1/2"]
    assert jazz.style == "jazz/swing"
    assert jazz.genre == "jazz"
    assert jazz.tempo == pytest.approx(140.0)


def test_produces_tokenized_drum_sequences():
    tk = default_tokenizer()
    for perf in load_groove(FIXTURE, tokenizer=tk):
        assert perf.notes, f"{perf.id} should contain drum notes"
        assert perf.tokens, f"{perf.id} should tokenize to a non-empty stream"
        # The stream is on the grid: bars, positions and note onsets.
        kinds = {t.type for t in perf.tokens}
        assert TokenType.BAR in kinds
        assert TokenType.POSITION in kinds
        assert TokenType.NOTE in kinds
        # Tokens map to valid model ids under the same tokenizer.
        ids = tk.vocab.encode_ids(perf.tokens)
        assert all(0 <= i < len(tk.vocab) for i in ids)
        # Drum pitches are General MIDI percussion, within the tokenizer range.
        pitches = {n.pitch for n in perf.notes}
        assert pitches
        assert all(tk.config.min_pitch <= p <= tk.config.max_pitch for p in pitches)


def test_split_filter():
    assert {p.id for p in load_groove(FIXTURE, split="test")} == {"drummer2/session1/2"}
    assert {p.split for p in load_groove(FIXTURE, split="train")} == {"train"}


def test_style_filter():
    perfs = list(load_groove(FIXTURE, styles=["rock", "funk/groove1"]))
    assert {p.style for p in perfs} == {"rock", "funk/groove1"}


def test_limit():
    assert len(list(load_groove(FIXTURE, limit=2))) == 2


def test_find_info_csv_accepts_parent_dir():
    # The directory holding info.csv, and a parent with it under groove/.
    assert find_info_csv(FIXTURE).name == "info.csv"
    assert find_info_csv(FIXTURE.parent).parent == FIXTURE


def test_missing_data_dir_raises():
    with pytest.raises(FileNotFoundError):
        list(load_groove(FIXTURE / "does-not-exist"))


def test_voice_count_covers_fixture():
    # Drum polyphony stays within the configured voice headroom; encoding the
    # fixture never exceeds it.
    tk = default_tokenizer()
    assert tk.config.num_voices == GROOVE_VOICES
    for perf in load_groove(FIXTURE, tokenizer=tk):
        voices = {t.value for t in perf.tokens if t.type == TokenType.VOICE}
        assert voices
        assert max(voices) < GROOVE_VOICES


def test_fixture_midis_are_tiny():
    for mid in FIXTURE.rglob("*.mid"):
        assert mid.stat().st_size < 4096
