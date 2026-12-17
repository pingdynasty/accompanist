"""Offline tests for part extraction and tokenization of a backing track.

These run on a committed, pre-rendered MMA backing MIDI
(``fixtures/mma_backing_sample.mid``, a two-bar C7 | F7 Swing backing built by
``make_mma_backing_fixture.py``). They never invoke MMA, launch a subprocess, use
the network or read ``$DATA_DIR``; the MMA subprocess lives only in
``render_chart``/``render_backing_set``, which are not exercised here.
"""

from pathlib import Path

import mido

from accompanist.mma_render import extract_part, tokenize_midi
from accompanist.tokenizer import Tokenizer, TokenizerConfig, TokenType

FIXTURE = Path(__file__).parent / "fixtures" / "mma_backing_sample.mid"


def _bar_count(tokens):
    return sum(1 for t in tokens if t.type is TokenType.BAR)


def test_fixture_is_multi_instrument():
    names = [t.name for t in mido.MidiFile(str(FIXTURE)).tracks]
    assert "Bass" in names
    # MMA renders more than one instrument; the extractor must pick one part.
    assert len([n for n in names if n]) > 1


def test_extract_bass_keeps_one_track(tmp_path):
    out = tmp_path / "bass.mid"
    kept = extract_part(FIXTURE, out, part="Bass")
    assert kept == 1
    assert out.is_file()
    extracted = mido.MidiFile(str(out))
    assert [t.name for t in extracted.tracks] == ["Bass"]


def test_extract_missing_part_returns_zero(tmp_path):
    out = tmp_path / "none.mid"
    assert extract_part(FIXTURE, out, part="Nonexistent") == 0
    assert [t.name for t in mido.MidiFile(str(out)).tracks] == []


def test_extracted_bass_is_monophonic_and_two_bars(tmp_path):
    out = tmp_path / "bass.mid"
    extract_part(FIXTURE, out, part="Bass")
    tokenizer = Tokenizer(TokenizerConfig())
    notes = tokenizer.read_midi(out)
    assert notes, "bass should have notes"
    tokens = tokenizer.encode(notes)
    assert _bar_count(tokens) == 2
    # One monophonic walking bass voice.
    assert all(n.voice == 0 for n in notes)


def test_tokenize_midi_matches_read_then_encode(tmp_path):
    out = tmp_path / "bass.mid"
    extract_part(FIXTURE, out, part="Bass")
    tokenizer = Tokenizer(TokenizerConfig())
    direct = tokenizer.encode(tokenizer.read_midi(out))
    assert tokenize_midi(out, tokenizer=tokenizer) == direct


def test_tokenize_midi_uses_default_vocabulary(tmp_path):
    out = tmp_path / "bass.mid"
    extract_part(FIXTURE, out, part="Bass")
    tokens = tokenize_midi(out)
    # Ids round-trip through the default vocabulary without error.
    tokenizer = Tokenizer(TokenizerConfig())
    ids = tokenizer.vocab.encode_ids(tokens)
    assert ids and all(isinstance(i, int) for i in ids)
    assert tokenizer.vocab.decode_ids(ids) == tokens
