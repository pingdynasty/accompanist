"""Offline tests for part extraction and tokenization of a backing track.

These run on committed, pre-rendered MMA backing MIDIs:
``fixtures/mma_backing_sample.mid`` (a two-bar C7 | F7 Swing backing) and
``fixtures/mma_multipart_sample.mid`` (a two-bar Cm7 | F7 ModernJazz combo with a
walking bass, piano and guitar comping, and drums), built by the
``make_mma_*_fixture.py`` makers. They never invoke MMA, launch a subprocess, use
the network or read ``$DATA_DIR``; the MMA subprocess lives only in
``render_chart``/``render_backing_set``/``render_multipart_set``, which are not
exercised here.
"""

from pathlib import Path

import mido

from accompanist.mma_render import (
    DEFAULT_PART_TRACKS,
    extract_part,
    extract_parts,
    tokenize_midi,
)
from accompanist.tokenizer import Tokenizer, TokenizerConfig, TokenType

FIXTURE = Path(__file__).parent / "fixtures" / "mma_backing_sample.mid"
# A ModernJazz combo: walking bass, piano + guitar comping, and drums.
MULTIPART_FIXTURE = Path(__file__).parent / "fixtures" / "mma_multipart_sample.mid"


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


# --- Multi-part extraction ---


def _drum_track_note_count(path):
    total = 0
    for track in mido.MidiFile(str(path)).tracks:
        if (track.name or "").lower().startswith("drum"):
            total += sum(1 for m in track if m.type == "note_on" and m.velocity > 0)
    return total


def test_multipart_fixture_has_bass_piano_and_drums():
    names = [t.name for t in mido.MidiFile(str(MULTIPART_FIXTURE)).tracks]
    # A walking bass, a piano comping track, a guitar comping track and drums.
    assert names == ["fixture", "Drum", "Chord-Piano", "Chord-Guitar", "Walk"]


def test_extract_parts_pulls_bass_piano_and_drums():
    parts = extract_parts(MULTIPART_FIXTURE)
    assert set(parts) == {"bass", "piano", "drums"}
    # Every band part comes back with notes.
    assert all(notes for notes in parts.values())
    # The comping "piano" part merges both chord tracks (piano + guitar).
    assert len(parts["piano"]) > len(parts["bass"])


def test_extract_parts_keeps_drums_as_percussion_notes():
    parts = extract_parts(MULTIPART_FIXTURE)
    drums = parts["drums"]
    # Drums are the whole Drum track, kept as their General MIDI percussion
    # note numbers (kick/snare/hi-hat/ride), not remapped or dropped.
    assert len(drums) == _drum_track_note_count(MULTIPART_FIXTURE)
    assert {36, 38}.issubset({n.pitch for n in drums})


def test_extract_parts_separates_streams():
    parts = extract_parts(MULTIPART_FIXTURE)
    # Separate streams: the three parts together hold every extracted note, and
    # the bass walks low while the piano comps higher.
    assert max(n.pitch for n in parts["bass"]) < min(n.pitch for n in parts["piano"])


def test_extract_parts_also_works_on_swing_fixture():
    # The Swing fixture comps with guitar+chord tracks; they still map to the
    # "piano" comping role, so all three parts are present.
    parts = extract_parts(FIXTURE)
    assert all(parts[p] for p in ("bass", "piano", "drums"))


def test_extract_parts_missing_part_is_empty_list():
    parts = extract_parts(
        MULTIPART_FIXTURE,
        parts={"bass": ("bass", "walk"), "horns": ("trumpet", "sax")},
    )
    assert parts["bass"]
    assert parts["horns"] == []


def test_extract_parts_bass_matches_tokenizer_read_path(tmp_path):
    # _notes_from_tracks must agree with Tokenizer.read_midi on the same track:
    # extract the Swing fixture's Bass with the legacy single-part writer, read
    # it back through the tokenizer, and compare to the multi-part bass stream.
    out = tmp_path / "bass.mid"
    extract_part(FIXTURE, out, part="Bass")
    via_tokenizer = Tokenizer(TokenizerConfig()).read_midi(out)
    via_parts = extract_parts(FIXTURE)["bass"]
    assert via_parts == via_tokenizer


def test_default_part_tracks_do_not_overlap():
    # A source track is assigned to the first matching part, so the prefix sets
    # must be disjoint or assignment would be order-dependent.
    seen: set[str] = set()
    for prefixes in DEFAULT_PART_TRACKS.values():
        assert not (set(prefixes) & seen)
        seen.update(prefixes)

