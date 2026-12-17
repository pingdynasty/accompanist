"""Tests for the MMA Songs chart loader on the committed fixtures.

The fixtures under ``tests/fixtures/mma_songs`` are two tiny, hand-written
``.mma`` files (not real copyrighted songs). They exercise multi-chord bars, a
repeated ``/`` chord, ``@beat`` placement, the ``&`` -> ``b`` flat rewrite, a
muted ``z!`` beat, a ``Begin ... End`` solo block, a continued ``Set`` directive
and octave/inversion voicing markers, plus a 3/4 ``Time`` and a ``* N`` bar
repeat. They run under ``make test`` with no access to ``$DATA_DIR``.
"""

from pathlib import Path

from accompanist.mma_songs import (
    MmaChord,
    MmaSong,
    chord_tokenizer,
    collect_chord_labels,
    find_mma_songs_root,
    load_mma_songs,
)
from accompanist.tokenizer import TokenType

FIXTURE = Path(__file__).parent / "fixtures" / "mma_songs"


def _by_title():
    return {s.title: s for s in load_mma_songs(FIXTURE)}


def test_loads_all_songs_in_file_order():
    songs = list(load_mma_songs(FIXTURE))
    assert [s.source_file for s in songs] == ["test-standard.mma", "test-waltz.mma"]
    assert all(isinstance(s, MmaSong) for s in songs)


def test_song_metadata():
    std = _by_title()["Test Standard"]
    assert std.title == "Test Standard"
    assert std.key == "F"
    assert std.meter == "4/4"
    assert std.tempo == 120
    assert std.groove == "Swing"

    waltz = _by_title()["Test Waltz"]
    assert waltz.meter == "3/4"
    assert waltz.tempo == 180
    assert waltz.key == "G"


def test_begin_end_and_continued_directive_are_not_chord_data():
    # The Begin Solo/Riff block, the continued "Set ... Riff" line and the
    # unnumbered "z * 2" intro must not produce bars.
    std = _by_title()["Test Standard"]
    assert std.num_bars == 6


def test_multi_chord_bar_and_slash_repeat():
    std = _by_title()["Test Standard"]
    bar2 = [c for c in std.chords if c.bar == 2]
    assert bar2 == [
        MmaChord(label="Gm7", beat=1.0, bar=2, position=0),
        MmaChord(label="Gm7", beat=2.0, bar=2, position=4),
        MmaChord(label="C7", beat=3.0, bar=2, position=8),
    ]


def test_flat_ampersand_rewritten_to_b():
    std = _by_title()["Test Standard"]
    bar1 = [c for c in std.chords if c.bar == 1]
    assert [c.label for c in bar1] == ["Db7"]


def test_explicit_beat_placement_clamps_to_grid():
    std = _by_title()["Test Standard"]
    bar3 = [c for c in std.chords if c.bar == 3]
    assert [(c.label, c.beat, c.position) for c in bar3] == [
        ("FM7", 1.0, 0),
        ("D7", 2.5, 6),
    ]


def test_voicing_markers_stripped_to_bare_chord():
    std = _by_title()["Test Standard"]
    bar4 = [c for c in std.chords if c.bar == 4]
    # ``+Bb7`` (octave), ``/`` (repeat), ``-Am7>1`` (octave + inversion).
    assert [c.label for c in bar4] == ["Bb7", "Bb7", "Am7"]


def test_muted_beat_emits_no_chord():
    std = _by_title()["Test Standard"]
    bar5 = [c for c in std.chords if c.bar == 5]
    assert [c.label for c in bar5] == ["F6"]


def test_bar_repeat_count_duplicates_the_bar():
    waltz = _by_title()["Test Waltz"]
    # "C / Cm * 2" is two identical bars (bars 2 and 3).
    assert waltz.num_bars == 4
    bar2 = [(c.label, c.position) for c in waltz.chords if c.bar == 2]
    bar3 = [(c.label, c.position) for c in waltz.chords if c.bar == 3]
    assert bar2 == bar3 == [("C", 0), ("C", 4), ("Cm", 8)]


def test_waltz_beats_map_to_quarter_note_positions():
    waltz = _by_title()["Test Waltz"]
    bar1 = [c for c in waltz.chords if c.bar == 1]
    assert [(c.label, c.position) for c in bar1] == [("Em7", 0), ("A7", 4), ("D7", 8)]


def test_tokens_follow_bar_position_chord_structure():
    std = _by_title()["Test Standard"]
    types = [t.type for t in std.tokens]
    assert types[0] == TokenType.BAR
    assert types.count(TokenType.BAR) == std.num_bars
    assert types.count(TokenType.CHORD) == len(std.chords)
    assert types.count(TokenType.POSITION) == len(std.chords)
    for i, t in enumerate(std.tokens):
        if t.type == TokenType.CHORD:
            assert std.tokens[i - 1].type == TokenType.POSITION


def test_chord_labels_collect_and_encode_to_ids():
    songs = list(load_mma_songs(FIXTURE))
    labels = collect_chord_labels(songs)
    assert labels == tuple(sorted(labels))
    assert "Db7" in labels and "Gm7" in labels
    tk = chord_tokenizer(labels)
    for song in songs:
        ids = tk.vocab.encode_ids(song.tokens)
        assert all(0 <= i < len(tk.vocab) for i in ids)


def test_title_falls_back_to_file_stem(tmp_path):
    (tmp_path / "no-title.mma").write_text("Tempo 100\n1 C\n2 G7\n", encoding="utf-8")
    song = next(load_mma_songs(tmp_path))
    assert song.title == "no-title"
    assert song.num_bars == 2


def test_titles_filter_and_limit():
    assert {s.title for s in load_mma_songs(FIXTURE, titles=["Test Waltz"])} == {"Test Waltz"}
    assert len(list(load_mma_songs(FIXTURE, limit=1))) == 1


def test_find_root_accepts_parent_and_versioned_dir(tmp_path):
    assert find_mma_songs_root(FIXTURE) == FIXTURE
    nested = tmp_path / "mma_songs"
    nested.mkdir()
    (nested / "x.mma").write_text("1 C\n", encoding="utf-8")
    assert find_mma_songs_root(tmp_path) == nested

    versioned = tmp_path / "v" / "mma-songs-9.9.9"
    versioned.mkdir(parents=True)
    (versioned / "y.mma").write_text("1 C\n", encoding="utf-8")
    assert find_mma_songs_root(tmp_path / "v") == versioned
