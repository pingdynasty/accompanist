"""Tests for the Jazz Harmony Treebank chart loader on the committed fixture.

The fixture under ``tests/fixtures/jht`` is a tiny treebank-style JSON with three
tunes exercising a two-chord bar, a skipped (sustaining) bar, a 3/4 meter, an
off-meter beat that clamps, and both present and absent ``turnaround``, so these
run under ``make test`` with no access to ``$DATA_DIR``.
"""

from pathlib import Path

from accompanist.jht import (
    ChartChord,
    JhtTune,
    chord_tokenizer,
    collect_chord_labels,
    default_tokenizer,
    find_jht_root,
    load_jht,
)
from accompanist.tokenizer import TokenType

FIXTURE = Path(__file__).parent / "fixtures" / "jht"


def test_loads_all_tunes_in_file_order():
    tunes = list(load_jht(FIXTURE))
    assert [t.title for t in tunes] == ["Blue Test", "Waltz Test", "Odd Test"]
    assert all(isinstance(t, JhtTune) for t in tunes)


def test_tune_metadata_and_form():
    by_title = {t.title: t for t in load_jht(FIXTURE)}

    blue = by_title["Blue Test"]
    assert blue.composers == "Tester, A."
    assert blue.year == 1960
    assert blue.key == "C"
    assert blue.meter == "4/4"
    assert blue.turnaround == 2
    # Onsets in measures 1, 2 and 4: the span is four bars (measure 3 is empty).
    assert blue.num_bars == 4

    waltz = by_title["Waltz Test"]
    assert waltz.meter == "3/4"
    assert waltz.turnaround is None
    assert waltz.num_bars == 2


def test_chart_chords_mapped_to_bars_and_positions():
    blue = next(load_jht(FIXTURE, titles=["Blue Test"]))
    assert blue.chords == [
        ChartChord(label="C^7", measure=1, beat=1, bar=0, position=0),
        ChartChord(label="A7", measure=1, beat=3, bar=0, position=8),
        ChartChord(label="Dm7", measure=2, beat=1, bar=1, position=0),
        ChartChord(label="G7", measure=4, beat=1, bar=3, position=0),
    ]


def test_waltz_beats_map_to_quarter_note_positions():
    waltz = next(load_jht(FIXTURE, titles=["Waltz Test"]))
    first_bar = [c for c in waltz.chords if c.bar == 0]
    assert [(c.beat, c.position) for c in first_bar] == [(1, 0), (2, 4), (3, 8)]


def test_off_meter_beat_clamps_into_the_bar():
    tk = default_tokenizer()
    odd = next(load_jht(FIXTURE, titles=["Odd Test"], tokenizer=tk))
    beat5 = next(c for c in odd.chords if c.beat == 5)
    assert beat5.position == tk.config.steps_per_bar - 1


def test_tokens_follow_bar_position_chord_structure():
    blue = next(load_jht(FIXTURE, titles=["Blue Test"]))
    types = [t.type for t in blue.tokens]
    assert types[0] == TokenType.BAR
    # Four bars, each opened by a BAR token (the empty third bar included).
    assert types.count(TokenType.BAR) == 4
    # Five onsets -> five POSITION/CHORD pairs across the stream.
    assert types.count(TokenType.CHORD) == len(blue.chords)
    assert types.count(TokenType.POSITION) == len(blue.chords)
    # Each CHORD immediately follows a POSITION.
    for i, t in enumerate(blue.tokens):
        if t.type == TokenType.CHORD:
            assert blue.tokens[i - 1].type == TokenType.POSITION


def test_empty_bar_emits_a_bar_token_with_no_chord():
    blue = next(load_jht(FIXTURE, titles=["Blue Test"]))
    # Walk the stream counting chords per bar; the third bar (index 2) is empty.
    bar_index = -1
    per_bar: list[int] = []
    for tok in blue.tokens:
        if tok.type == TokenType.BAR:
            bar_index += 1
            per_bar.append(0)
        elif tok.type == TokenType.CHORD:
            per_bar[bar_index] += 1
    assert per_bar == [2, 1, 0, 1]


def test_chord_labels_collect_and_encode_to_ids():
    tunes = list(load_jht(FIXTURE))
    labels = collect_chord_labels(tunes)
    assert labels == tuple(sorted(labels))
    assert "C^7" in labels and "Bb7" in labels
    tk = chord_tokenizer(labels)
    for tune in tunes:
        ids = tk.vocab.encode_ids(tune.tokens)
        assert all(0 <= i < len(tk.vocab) for i in ids)


def test_titles_filter_and_limit():
    assert {t.title for t in load_jht(FIXTURE, titles=["Waltz Test"])} == {"Waltz Test"}
    assert len(list(load_jht(FIXTURE, limit=2))) == 2


def test_find_root_accepts_parent_dir():
    assert find_jht_root(FIXTURE) == FIXTURE
    assert find_jht_root(FIXTURE.parent) == FIXTURE
