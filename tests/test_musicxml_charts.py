"""Offline tests for the MusicXML chord-chart reader.

These exercise harmony parsing, root spelling, tempo and key reading and the
form-period heuristic on tiny synthetic MusicXML strings. No dataset, no audio,
no network.
"""

from accompanist.musicxml_charts import (
    ChordSymbol,
    detect_period,
    key_name_from_fifths,
    parse_musicxml,
    parse_musicxml_text,
)


def _measure(harmonies: str, number: int, attributes: str = "") -> str:
    return f'<measure number="{number}">{attributes}{harmonies}</measure>'


def _harmony(step: str, alter: int, kind: str) -> str:
    alter_el = f"<root-alter>{alter}</root-alter>" if alter else ""
    return (
        "<harmony><root>"
        f"<root-step>{step}</root-step>{alter_el}"
        f'</root><kind text="{kind}">other</kind></harmony>'
    )


def _score(measures: str, *, title: str = "Test", tempo: str = "140", fifths: int = 0) -> str:
    attrs = (
        "<attributes>"
        f"<key><fifths>{fifths}</fifths><mode>major</mode></key>"
        "<time><beats>4</beats><beat-type>4</beat-type></time>"
        "</attributes>"
        f'<sound tempo="{tempo}"/>'
    )
    body = measures.replace("__ATTRS__", attrs, 1).replace("__ATTRS__", "")
    return (
        '<?xml version="1.0"?>'
        f"<score-partwise><movement-title>{title}</movement-title>"
        f'<part id="P1">{body}</part>'
        "</score-partwise>"
    )


def test_parse_reads_chords_tempo_and_key():
    measures = (
        _measure("__ATTRS__" + _harmony("D", 0, "m7"), 1)
        + _measure(_harmony("G", 0, "7"), 2)
        + _measure(_harmony("C", 0, "maj7"), 3)
    )
    score = parse_musicxml_text(_score(measures, title="Ii V I", tempo="132", fifths=0))
    assert score.title == "Ii V I"
    assert score.tempo == 132.0
    assert score.key_fifths == 0
    assert score.key_name == "C"
    assert score.n_measures == 3
    assert score.measures[0] == [ChordSymbol(2, "m7", "Dm7")]
    assert score.measures[1] == [ChordSymbol(7, "7", "G7")]
    assert score.measures[2] == [ChordSymbol(0, "maj7", "Cmaj7")]


def test_root_alteration_spelled_and_pitch_classed():
    measures = _measure("__ATTRS__" + _harmony("D", -1, "7b9"), 1)
    score = parse_musicxml_text(_score(measures))
    chord = score.measures[0][0]
    assert chord.root_pc == 1  # Db
    assert chord.kind == "7b9"
    assert chord.symbol == "Db7b9"

    sharp = parse_musicxml_text(_score(_measure("__ATTRS__" + _harmony("F", 1, "m7b5"), 1)))
    assert sharp.measures[0][0] == ChordSymbol(6, "m7b5", "F#m7b5")


def test_multiple_harmonies_in_one_measure_kept_in_order():
    measures = _measure("__ATTRS__" + _harmony("C", 0, "maj7") + _harmony("A", 0, "m7"), 1)
    score = parse_musicxml_text(_score(measures))
    assert [c.symbol for c in score.measures[0]] == ["Cmaj7", "Am7"]


def test_measure_without_harmony_is_empty():
    measures = _measure("__ATTRS__", 1) + _measure(_harmony("C", 0, "maj7"), 2)
    score = parse_musicxml_text(_score(measures))
    assert score.measures[0] == []
    assert score.n_measures == 2


def test_key_name_minor_uses_relative_minor_table():
    # Three flats: Eb major / C minor.
    assert key_name_from_fifths(-3, "major") == "Eb"
    assert key_name_from_fifths(-3, "minor") == "C"
    assert key_name_from_fifths(2, "major") == "D"
    assert key_name_from_fifths(None, "major") is None


def test_detect_period_finds_repeating_form():
    # Build 12 measures as three passes of Dm7 G7 Cmaj7 Cmaj7.
    pattern = [("D", 0, "m7"), ("G", 0, "7"), ("C", 0, "maj7"), ("C", 0, "maj7")]
    body = ""
    for rep in range(3):
        for i, (step, alter, kind) in enumerate(pattern):
            attrs = "__ATTRS__" if rep == 0 and i == 0 else ""
            body += _measure(attrs + _harmony(step, alter, kind), rep * 4 + i + 1)
    score = parse_musicxml_text(_score(body))
    period, confidence = detect_period(score.measures)
    assert period == 4
    assert confidence == 1.0


def test_detect_period_too_short_returns_none():
    body = _measure("__ATTRS__" + _harmony("C", 0, "maj7"), 1) + _measure(
        _harmony("A", 0, "m7"), 2
    )
    score = parse_musicxml_text(_score(body))
    assert detect_period(score.measures) == (None, 0.0)


def test_parse_musicxml_accepts_string_document():
    body = _measure("__ATTRS__" + _harmony("C", 0, "maj7"), 1)
    score = parse_musicxml(_score(body))
    assert score.measures[0][0].symbol == "Cmaj7"


def test_empty_document_has_no_measures():
    score = parse_musicxml_text('<?xml version="1.0"?><score-partwise></score-partwise>')
    assert score.measures == []
    assert score.n_measures == 0
