"""Tests for the pitch-class theory helpers."""

import pytest

from accompanist.eval.theory import (
    Key,
    chord_pitch_classes,
    note_name_to_pc,
    parse_chord,
)


@pytest.mark.parametrize(
    "name,pc",
    [("C", 0), ("C#", 1), ("Db", 1), ("D", 2), ("Bb", 10), ("B", 11), ("E#", 5)],
)
def test_note_name_to_pc(name, pc):
    assert note_name_to_pc(name) == pc


def test_key_pitch_classes_major_minor():
    assert Key(0, "major").pitch_classes() == frozenset({0, 2, 4, 5, 7, 9, 11})
    assert Key(9, "minor").pitch_classes() == frozenset({9, 11, 0, 2, 4, 5, 7})


def test_key_parse():
    assert Key.parse("Eb minor") == Key(3, "minor")
    assert Key.parse("G") == Key(7, "major")


def test_key_rejects_bad_input():
    with pytest.raises(ValueError):
        Key(12, "major")
    with pytest.raises(ValueError):
        Key(0, "lydianish")


@pytest.mark.parametrize(
    "label,root,quality",
    [("C", 0, ""), ("C7", 0, "7"), ("Dm7", 2, "m7"), ("Fmaj7", 5, "maj7"), ("Bbm7b5", 10, "m7b5")],
)
def test_parse_chord(label, root, quality):
    r, q = parse_chord(label)
    assert r == root
    assert q == quality


def test_chord_pitch_classes():
    assert chord_pitch_classes("C") == frozenset({0, 4, 7})
    assert chord_pitch_classes("C7") == frozenset({0, 4, 7, 10})
    assert chord_pitch_classes("Dm7") == frozenset({2, 5, 9, 0})


def test_parse_chord_rejects_garbage():
    with pytest.raises(ValueError):
        parse_chord("Hsus9")
