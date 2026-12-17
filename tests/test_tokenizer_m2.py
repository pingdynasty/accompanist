"""Tests for the M2 multi-part token layout.

These cover the ``PART`` tag and part-local voice indexing, the emit-only-sounding
rule (a silent voice is absent, not a ``REST`` slot), a full multi-part round trip
with ``CHORD``/``CHORUS`` tokens, and that an absent voice decodes as a rest. All
fixtures are tiny synthetic ``Note`` lists; there is no dataset, MMA, audio or
network use.
"""

import pytest

from accompanist.tokenizer import (
    MultiPartScore,
    Note,
    Token,
    Tokenizer,
    TokenizerConfig,
    TokenType,
)

PART_NAMES = ("performer", "bass", "piano", "drums", "melodic")
CHORD_LABELS = ("C7", "F7", "G7")


def _band_config(**overrides):
    base = dict(
        steps_per_beat=4,
        beats_per_bar=4,
        num_voices=4,
        part_names=PART_NAMES,
        chord_labels=CHORD_LABELS,
        max_choruses=4,
    )
    base.update(overrides)
    return TokenizerConfig(**base)


def _onset_pitch_set(notes):
    return sorted((round(n.start, 6), n.pitch) for n in notes)


def _part_voices_of_onsets(tokens):
    """Return a list of (part, voice) for every NOTE onset in the stream."""
    out = []
    part = voice = None
    for t in tokens:
        if t.type == TokenType.PART:
            part = t.value
        elif t.type == TokenType.VOICE:
            voice = t.value
        elif t.type == TokenType.NOTE:
            out.append((part, voice))
    return out


def test_part_tokens_reserved_and_ordered():
    tk = Tokenizer(_band_config())
    # Every configured part name has a PART token in the vocabulary.
    for name in PART_NAMES:
        assert tk.vocab.id_of(Token(TokenType.PART, name)) >= 0
    # A name that was not configured is absent.
    with pytest.raises(KeyError):
        tk.vocab.id_of(Token(TokenType.PART, "guitar"))


def test_part_local_voice_indexing():
    # Bass is monophonic (one voice); a three-note piano chord uses voices 0..2.
    # Both restart from voice 0 within their own PART block.
    tk = Tokenizer(_band_config())
    score = MultiPartScore(
        parts={
            "bass": [Note(40, 90, 0.0, 1.0)],
            "piano": [
                Note(60, 70, 0.0, 1.0),
                Note(64, 70, 0.0, 1.0),
                Note(67, 70, 0.0, 1.0),
            ],
        }
    )
    tokens = tk.encode_parts(score)
    onsets = _part_voices_of_onsets(tokens)
    assert ("bass", 0) in onsets
    assert sorted(v for p, v in onsets if p == "piano") == [0, 1, 2]
    # Bass never uses a voice index above 0 even though piano uses 0..2.
    assert [v for p, v in onsets if p == "bass"] == [0]


def test_fixed_part_order_performer_first():
    tk = Tokenizer(_band_config())
    score = MultiPartScore(
        parts={
            "drums": [Note(38, 80, 0.0, 0.25)],
            "performer": [Note(72, 80, 0.0, 0.25)],
            "bass": [Note(40, 80, 0.0, 0.25)],
        }
    )
    tokens = tk.encode_parts(score)
    order = [t.value for t in tokens if t.type == TokenType.PART]
    # Emitted in configured order regardless of the dict's insertion order.
    assert order == ["performer", "bass", "drums"]


def test_emit_only_sounding_no_rest_tokens():
    # A single short bass note on beat 1: the stream carries that one onset and no
    # REST tokens at all, and no PART tokens for the silent parts.
    tk = Tokenizer(_band_config())
    score = MultiPartScore(parts={"bass": [Note(40, 90, 0.0, 0.25)]})
    tokens = tk.encode_parts(score)
    assert not any(t.type == TokenType.REST for t in tokens)
    assert {t.value for t in tokens if t.type == TokenType.PART} == {"bass"}
    # Exactly one onset, for the one sounding voice.
    assert _part_voices_of_onsets(tokens) == [("bass", 0)]


def test_silent_voice_is_absent_not_a_rest_slot():
    # Piano plays a two-note dyad only on beat 1; on beat 2 it is silent. The beat
    # 2 tick must carry no piano voice block (absence), not a REST.
    tk = Tokenizer(_band_config())
    score = MultiPartScore(
        parts={"piano": [Note(60, 70, 0.0, 0.25), Note(64, 70, 0.0, 0.25)]}
    )
    tokens = tk.encode_parts(score)
    # Walk ticks: piano appears at position 0 only.
    piano_positions = []
    pos = None
    saw_piano = False
    for t in tokens:
        if t.type == TokenType.POSITION:
            if saw_piano:
                piano_positions.append(pos)
            pos = t.value
            saw_piano = False
        elif t.type == TokenType.PART and t.value == "piano":
            saw_piano = True
    if saw_piano:
        piano_positions.append(pos)
    assert piano_positions == [0]


def test_absent_voice_decodes_as_rest():
    tk = Tokenizer(_band_config())
    score = MultiPartScore(parts={"piano": [Note(60, 70, 0.0, 0.25)]})
    recovered = tk.decode_parts(tk.encode_parts(score))
    # Only the one sounding voice comes back; there is no phantom second voice.
    assert len(recovered.parts["piano"]) == 1
    note = recovered.parts["piano"][0]
    assert note.pitch == 60
    assert abs(note.start) < 1e-9


def test_full_band_roundtrip_with_chords_and_chorus():
    tk = Tokenizer(_band_config())
    # Two bars, 4 beats each. Performer melody, walking bass, polyphonic piano
    # comps, polyphonic drums. Chords on each beat; two choruses of one bar each.
    performer = [
        Note(72, 95, 0.0, 0.5),
        Note(74, 95, 1.0, 1.5),
        Note(76, 95, 2.5, 3.0),
        Note(71, 95, 5.0, 6.0),
    ]
    bass = [Note(40 + i, 85, float(i), float(i) + 1.0) for i in range(8)]
    piano = [
        Note(60, 65, 0.0, 1.0),
        Note(64, 65, 0.0, 1.0),
        Note(67, 65, 0.0, 1.0),
        Note(62, 65, 4.0, 5.0),
        Note(65, 65, 4.0, 5.0),
    ]
    drums = [
        Note(36, 100, float(i), float(i) + 0.25) for i in range(8)  # kick each beat
    ] + [
        Note(42, 70, i + 0.5, i + 0.75) for i in range(8)  # hat offbeats
    ]
    score = MultiPartScore(
        parts={
            "performer": performer,
            "bass": bass,
            "piano": piano,
            "drums": drums,
        },
        chords={0: "C7", 1: "C7", 2: "F7", 3: "C7", 4: "G7", 5: "F7", 6: "C7", 7: "G7"},
        choruses={0: 0, 1: 1},
    )
    tokens = tk.encode_parts(score)
    # The stream carries PART, CHORD and CHORUS tokens.
    assert {t.value for t in tokens if t.type == TokenType.PART} == {
        "performer",
        "bass",
        "piano",
        "drums",
    }
    assert any(t.type == TokenType.CHORD for t in tokens)
    assert {t.value for t in tokens if t.type == TokenType.CHORUS} == {0, 1}

    recovered = tk.decode_parts(tokens)
    # Every part's onsets and pitches survive to the grid resolution.
    for name, notes in score.parts.items():
        assert _onset_pitch_set(recovered.parts[name]) == _onset_pitch_set(notes), name
    # Chords and choruses round-trip.
    assert recovered.chords == score.chords
    assert recovered.choruses == score.choruses


def test_parts_roundtrip_via_ids():
    tk = Tokenizer(_band_config())
    score = MultiPartScore(
        parts={
            "bass": [Note(40, 90, 0.0, 1.0), Note(43, 90, 1.0, 2.0)],
            "piano": [Note(60, 70, 0.0, 1.0), Note(64, 70, 0.0, 1.0)],
        },
        chords={0: "C7", 1: "F7"},
    )
    ids = tk.encode_parts_ids(score)
    assert all(isinstance(i, int) for i in ids)
    assert all(0 <= i < len(tk.vocab) for i in ids)
    recovered = tk.decode_parts_ids(ids)
    for name, notes in score.parts.items():
        assert _onset_pitch_set(recovered.parts[name]) == _onset_pitch_set(notes), name


def test_melodic_second_voice_part_roundtrips():
    tk = Tokenizer(_band_config())
    score = MultiPartScore(
        parts={
            "performer": [Note(72, 90, 0.0, 0.5)],
            "melodic": [Note(67, 80, 0.5, 1.0), Note(69, 80, 1.0, 1.5)],
        }
    )
    recovered = tk.decode_parts(tk.encode_parts(score))
    assert _onset_pitch_set(recovered.parts["melodic"]) == _onset_pitch_set(
        score.parts["melodic"]
    )


def test_sustain_duration_survives():
    # A note held across several ticks keeps its length through HOLD tokens.
    tk = Tokenizer(_band_config())
    score = MultiPartScore(parts={"bass": [Note(40, 90, 0.0, 2.0)]})
    recovered = tk.decode_parts(tk.encode_parts(score))
    note = recovered.parts["bass"][0]
    assert abs(note.start) < 1e-9
    assert abs(note.end - 2.0) < 1e-9


def test_encode_parts_requires_part_names():
    tk = Tokenizer(TokenizerConfig())  # no part_names
    with pytest.raises(ValueError):
        tk.encode_parts(MultiPartScore(parts={"bass": [Note(40, 90, 0.0, 1.0)]}))


def test_unknown_part_rejected():
    tk = Tokenizer(_band_config())
    with pytest.raises(ValueError):
        tk.encode_parts(MultiPartScore(parts={"guitar": [Note(40, 90, 0.0, 1.0)]}))


def test_m1_vocabulary_unchanged_by_m2_additions():
    # A pure-M1 config (no parts/chords/choruses) produces exactly the M1 ids: the
    # M2 token blocks are appended only when configured.
    m1 = Tokenizer(TokenizerConfig())
    base_len = len(m1.vocab)
    m2 = Tokenizer(_band_config())
    # Every M1 token keeps its id in the M2 vocabulary.
    for tid in range(base_len):
        tok = m1.vocab.token_of(tid)
        assert m2.vocab.id_of(tok) == tid
    # The M2 vocabulary is strictly larger (chords + choruses + parts added).
    assert len(m2.vocab) == base_len + len(CHORD_LABELS) + 4 + len(PART_NAMES)
