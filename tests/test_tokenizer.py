"""Round-trip and schema tests for the tokenizer.

The round-trip tests assert that MIDI -> tokens -> MIDI preserves every pitch and
keeps every onset within the grid quantisation, on the committed fixtures and on
scripted notes that probe microtiming, polyphony and the vocabulary.
"""

from pathlib import Path

import pytest

from accompanist.tokenizer import (
    Note,
    Token,
    Tokenizer,
    TokenizerConfig,
    TokenType,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _onset_pitch_set(notes):
    return sorted((round(n.start, 6), n.pitch) for n in notes)


@pytest.mark.parametrize("name", ["monophonic", "polyphonic"])
@pytest.mark.parametrize("steps_per_beat", [4, 3, 6])
def test_midi_roundtrip_fixtures(tmp_path, name, steps_per_beat):
    tk = Tokenizer(TokenizerConfig(steps_per_beat=steps_per_beat))
    original = tk.read_midi(FIXTURES / f"{name}.mid")
    assert original, "fixture should contain notes"

    tokens = tk.encode(original)
    out_path = tmp_path / f"{name}.out.mid"
    tk.decode_to_midi(tokens, out_path)
    recovered = tk.read_midi(out_path)

    # No pitch loss: the multiset of pitches is identical.
    assert sorted(n.pitch for n in original) == sorted(n.pitch for n in recovered)

    # No onset loss beyond grid quantisation: each original onset is matched by a
    # recovered onset of the same pitch within one grid step.
    grid_step = 1.0 / steps_per_beat
    recovered_by_pitch: dict[int, list[float]] = {}
    for n in recovered:
        recovered_by_pitch.setdefault(n.pitch, []).append(n.start)
    for n in original:
        candidates = recovered_by_pitch.get(n.pitch, [])
        assert candidates, f"pitch {n.pitch} missing after round trip"
        nearest = min(candidates, key=lambda s: abs(s - n.start))
        assert abs(nearest - n.start) <= grid_step + 1e-9


def test_microtiming_offset_captured():
    # An off-grid onset is recovered far more tightly than the grid step, because
    # the residual is stored as a signed microtiming offset.
    tk = Tokenizer(TokenizerConfig(steps_per_beat=4, microtiming_bins=8))
    grid_step = 0.25
    note = Note(pitch=60, velocity=90, start=0.52, end=1.0)
    recovered = tk.decode(tk.encode([note]))
    assert len(recovered) == 1
    err = abs(recovered[0].start - note.start)
    assert err <= grid_step / 8 / 2 + 1e-9
    assert err < grid_step


def test_microtiming_sign():
    tk = Tokenizer(TokenizerConfig(steps_per_beat=4))
    ahead = tk.decode(tk.encode([Note(60, 80, 0.47, 1.0)]))[0].start
    behind = tk.decode(tk.encode([Note(60, 80, 0.53, 1.0)]))[0].start
    assert ahead < 0.5 < behind


def test_polyphony_split_into_voices():
    # A three-note chord uses three distinct voices in the token stream.
    tk = Tokenizer(TokenizerConfig(steps_per_beat=4))
    chord = [Note(60, 80, 0.0, 1.0), Note(64, 80, 0.0, 1.0), Note(67, 80, 0.0, 1.0)]
    tokens = tk.encode(chord)
    onset_voices = []
    current_voice = None
    for t in tokens:
        if t.type == TokenType.VOICE:
            current_voice = t.value
        elif t.type == TokenType.NOTE:
            onset_voices.append(current_voice)
    assert sorted(onset_voices) == [0, 1, 2]
    recovered = tk.decode(tokens)
    assert sorted(n.pitch for n in recovered) == [60, 64, 67]
    assert all(abs(n.start) < 1e-9 for n in recovered)


def test_too_many_simultaneous_voices_rejected():
    tk = Tokenizer(TokenizerConfig(num_voices=2))
    chord = [Note(60, 80, 0.0, 1.0), Note(64, 80, 0.0, 1.0), Note(67, 80, 0.0, 1.0)]
    with pytest.raises(ValueError):
        tk.encode(chord)


def test_token_stream_structure():
    tk = Tokenizer(TokenizerConfig(steps_per_beat=4, num_voices=1))
    tokens = tk.encode([Note(60, 80, 0.0, 0.25)])
    assert tokens[0] == Token(TokenType.BAR)
    assert tokens[1] == Token(TokenType.POSITION, 0)
    assert tokens[2] == Token(TokenType.VOICE, 0)
    assert tokens[3] == Token(TokenType.NOTE)
    assert tokens[4].type == TokenType.PITCH and tokens[4].value == 60
    assert tokens[5].type == TokenType.VELOCITY
    assert tokens[6].type == TokenType.MICRO


def test_id_roundtrip_matches_token_roundtrip():
    tk = Tokenizer(TokenizerConfig())
    notes = tk.read_midi(FIXTURES / "polyphonic.mid")
    ids = tk.encode_ids(notes)
    assert all(isinstance(i, int) for i in ids)
    assert all(0 <= i < len(tk.vocab) for i in ids)
    by_ids = _onset_pitch_set(tk.decode_ids(ids))
    by_tokens = _onset_pitch_set(tk.decode(tk.encode(notes)))
    assert by_ids == by_tokens


def test_m2_tokens_reserved_in_vocabulary():
    # Chord and chorus tokens exist in the schema when configured, so M2 has room,
    # but M1 encoding never emits them.
    cfg = TokenizerConfig(chord_labels=("C7", "F7", "G7"), max_choruses=4)
    tk = Tokenizer(cfg)
    assert tk.vocab.id_of(Token(TokenType.CHORD, "C7")) >= 0
    assert tk.vocab.id_of(Token(TokenType.CHORUS, 0)) >= 0
    tokens = tk.encode(tk.read_midi(FIXTURES / "monophonic.mid"))
    assert not any(t.type in (TokenType.CHORD, TokenType.CHORUS) for t in tokens)


def test_rest_and_hold_present():
    tk = Tokenizer(TokenizerConfig(steps_per_beat=4, num_voices=1))
    # A half-note then silence: onset, holds, then rests.
    tokens = tk.encode([Note(60, 80, 0.0, 0.5)])
    kinds = {t.type for t in tokens}
    assert TokenType.HOLD in kinds
    assert TokenType.REST in kinds


def test_empty_input_roundtrips():
    tk = Tokenizer(TokenizerConfig())
    assert tk.encode([]) == []
    assert tk.decode([]) == []


def test_fixtures_are_tiny():
    for name in ("monophonic", "polyphonic"):
        assert (FIXTURES / f"{name}.mid").stat().st_size < 4096
