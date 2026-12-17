"""Offline tests for the DEL5 M2 band dataset builder (scripts/build_m2_dataset.py).

These exercise the builder's assembly on tiny synthetic inputs: stage (a) and
(b) are driven by an injected fake renderer (so no MMA binary is launched), and
the stage (c) adapters run on in-memory fake tracks (so no ``$DATA_DIR`` and no
network). No training happens. The one thing the real builder does that these
never do is call MMA; everything else -- chart/solo chord derivation, coupling,
scoring, splitting, dataset writing -- is the production code path.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import mido
import pytest

from accompanist.charts import make_render_set
from accompanist.dataset import read_dataset
from accompanist.duet import band_tokenizer_config, write_band_dataset
from accompanist.splits import SPLITS
from accompanist.tokenizer import Note, Token, Tokenizer, TokenType, Vocabulary


def _load_builder():
    path = Path(__file__).resolve().parent.parent / "scripts" / "build_m2_dataset.py"
    spec = importlib.util.spec_from_file_location("build_m2_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


@pytest.fixture
def config():
    return band_tokenizer_config(max_choruses=4)


@pytest.fixture
def tokenizer(config):
    return Tokenizer(config)


def fake_band(_mma_text: str) -> dict[str, list[Note]]:
    """A fixed synthetic band, standing in for an MMA render (no subprocess)."""
    return {
        "bass": [Note(40 + i, 85, float(i), float(i) + 1.0) for i in range(8)],
        "piano": [Note(60, 65, float(2 * i), 2 * i + 1.0) for i in range(4)]
        + [Note(64, 65, float(2 * i), 2 * i + 1.0) for i in range(4)],
        "drums": [Note(36, 100, float(i), i + 0.25) for i in range(8)]
        + [Note(42, 70, i + 0.5, i + 0.75) for i in range(8)],
    }


# -- offline chord / solo helpers -------------------------------------------
def test_chart_chords_and_choruses():
    chords, choruses, total_beats = builder.chart_chords_and_choruses(
        "ii_V_I", key_pc=0, choruses=2, beats_per_bar=4
    )
    # ii-V-I in C: Dm7 G7 Cmaj7 Cmaj7, every beat of a bar carries its chord.
    assert chords[0] == "Dm7"
    assert chords[4] == "G7"
    assert chords[8] == "Cmaj7"
    # Two choruses of a 4-bar form -> 8 bars, 32 beats, chorus index per bar.
    assert total_beats == 32
    assert choruses[0] == 0 and choruses[4] == 1


def _solo_stream(tokenizer, melody, raw_chords, choruses_by_bar):
    """Weave CHORD/CHORUS markers into an encoded melody, as the Weimar loader does."""
    config = tokenizer.config
    spb = config.steps_per_beat
    spbar = config.steps_per_bar
    chord_at = {beat * spb: sym for beat, sym in raw_chords.items()}
    out: list[Token] = []
    bar = -1
    for tok in tokenizer.encode(melody):
        if tok.type is TokenType.BAR:
            bar += 1
            out.append(tok)
            if bar in choruses_by_bar:
                out.append(Token(TokenType.CHORUS, choruses_by_bar[bar]))
        elif tok.type is TokenType.POSITION:
            out.append(tok)
            step = bar * spbar + tok.value
            if step in chord_at:
                out.append(Token(TokenType.CHORD, chord_at[step]))
        else:
            out.append(tok)
    return out


def test_solo_chart_and_mapped_chords(tokenizer):
    melody = [Note(72, 80, 0.0, 0.5), Note(74, 80, 1.0, 1.5)]
    # Weimar shorthand: "C-7" is Cm7, "F7" stays F7.
    tokens = _solo_stream(tokenizer, melody, {0: "C-7", 4: "F7"}, {0: 0})
    solo = SimpleNamespace(tokens=tokens, title="Blue Train", melid=1)
    mel, raw, choruses, total_beats = builder.solo_chart(solo, tokenizer)
    assert [n.pitch for n in mel] == [72, 74]
    assert raw[0] == "C-7"
    assert choruses == {0: 0}
    per_beat = builder.mapped_chords(raw, total_beats)
    assert per_beat[0] == "Cm7"  # mapped from the Weimar symbol
    text = builder.mma_text_from_chords(per_beat, 4, tempo=160, groove="Swing")
    assert "Tempo 160" in text and "Groove Swing" in text


# -- stage (a) --------------------------------------------------------------
def test_build_stage_a_empty_performer_band(config, tokenizer):
    specs = make_render_set(tempos=[160], charts=["ii_V_I"], keys=[0, 2], choruses=2, seed=0)
    pairs, stats = builder.build_stage_a(specs, config, tokenizer, fake_band, min_len=8)
    assert len(pairs) == 2
    assert stats["units"] == 2
    # The tune is the chart (all keys share it); stage and tag are set.
    assert {p.tune_id for p in pairs} == {"ii_V_I"}
    assert all(p.stage == "a" and p.synthetic for p in pairs)
    # No performer part in stage (a); the band carries chords.
    score = tokenizer.decode_parts_ids(pairs[0].ids)
    assert "performer" not in score.parts
    assert set(score.parts) <= {"bass", "piano", "drums"}
    assert score.chords


# -- stage (b) --------------------------------------------------------------
def test_build_stage_b_couples_and_transposes(config, tokenizer):
    melody = [Note(72, 80, 0.0, 0.25), Note(74, 80, 0.5, 0.75), Note(76, 80, 1.0, 1.25)]
    tokens = _solo_stream(tokenizer, melody, {0: "C-7", 1: "F7"}, {0: 0})
    solo = SimpleNamespace(tokens=tokens, title="Solar", melid=7)
    pairs, stats = builder.build_stage_b(
        [solo], config, tokenizer, fake_band, offsets=[0, 2], tempo=160,
        groove="Swing", min_len=8,
    )
    # One pair per transposition key, all tagged stage (b), synthetic, same tune.
    assert len(pairs) == 2
    assert {p.key for p in pairs} == {"C", "D"}
    assert all(p.stage == "b" and p.synthetic for p in pairs)
    assert {p.tune_id for p in pairs} == {"solar"}
    assert all(p.split_group == "tune:solar" for p in pairs)
    # The coupling ran over the whole band.
    assert set(stats["coupling"]) == {"bass", "piano", "drums"}
    score = tokenizer.decode_parts_ids(pairs[0].ids)
    assert "performer" in score.parts


# -- stage (c) adapters -----------------------------------------------------
def test_filobass_adapter_bass_only(config, tokenizer):
    tracks = [
        SimpleNamespace(
            notes=[Note(40, 85, 0.0, 1.0), Note(43, 85, 1.0, 2.0)],
            name="Doxy",
            title="Doxy",
        )
    ]
    pairs = builder.filobass_band_pairs(tracks, config, tokenizer, min_len=4)
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.source == "filobass" and not pair.synthetic and pair.stage == "c"
    assert pair.split_group == "tune:doxy"
    assert set(tokenizer.decode_parts_ids(pair.ids).parts) == {"bass"}


def test_groove_adapter_drums_only_grouped_by_drummer(config, tokenizer):
    perfs = [
        SimpleNamespace(
            notes=[Note(36, 100, float(i), i + 0.25) for i in range(8)],
            id="drummer1/session1/5",
        )
    ]
    pairs = builder.groove_band_pairs(perfs, config, tokenizer, min_len=4)
    assert len(pairs) == 1
    assert pairs[0].tune_id == "drummer1"  # split groups by drummer
    assert pairs[0].split_group == ""  # Groove has no cross-source tune identity
    assert set(tokenizer.decode_parts_ids(pairs[0].ids).parts) == {"drums"}


def test_jazzsamba_adapter_horns_and_bass(config, tokenizer):
    take = Path("async/songs/song_x/preferred")
    tracks = [
        SimpleNamespace(
            notes=[Note(72, 90, 0.0, 0.5), Note(74, 90, 1.0, 1.5)],
            instrument="trumpet",
            title="Song X",
            midi_path=take / "trumpet.transcribed.derived.mid",
        ),
        SimpleNamespace(
            notes=[Note(60, 80, 0.0, 0.5), Note(62, 80, 1.0, 1.5)],
            instrument="saxophone_tenor",
            title="Song X",
            midi_path=take / "sax.transcribed.derived.mid",
        ),
        SimpleNamespace(
            notes=[Note(40, 85, float(i), float(i) + 1.0) for i in range(4)],
            instrument="bass",
            title="Song X",
            midi_path=take / "bass.transcribed.derived.mid",
        ),
    ]
    pairs = builder.jazzsamba_band_pairs(tracks, config, tokenizer, min_len=4)
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.source == "jazzsamba" and not pair.synthetic
    assert pair.split_group == "tune:song x"
    parts = tokenizer.decode_parts_ids(pair.ids).parts
    # First horn is the performer, second horn the melodic voice, plus the bass.
    assert set(parts) == {"performer", "melodic", "bass"}


# -- stage (c) over the real loaders (no MMA, no $DATA_DIR) -----------------
def _write_drum_midi(path: Path, *, beats: int = 4, stack: int = 5) -> None:
    """A drum MIDI with ``stack`` simultaneous hits on each of ``beats`` beats.

    Written with raw MIDI so ``load_groove`` reads it through its own tokenizer:
    a beat with five coincident hits needs more than the band's four voices,
    which is exactly the drum polyphony the Groove loader's wider voice budget
    exists for.
    """
    pitches = [36, 38, 42, 46, 49][:stack]
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    for beat in range(beats):
        for i, pitch in enumerate(pitches):
            gap = 240 if (beat > 0 and i == 0) else 0
            track.append(mido.Message("note_on", note=pitch, velocity=100, channel=9, time=gap))
        for i, pitch in enumerate(pitches):
            dur = 240 if i == 0 else 0
            track.append(mido.Message("note_off", note=pitch, velocity=0, channel=9, time=dur))
    mid.save(str(path))


def test_build_stage_c_groove_polyphony_uses_loader_voice_budget(
    tmp_path, config, tokenizer
):
    """build_stage_c must not force the 4-voice band tokenizer on Groove.

    A real drum performance stacks more than four coincident hits; the Groove
    loader reads it with its own wider voice budget, and the builder thins each
    part to the band budget only when it assembles the score. Forcing the band
    tokenizer onto the loader (the earlier bug) rejected the performance while
    merely reading its notes.
    """
    groove_dir = tmp_path / "groove"
    groove_dir.mkdir()
    _write_drum_midi(groove_dir / "perf.mid", beats=4, stack=5)
    (groove_dir / "info.csv").write_text(
        "id,style,bpm,time_signature,split,midi_filename\n"
        "drummerX/s1/1,jazz/swing,140,4-4,train,perf.mid\n"
    )

    # No filobass/ or jazzsamba/ under tmp_path, so only Groove contributes.
    pairs, stats = builder.build_stage_c(tmp_path, config, tokenizer, min_len=4)

    assert stats["filobass"] == "not present"
    assert stats["jazzsamba"] == "not present"
    assert stats["groove"] == {"performances": 1, "pairs": 1}
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.source == "groove" and not pair.synthetic and pair.stage == "c"
    assert pair.tune_id == "drummerX"
    # The drums survive, thinned to the band's voice budget.
    score = tokenizer.decode_parts_ids(pair.ids)
    assert set(score.parts) == {"drums"}
    starts: dict[float, int] = {}
    for note in score.parts["drums"]:
        starts[note.start] = starts.get(note.start, 0) + 1
    assert max(starts.values()) <= config.num_voices


# -- holdout + full dataset write -------------------------------------------
def test_resolve_dataset_holdout(tmp_path, config, tokenizer):
    tracks = [SimpleNamespace(notes=[Note(40, 85, 0.0, 1.0)], name="Doxy", title="Doxy")]
    pairs = builder.filobass_band_pairs(tracks, config, tokenizer, min_len=1)
    holdout_file = tmp_path / "filobass_verified.json"
    holdout_file.write_text(json.dumps([{"tune": "Doxy", "status": "verified"}]))
    holdout = builder.resolve_dataset_holdout(pairs, holdout_file)
    assert holdout == frozenset({"tune:doxy"})
    # No file -> empty holdout.
    assert builder.resolve_dataset_holdout(pairs, None) == frozenset()


def test_full_staged_write_has_all_stages(tmp_path, config, tokenizer):
    specs = make_render_set(tempos=[160], charts=["ii_V_I"], keys=[0], choruses=2, seed=0)
    pairs = []
    pairs += builder.build_stage_a(specs, config, tokenizer, fake_band, min_len=8)[0]
    melody = [Note(72, 80, 0.0, 0.25), Note(74, 80, 1.0, 1.25)]
    solo = SimpleNamespace(
        tokens=_solo_stream(tokenizer, melody, {0: "C-7"}, {0: 0}),
        title="Solar",
        melid=7,
    )
    pairs += builder.build_stage_b(
        [solo], config, tokenizer, fake_band, offsets=[0], tempo=160, groove="Swing",
        min_len=8,
    )[0]
    pairs += builder.filobass_band_pairs(
        [SimpleNamespace(notes=[Note(40, 85, 0.0, 2.0)], name="Doxy", title="Doxy")],
        config,
        tokenizer,
        min_len=4,
    )
    summary = write_band_dataset(tmp_path / "m2", pairs, config)
    stages = set(summary["by_stage_source_split"])
    assert stages == {"a", "b", "c"}
    # Every split dir reads back with the band vocabulary intact.
    for split in SPLITS:
        ds = read_dataset(tmp_path / "m2" / split)
        assert len(Vocabulary(ds.config)) == len(tokenizer.vocab)
