"""Offline tests for the performer-to-bass coupling (DEL4 responsiveness).

These build tiny in-memory note lists and never launch MMA, a subprocess, the
network, ``$DATA_DIR`` or the GPU.
"""

from accompanist.duet_coupling import (
    CouplingParams,
    band_coupling_stats,
    couple_band_to_performer,
    couple_bass_to_performer,
    couple_drums_to_performer,
    couple_piano_to_performer,
    coupling_stats,
    performer_onset_rate,
)
from accompanist.tokenizer import Note


def walking_bass(num_beats: int, pitch: int = 36) -> list[Note]:
    """One bass onset per beat, each sustaining to the next beat."""
    return [Note(pitch, 90, float(b), float(b) + 1.0, 0) for b in range(num_beats)]


def performer(onsets_per_beat: list[int], pitch: int = 60) -> list[Note]:
    """A performer part with the given number of onsets on each beat."""
    notes: list[Note] = []
    for beat, count in enumerate(onsets_per_beat):
        for k in range(count):
            start = beat + (k / count if count else 0.0)
            notes.append(Note(pitch, 80, start, start + 0.1, 0))
    return notes


def test_onset_rate_is_a_causal_windowed_average():
    params = CouplingParams(window_beats=2)
    perf = performer([0, 2, 4, 0])
    rates = performer_onset_rate(perf, 4, params)
    # beat 0: only itself in window -> 0/1; beat 1: (0+2)/2; beat 2: (2+4)/2;
    # beat 3: (4+0)/2.
    assert rates == [0.0, 1.0, 3.0, 2.0]


def test_busy_region_thins_the_bass_on_weak_beats():
    params = CouplingParams()
    bass = walking_bass(4)
    # Dense soloist on every beat -> every beat is busy.
    perf = performer([3, 3, 3, 3])
    coupled = couple_bass_to_performer(perf, bass, params)
    starts = [n.start for n in coupled]
    # Weak beats (1 and 3) drop their onset; strong beats (0 and 2) remain.
    assert starts == [0.0, 2.0]
    # The strong-beat notes are held across the dropped weak beats.
    assert coupled[0].end >= 2.0
    assert coupled[1].end >= 4.0


def test_sparse_region_fills_between_walking_notes():
    params = CouplingParams()
    bass = walking_bass(4)
    perf: list[Note] = []  # soloist lays out -> every beat sparse
    coupled = couple_bass_to_performer(perf, bass, params)
    # One added onset between each walking note (and after the last).
    assert len(coupled) > len(bass)
    added = [n for n in coupled if abs(n.start - round(n.start)) > 1e-9]
    assert added, "expected off-beat fill onsets"
    # Fills are at the midpoints, e.g. 0.5, 1.5, 2.5.
    assert any(abs(n.start - 0.5) < 1e-9 for n in coupled)


def test_medium_region_leaves_the_bass_unchanged():
    params = CouplingParams()
    bass = walking_bass(4)
    perf = performer([1, 1, 1, 1])  # rate 1.0 everywhere -> medium
    coupled = couple_bass_to_performer(perf, bass, params)
    assert [(n.start, n.pitch) for n in coupled] == [
        (n.start, n.pitch) for n in bass
    ]


def test_coupling_preserves_pitches_and_range():
    params = CouplingParams()
    bass = [Note(36 + (b % 3) * 5, 90, float(b), float(b) + 1.0, 0) for b in range(8)]
    perf = performer([3, 3, 3, 3, 0, 0, 0, 0])
    coupled = couple_bass_to_performer(perf, bass, params)
    original_pitches = {n.pitch for n in bass}
    assert {n.pitch for n in coupled} <= original_pitches
    assert all(21 <= n.pitch <= 108 for n in coupled)


def test_stats_show_bass_busier_when_soloist_sparse():
    params = CouplingParams()
    bass = walking_bass(8)
    # Busy on the first bar, laying out on the second.
    perf = performer([3, 3, 3, 3, 0, 0, 0, 0])
    coupled = couple_bass_to_performer(perf, bass, params)
    stats = coupling_stats(perf, bass, coupled, params)
    orig = stats["original_onsets_per_beat"]
    coup = stats["coupled_onsets_per_beat"]
    # The coupled bass plays fewer onsets per beat where the soloist is busy and
    # more where the soloist is sparse, compared with the original walking bass.
    assert coup["busy"] < orig["busy"]
    assert coup["sparse"] > orig["sparse"]


def test_empty_bass_returns_empty():
    assert couple_bass_to_performer(performer([1, 1]), [], CouplingParams()) == []


# ---------------------------------------------------------------------------
# M2 band coupling: piano lays out / fills, drums simplify, band dispatch.
# ---------------------------------------------------------------------------
def piano_chords(num_beats: int) -> list[Note]:
    """A three-note comping chord struck on each beat."""
    notes: list[Note] = []
    for beat in range(num_beats):
        for pitch in (60, 64, 67):
            notes.append(Note(pitch, 65, float(beat), float(beat) + 1.0, 0))
    return notes


def drums_with_offbeats(num_beats: int) -> list[Note]:
    """A kick on each beat and a hat on each off-beat."""
    kicks = [Note(36, 100, float(b), float(b) + 0.25, 0) for b in range(num_beats)]
    hats = [Note(42, 70, b + 0.5, b + 0.75, 0) for b in range(num_beats)]
    return kicks + hats


def test_piano_lays_out_when_soloist_busy():
    params = CouplingParams()
    piano = piano_chords(4)
    coupled = couple_piano_to_performer(performer([3, 3, 3, 3]), piano, params)
    # Every beat is busy, so the piano lays out entirely.
    assert coupled == []


def test_piano_fills_when_soloist_sparse():
    params = CouplingParams()
    piano = piano_chords(4)
    coupled = couple_piano_to_performer([], piano, params)
    # Soloist lays out everywhere, so the piano fills: more onsets than played.
    assert len(coupled) > len(piano)
    # Fills land off the beat (midpoints) and repeat pitches already played.
    added = [n for n in coupled if abs(n.start - round(n.start)) > 1e-9]
    assert added
    assert {n.pitch for n in coupled} <= {n.pitch for n in piano}


def test_piano_unchanged_when_medium():
    params = CouplingParams()
    piano = piano_chords(4)
    coupled = couple_piano_to_performer(performer([1, 1, 1, 1]), piano, params)
    assert _onset_pitch(coupled) == _onset_pitch(piano)


def test_drums_simplify_under_busy_soloist():
    params = CouplingParams()
    drums = drums_with_offbeats(4)
    coupled = couple_drums_to_performer(performer([3, 3, 3, 3]), drums, params)
    # Busy everywhere: off-beat hats are dropped, on-beat kicks kept.
    assert all(abs(n.start - round(n.start)) < 1e-9 for n in coupled)
    assert {n.pitch for n in coupled} == {36}
    assert len(coupled) == 4


def test_drums_unchanged_when_soloist_sparse():
    params = CouplingParams()
    drums = drums_with_offbeats(4)
    coupled = couple_drums_to_performer([], drums, params)
    assert _onset_pitch(coupled) == _onset_pitch(drums)


def test_drums_keep_percussion_pitches():
    params = CouplingParams()
    drums = drums_with_offbeats(4)
    coupled = couple_drums_to_performer(performer([3, 3, 3, 3]), drums, params)
    assert {n.pitch for n in coupled} <= {n.pitch for n in drums}


def test_couple_band_dispatches_and_leaves_melodic_untouched():
    params = CouplingParams()
    perf = performer([3, 3, 3, 3])
    melodic = [Note(67, 80, 0.5, 1.0, 0), Note(69, 80, 1.5, 2.0, 0)]
    band = {
        "bass": walking_bass(4),
        "piano": piano_chords(4),
        "drums": drums_with_offbeats(4),
        "melodic": melodic,
    }
    coupled = couple_band_to_performer(perf, band, params)
    assert set(coupled) == set(band)
    # Each accompaniment part reacted; the melodic voice passed through verbatim.
    assert coupled["piano"] == []  # laid out under a busy soloist
    assert all(abs(n.start - round(n.start)) < 1e-9 for n in coupled["drums"])
    assert _onset_pitch(coupled["melodic"]) == _onset_pitch(melodic)


def test_band_coupling_stats_show_per_part_effect():
    params = CouplingParams()
    # Busy on the first bar, laying out on the second.
    perf = performer([3, 3, 3, 3, 0, 0, 0, 0])
    band = {
        "bass": walking_bass(8),
        "piano": piano_chords(8),
        "drums": drums_with_offbeats(8),
    }
    coupled = couple_band_to_performer(perf, band, params)
    stats = band_coupling_stats(perf, band, coupled, params)
    assert set(stats) == {"bass", "piano", "drums"}
    # Bass and piano are busier where the soloist is sparse than where busy.
    for part in ("bass", "piano"):
        per_beat = stats[part]["coupled_onsets_per_beat"]
        assert per_beat["sparse"] > per_beat["busy"]
    # Drums thin under a busy soloist relative to the original.
    drum = stats["drums"]
    assert drum["coupled_onsets_per_beat"]["busy"] < drum["original_onsets_per_beat"]["busy"]


def _onset_pitch(notes: list[Note]) -> list[tuple[float, int]]:
    return sorted((round(n.start, 6), n.pitch) for n in notes)
