"""Offline tests for the standard charts and their MMA rendering.

These test chart definitions, transposition to all 12 keys, bars per chorus and
MMA input generation as pure Python. No MMA, no subprocess, no network, no
``$DATA_DIR``.
"""

import pytest

from accompanist.charts import (
    GROOVE_POOL,
    NOTE_NAMES,
    STANDARD_CHARTS,
    BackingSpec,
    Chart,
    Chord,
    HumaniseSpec,
    chart_bar_names,
    chart_to_mma,
    enumerate_specs,
    make_render_set,
    unit_id,
)

EXPECTED_BARS = {
    "blues_major": 12,
    "blues_minor": 12,
    "ii_V_I": 4,
    "circle_of_fifths": 8,
    "rhythm_changes": 32,
    "modal_vamp": 2,
}


def test_all_standard_charts_present():
    assert set(STANDARD_CHARTS) == set(EXPECTED_BARS)


@pytest.mark.parametrize("name,bars", EXPECTED_BARS.items())
def test_bars_per_chorus(name, bars):
    assert STANDARD_CHARTS[name].bars_per_chorus == bars
    assert len(STANDARD_CHARTS[name].bars) == bars


def test_blues_form_roots_in_c():
    roots = [c.root for c in STANDARD_CHARTS["blues_major"].bars]
    assert roots == [0, 5, 0, 0, 5, 5, 0, 0, 7, 5, 0, 7]
    assert all(c.quality == "7" for c in STANDARD_CHARTS["blues_major"].bars)


def test_ii_V_I_in_c():
    bars = STANDARD_CHARTS["ii_V_I"].bars
    assert [(c.root, c.quality) for c in bars] == [
        (2, "m7"),
        (7, "7"),
        (0, "maj7"),
        (0, "maj7"),
    ]


def test_circle_of_fifths_moves_by_fourths():
    roots = [c.root for c in STANDARD_CHARTS["circle_of_fifths"].bars]
    assert roots == [0, 5, 10, 3, 8, 1, 6, 11]
    assert all(c.quality == "7" for c in STANDARD_CHARTS["circle_of_fifths"].bars)


def test_blues_minor_form_in_c():
    bars = STANDARD_CHARTS["blues_minor"].bars
    assert [(c.root, c.quality) for c in bars] == [
        (0, "m7"),
        (5, "m7"),
        (0, "m7"),
        (0, "m7"),
        (5, "m7"),
        (5, "m7"),
        (0, "m7"),
        (0, "m7"),
        (8, "7"),
        (7, "7"),
        (0, "m7"),
        (7, "7"),
    ]


def test_rhythm_changes_is_aaba_32_bars():
    bars = STANDARD_CHARTS["rhythm_changes"].bars
    assert len(bars) == 32
    a_section = [(c.root, c.quality) for c in bars[0:8]]
    expected_a = [
        (0, "maj7"),
        (9, "m7"),
        (2, "m7"),
        (7, "7"),
        (0, "maj7"),
        (0, "7"),
        (5, "maj7"),
        (7, "7"),
    ]
    assert a_section == expected_a
    # A A B A: the three A sections (bars 0-7, 8-15, 24-31) are identical.
    assert [(c.root, c.quality) for c in bars[8:16]] == expected_a
    assert [(c.root, c.quality) for c in bars[24:32]] == expected_a
    # Bridge (bars 16-23): dominant cycle III7 VI7 II7 V7, two bars each.
    bridge = [(c.root, c.quality) for c in bars[16:24]]
    assert bridge == [
        (4, "7"),
        (4, "7"),
        (9, "7"),
        (9, "7"),
        (2, "7"),
        (2, "7"),
        (7, "7"),
        (7, "7"),
    ]


def test_modal_vamp_is_two_chord_dorian_cell():
    bars = STANDARD_CHARTS["modal_vamp"].bars
    assert [(c.root, c.quality) for c in bars] == [(0, "m7"), (5, "7")]


def test_new_charts_transpose_to_several_keys():
    # blues_minor in C, F and A: tonic root tracks the key.
    for pc in (0, 5, 9):
        bars = STANDARD_CHARTS["blues_minor"].transpose(pc).bars
        assert bars[0].root == pc and bars[0].quality == "m7"
        # bar 9 is the V7, a perfect fifth (7 semitones) above the tonic.
        assert bars[9] == Chord((pc + 7) % 12, "7")
    # rhythm_changes bridge head in G (pc 7): III7 is B7 (root 11).
    rc_g = STANDARD_CHARTS["rhythm_changes"].transpose(7)
    assert rc_g.bars[16] == Chord(11, "7")
    # modal_vamp in D (pc 2): Dm7 then G7.
    mv_d = STANDARD_CHARTS["modal_vamp"].transpose(2)
    assert [(c.root, c.quality) for c in mv_d.bars] == [(2, "m7"), (7, "7")]


def test_chart_bar_names_renders_one_chorus():
    assert chart_bar_names(STANDARD_CHARTS["modal_vamp"], key_pc=2) == ["Dm7", "G7"]
    names = chart_bar_names(STANDARD_CHARTS["ii_V_I"])
    assert names == ["Dm7", "G7", "Cmaj7", "Cmaj7"]
    assert len(chart_bar_names(STANDARD_CHARTS["rhythm_changes"])) == 32


def test_chord_transpose_wraps_octave():
    assert Chord(7, "7").transpose(7) == Chord(2, "7")
    assert Chord(0, "maj7").transpose(12) == Chord(0, "maj7")


def test_transpose_preserves_quality_and_bar_count():
    chart = STANDARD_CHARTS["ii_V_I"]
    for pc in range(12):
        t = chart.transpose(pc)
        assert isinstance(t, Chart)
        assert t.bars_per_chorus == chart.bars_per_chorus
        assert [c.quality for c in t.bars] == [c.quality for c in chart.bars]
        assert [c.root for c in t.bars] == [(c.root + pc) % 12 for c in chart.bars]


def test_mma_chord_names():
    assert Chord(0, "7").mma_name() == "C7"
    assert Chord(2, "m7").mma_name() == "Dm7"
    assert Chord(0, "maj7").mma_name() == "Cmaj7"
    assert Chord(3, "7").mma_name() == "Eb7"


def test_unknown_quality_rejected():
    with pytest.raises(ValueError):
        Chord(0, "dim7")


def test_chart_to_mma_header_and_bars():
    text = chart_to_mma(STANDARD_CHARTS["ii_V_I"], tempo=140, key_pc=0, groove="Swing")
    lines = text.splitlines()
    assert lines[0] == "Tempo 140"
    assert lines[1] == "Groove Swing"
    bar_lines = [ln for ln in lines if ln and ln[0].isdigit()]
    assert bar_lines == ["1 Dm7", "2 G7", "3 Cmaj7", "4 Cmaj7"]


def test_chart_to_mma_transposes():
    text = chart_to_mma(STANDARD_CHARTS["ii_V_I"], tempo=120, key_pc=2)
    bar_lines = [ln for ln in text.splitlines() if ln and ln[0].isdigit()]
    # ii-V-I up two semitones: Em7 A7 Dmaj7 Dmaj7.
    assert bar_lines == ["1 Em7", "2 A7", "3 Dmaj7", "4 Dmaj7"]


def test_chart_to_mma_multiple_choruses_number_bars_continuously():
    text = chart_to_mma(STANDARD_CHARTS["ii_V_I"], tempo=120, choruses=3)
    bar_lines = [ln for ln in text.splitlines() if ln and ln[0].isdigit()]
    assert len(bar_lines) == 12
    assert bar_lines[0].startswith("1 ")
    assert bar_lines[-1].startswith("12 ")


def test_chart_to_mma_rejects_zero_choruses():
    with pytest.raises(ValueError):
        chart_to_mma(STANDARD_CHARTS["ii_V_I"], tempo=120, choruses=0)


def test_enumerate_specs_covers_all_12_keys_per_chart():
    specs = enumerate_specs(tempos=[120, 160], choruses=2)
    assert len(specs) == len(STANDARD_CHARTS) * 12 * 2
    for name in STANDARD_CHARTS:
        keys = {s.key for s in specs if s.chart == name}
        assert keys == set(NOTE_NAMES)
        assert len(keys) == 12


def test_enumerate_specs_metadata_consistent():
    specs = enumerate_specs(charts=["blues_major"], tempos=[90], choruses=2)
    assert len(specs) == 12
    for spec in specs:
        assert isinstance(spec, BackingSpec)
        assert spec.chart == "blues_major"
        assert spec.bars_per_chorus == 12
        assert spec.total_bars == 24
        assert spec.key == NOTE_NAMES[spec.key_pc]


def test_enumerate_specs_requires_tempo():
    with pytest.raises(ValueError):
        enumerate_specs(tempos=[])


def test_unit_id_stem():
    assert unit_id("blues_major", "Eb", 160) == "blues_major_Eb_160bpm"


# --- Humanise directives and randomised render sets ---


def test_chart_to_mma_without_humanise_has_no_alltracks_lines():
    text = chart_to_mma(STANDARD_CHARTS["ii_V_I"], tempo=120, groove="Swing")
    assert "Alltracks" not in text
    # Header stays Tempo then Groove then a blank line before the bars.
    lines = text.splitlines()
    assert lines[:3] == ["Tempo 120", "Groove Swing", ""]


def test_chart_to_mma_emits_requested_humanise_directives():
    text = chart_to_mma(
        STANDARD_CHARTS["ii_V_I"],
        tempo=120,
        groove="Swing",
        rtime=5,
        rvolume=20,
        rskip=3,
    )
    lines = text.splitlines()
    assert lines[0] == "Tempo 120"
    assert lines[1] == "Groove Swing"
    assert lines[2:5] == [
        "Alltracks RTime 5",
        "Alltracks RVolume 20",
        "Alltracks RSkip 3",
    ]
    # Bars still follow after a blank separator and number continuously.
    bar_lines = [ln for ln in lines if ln and ln[0].isdigit()]
    assert bar_lines == ["1 Dm7", "2 G7", "3 Cmaj7", "4 Cmaj7"]


def test_chart_to_mma_omits_unset_humanise_params():
    text = chart_to_mma(STANDARD_CHARTS["ii_V_I"], tempo=120, rvolume=15)
    assert "Alltracks RVolume 15" in text
    assert "RTime" not in text
    assert "RSkip" not in text


def test_chart_to_mma_rejects_negative_humanise():
    with pytest.raises(ValueError):
        chart_to_mma(STANDARD_CHARTS["ii_V_I"], tempo=120, rtime=-1)


def test_humanise_spec_rejects_bad_range():
    with pytest.raises(ValueError):
        HumaniseSpec(rtime=(5, 1))
    with pytest.raises(ValueError):
        HumaniseSpec(rskip=(-1, 3))


def _humanise_tuple(spec):
    return (spec.rtime, spec.rvolume, spec.rskip)


def test_make_render_set_is_deterministic_under_a_fixed_seed():
    kwargs = dict(charts=["blues_major"], tempos=[120, 160], seed=7)
    first = make_render_set(**kwargs)
    second = make_render_set(**kwargs)
    assert first == second
    # Every unit of the grid is present (chart x 12 keys x 2 tempos).
    assert len(first) == 12 * 2


def test_make_render_set_varies_with_seed():
    a = make_render_set(charts=["blues_major"], tempos=[120], seed=1)
    b = make_render_set(charts=["blues_major"], tempos=[120], seed=2)
    assert a != b


def test_make_render_set_spans_many_grooves_and_feels():
    specs = make_render_set(tempos=[120, 160, 200], seed=3)
    grooves = {s.groove for s in specs}
    feels = {_humanise_tuple(s) for s in specs}
    # A render set spans many grooves and humanise feels (anti-overfitting).
    assert len(grooves) > 1
    assert len(feels) > 1
    # Draws stay inside the pool and the default humanise ranges.
    assert grooves <= set(GROOVE_POOL)
    for spec in specs:
        assert 0 <= spec.rtime <= 6
        assert 0 <= spec.rvolume <= 20
        assert 0 <= spec.rskip <= 6


def test_make_render_set_respects_custom_grooves_and_humanise():
    specs = make_render_set(
        charts=["ii_V_I"],
        tempos=[120],
        grooves=["Swing", "BossaNova"],
        humanise=HumaniseSpec(rtime=(2, 2), rvolume=(0, 0), rskip=(1, 1)),
        seed=0,
    )
    assert {s.groove for s in specs} <= {"Swing", "BossaNova"}
    for spec in specs:
        assert spec.rtime == 2
        assert spec.rvolume == 0
        assert spec.rskip == 1


def test_make_render_set_specs_carry_chart_metadata():
    specs = make_render_set(charts=["ii_V_I"], tempos=[90], choruses=2, seed=0)
    assert len(specs) == 12
    for spec in specs:
        assert isinstance(spec, BackingSpec)
        assert spec.chart == "ii_V_I"
        assert spec.bars_per_chorus == 4
        assert spec.total_bars == 8
        assert spec.key == NOTE_NAMES[spec.key_pc]


def test_make_render_set_rejects_empty_grooves_and_tempos():
    with pytest.raises(ValueError):
        make_render_set(tempos=[120], grooves=[])
    with pytest.raises(ValueError):
        make_render_set(tempos=[])

