"""Tests for the deterministic split-by-tune logic (DEL1).

These run offline with no ``$DATA_DIR``: the split logic is exercised on small
fabricated :class:`SplitRecord` collections, never the real loaders.
"""

import pytest

from accompanist.splits import (
    SPLITS,
    SplitProportions,
    SplitRecord,
    assign_split,
    split_records,
    summarize,
    tune_assignment,
)


def _records():
    """A fabricated multi-source collection with repeated tunes."""
    recs = []
    # Weimar: two takes each of 30 tunes -> tunes must not straddle splits.
    for i in range(30):
        title = f"tune-{i}"
        for take in range(2):
            recs.append(
                SplitRecord(
                    source="weimar",
                    record_id=f"weimar/{i}-{take}",
                    tune_id=title,
                    key=["C", "F", "Bb"][i % 3],
                    form="Blues" if i % 2 else "unknown",
                    licence="ODbL 1.0",
                )
            )
    # Groove: several performances per drummer -> grouped by drummer.
    for d in range(12):
        for p in range(3):
            recs.append(
                SplitRecord(
                    source="groove",
                    record_id=f"groove/drummer{d}/{p}",
                    tune_id=f"drummer{d}",
                    key="n/a",
                    form=["rock", "jazz/swing", "funk"][p % 3],
                    licence="CC BY 4.0",
                )
            )
    # FiloBass: one record per tune.
    for i in range(20):
        recs.append(
            SplitRecord(
                source="filobass",
                record_id=f"filobass/track-{i}",
                tune_id=f"track-{i}",
                key="unknown",
                form="unknown",
                licence="MIT",
            )
        )
    return recs


def test_no_tune_in_two_splits():
    records = _records()
    by_split = split_records(records)
    placement: dict[tuple[str, str], str] = {}
    for split, recs in by_split.items():
        for rec in recs:
            tune = (rec.source, rec.tune_id)
            if tune in placement:
                assert placement[tune] == split, f"{tune} straddles splits"
            else:
                placement[tune] = split


def test_every_record_placed_exactly_once():
    records = _records()
    by_split = split_records(records)
    assert set(by_split) == set(SPLITS)
    placed = [rec.record_id for recs in by_split.values() for rec in recs]
    assert sorted(placed) == sorted(r.record_id for r in records)
    assert len(placed) == len(set(placed))


def test_deterministic_across_runs():
    records = _records()
    first = split_records(records)
    second = split_records(records)
    for split in SPLITS:
        assert [r.record_id for r in first[split]] == [
            r.record_id for r in second[split]
        ]


def test_assignment_independent_of_input_order():
    records = _records()
    forward = tune_assignment(records)
    backward = tune_assignment(list(reversed(records)))
    assert forward == backward


def test_adding_a_source_does_not_reshuffle_existing_tunes():
    records = _records()
    before = tune_assignment(records)
    extra = records + [
        SplitRecord(
            source="jazzsamba",
            record_id=f"jazzsamba/{i}",
            tune_id=f"samba-{i}",
            licence="CC BY-NC-SA 4.0",
        )
        for i in range(10)
    ]
    after = tune_assignment(extra)
    for tune, split in before.items():
        assert after[tune] == split


def test_roughly_requested_proportions():
    # Many single-record tunes so record counts track the tune proportions.
    records = [
        SplitRecord(source="s", record_id=f"s/{i}", tune_id=f"t{i}")
        for i in range(3000)
    ]
    by_split = split_records(records)
    n = len(records)
    assert by_split["train"].__len__() / n == pytest.approx(0.8, abs=0.05)
    assert by_split["validation"].__len__() / n == pytest.approx(0.1, abs=0.03)
    assert by_split["test"].__len__() / n == pytest.approx(0.1, abs=0.03)


def test_custom_proportions_shift_the_cut():
    records = [
        SplitRecord(source="s", record_id=f"s/{i}", tune_id=f"t{i}")
        for i in range(3000)
    ]
    props = SplitProportions(0.6, 0.2, 0.2)
    by_split = split_records(records, proportions=props)
    assert len(by_split["train"]) / len(records) == pytest.approx(0.6, abs=0.05)


def test_seed_changes_assignment():
    records = _records()
    default = tune_assignment(records)
    other = tune_assignment(records, seed=99)
    assert default != other


def test_invalid_proportions_rejected():
    with pytest.raises(ValueError):
        SplitProportions(0.5, 0.3, 0.3)
    with pytest.raises(ValueError):
        SplitProportions(1.0, 0.0, 0.0)


def test_assign_split_returns_valid_split():
    for i in range(50):
        assert assign_split("src", f"tune-{i}") in SPLITS


def test_summarize_counts_by_source_form_key_and_licence():
    records = _records()
    summary = summarize(records)
    sources = summary["sources"]
    assert set(sources) == {"weimar", "groove", "filobass"}

    weimar = sources["weimar"]
    assert weimar["records"] == 60
    assert weimar["tunes"] == 30
    assert weimar["licence"] == "ODbL 1.0"
    # Per-split record counts sum to the total.
    assert sum(weimar["records_by_split"].values()) == 60
    assert sum(weimar["tunes_by_split"].values()) == 30
    # Form and key distributions cover every record.
    assert sum(weimar["forms"].values()) == 60
    assert sum(weimar["keys"].values()) == 60
    assert set(weimar["keys"]) == {"C", "F", "Bb"}

    groove = sources["groove"]
    assert groove["tunes"] == 12
    assert groove["licence"] == "CC BY 4.0"
    assert groove["keys"] == {"n/a": 36}

    totals = summary["totals"]
    assert totals["records"] == 60 + 36 + 20
    assert sum(totals["records_by_split"].values()) == totals["records"]
    assert sum(totals["tunes_by_split"].values()) == totals["tunes"]


def test_summarize_tunes_by_split_matches_assignment():
    records = _records()
    summary = summarize(records)
    assignment = tune_assignment(records)
    expected = {"weimar": {}, "groove": {}, "filobass": {}}
    for (source, _tune), split in assignment.items():
        expected[source][split] = expected[source].get(split, 0) + 1
    for source, counts in expected.items():
        for split, n in counts.items():
            assert summary["sources"][source]["tunes_by_split"][split] == n
