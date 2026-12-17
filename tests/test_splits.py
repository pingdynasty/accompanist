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
    normalize_tune_title,
    record_group,
    resolve_holdout,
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


def test_normalize_tune_title_canonicalises_for_matching():
    # Case, accents, apostrophes, a leading article and a parenthetical trailer
    # all fall away; the two spellings match.
    assert normalize_tune_title("A Blossom Fell (Nat King Cole, 1955)") == "blossom fell"
    assert normalize_tune_title("Blossom Fell") == "blossom fell"
    assert normalize_tune_title("I've Got You Under My Skin") == "ive got you under my skin"
    assert normalize_tune_title("Satin Doll") == normalize_tune_title("The Satin Doll")
    assert normalize_tune_title("Me & You") == "me and you"
    assert normalize_tune_title("   ") == ""


def test_record_group_falls_back_to_source_local():
    assert record_group("weimar", "autumn leaves") == "weimar:autumn leaves"
    assert record_group("weimar", "autumn leaves", "tune:autumn leaves") == "tune:autumn leaves"


def test_empty_split_group_keeps_historical_assignment():
    # With no split_group, the split depends only on (source, tune_id), exactly
    # as before this field existed.
    for src in ("weimar", "groove"):
        for i in range(25):
            rec = SplitRecord(source=src, record_id=f"{src}/{i}", tune_id=f"t{i}")
            assert assign_split(src, f"t{i}") == assign_split(
                rec.source, rec.tune_id, split_group=rec.split_group
            )


def test_shared_split_group_keeps_a_tune_in_one_split_across_sources():
    # The same standard in three sources shares a cross-source group, so it
    # cannot straddle splits even though each source has its own tune_id.
    records = []
    for i in range(60):
        group = f"tune:standard {i}"
        for source in ("weimar", "jht", "mma_songs"):
            records.append(
                SplitRecord(
                    source=source,
                    record_id=f"{source}/{i}",
                    tune_id=f"{source}-tune-{i}",
                    split_group=group,
                )
            )
    assignment = tune_assignment(records)
    for i in range(60):
        splits = {
            assignment[(source, f"{source}-tune-{i}")]
            for source in ("weimar", "jht", "mma_songs")
        }
        assert len(splits) == 1, f"standard {i} straddles splits {splits}"


def test_summarize_counts_shared_tunes_per_source():
    records = [
        SplitRecord(
            source=source,
            record_id=f"{source}/{i}",
            tune_id=f"{source}-{i}",
            split_group=f"tune:s{i}",
        )
        for i in range(10)
        for source in ("weimar", "mma_songs")
    ]
    summary = summarize(records)
    # Each source still counts its own 10 tunes, even though the two sources
    # share every tune and so share every split.
    assert summary["sources"]["weimar"]["tunes"] == 10
    assert summary["sources"]["mma_songs"]["tunes"] == 10
    for i in range(10):
        w = assign_split("weimar", f"weimar-{i}", split_group=f"tune:s{i}")
        m = assign_split("mma_songs", f"mma_songs-{i}", split_group=f"tune:s{i}")
        assert w == m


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


# --- Forced holdout (the FiloBass-verified bass benchmark) -------------------


def _tune_records(titles, source="filobass"):
    """One record per tune, each in its own cross-source `tune:` group."""
    return [
        SplitRecord(
            source=source,
            record_id=f"{source}/{normalize_tune_title(t)}",
            tune_id=normalize_tune_title(t),
            split_group=f"tune:{normalize_tune_title(t)}",
            extra={"title": t},
        )
        for t in titles
    ]


def test_assign_split_holdout_forces_test():
    # A group in the holdout lands in test even when its hash would place it
    # in train or validation.
    group = "tune:autumn leaves"
    without = assign_split("filobass", "autumn leaves", split_group=group)
    with_holdout = assign_split(
        "filobass", "autumn leaves", split_group=group, holdout=frozenset({group})
    )
    assert with_holdout == "test"
    # The chosen tune is one that is not already in test, so the holdout is
    # what moved it (guards against a vacuous assertion).
    assert without != "test"


def test_held_out_tunes_all_land_in_test():
    titles = [f"Verified Tune {i}" for i in range(40)]
    records = _tune_records(titles)
    groups = {rec.split_group for rec in records}
    holdout = resolve_holdout(titles, groups)
    assert len(holdout) == len(titles)
    by_split = split_records(records, holdout=holdout)
    held_ids = {rec.record_id for rec in records}
    assert {rec.record_id for rec in by_split["test"]} >= held_ids
    assert not by_split["train"]
    assert not by_split["validation"]


def test_non_held_out_tunes_keep_their_hash_assignment():
    # Regression: with a holdout applied, every tune outside it keeps exactly
    # the split it had with no holdout at all.
    records = _records()
    # Hold out a handful of weimar tunes by their cross-source groups. These
    # fabricated weimar records have no split_group, so give them one here.
    held_titles = [f"held {i}" for i in range(5)]
    held = _tune_records(held_titles, source="weimar")
    combined = records + held
    groups = {rec.split_group for rec in combined if rec.split_group}
    holdout = resolve_holdout(held_titles, groups)

    baseline = tune_assignment(combined)
    with_holdout = tune_assignment(combined, holdout=holdout)

    held_tunes = {(rec.source, rec.tune_id) for rec in held}
    for tune, split in baseline.items():
        if tune in held_tunes:
            assert with_holdout[tune] == "test"
        else:
            # Byte-for-byte identical for every non-held-out tune.
            assert with_holdout[tune] == split


def test_aebersold_tune_inherits_cross_source_group_and_holdout():
    # A FiloBass-verified tune and its Aebersold counterpart share one
    # cross-source group, so they share a split; when the tune is held out,
    # both land in test.
    group = "tune:autumn leaves"
    filobass = SplitRecord(
        source="filobass",
        record_id="filobass/Autumn-Leaves",
        tune_id="Autumn-Leaves",
        split_group=group,
    )
    aebersold = SplitRecord(
        source="aebersold",
        record_id="aebersold/vol54-14",
        tune_id="autumn leaves",
        split_group=group,
    )
    records = [filobass, aebersold]

    # Without a holdout they still share a split (the cross-source mechanism).
    shared = tune_assignment(records)
    assert shared[("filobass", "Autumn-Leaves")] == shared[
        ("aebersold", "autumn leaves")
    ]

    holdout = resolve_holdout(["Autumn Leaves"], {group})
    by_split = split_records(records, holdout=holdout)
    assert {rec.record_id for rec in by_split["test"]} == {
        "filobass/Autumn-Leaves",
        "aebersold/vol54-14",
    }


def test_no_tune_in_two_splits_with_holdout():
    records = _records() + _tune_records(
        [f"standard {i}" for i in range(15)], source="jht"
    )
    groups = {rec.split_group for rec in records if rec.split_group}
    holdout = resolve_holdout([f"standard {i}" for i in range(7)], groups)
    by_split = split_records(records, holdout=holdout)
    placement: dict[tuple[str, str], str] = {}
    for split, recs in by_split.items():
        for rec in recs:
            tune = (rec.source, rec.tune_id)
            if tune in placement:
                assert placement[tune] == split, f"{tune} straddles splits"
            else:
                placement[tune] = split


def test_resolve_holdout_matches_only_tune_groups():
    # Source-local groups (Groove by drummer) are never held out, even if a
    # drummer id happened to look like a wanted title.
    groups = {"tune:autumn leaves", "groove:drummer1", "weimar:autumn leaves"}
    holdout = resolve_holdout(["Autumn Leaves"], groups)
    assert holdout == frozenset({"tune:autumn leaves"})


def test_resolve_holdout_tolerates_spelling_differences():
    # The verified list and FiloBass spell these two tunes differently; the
    # holdout must still catch the FiloBass group. "Lady Bird"/"Ladybird" and
    # "I'll Remember April"/"I ll Remember April".
    groups = {"tune:ladybird", "tune:i ll remember april", "tune:some other tune"}
    holdout = resolve_holdout(["Lady Bird", "I\u2019ll Remember April"], groups)
    assert holdout == frozenset({"tune:ladybird", "tune:i ll remember april"})


def test_resolve_holdout_ignores_absent_and_empty_titles():
    groups = {"tune:autumn leaves", "tune:oleo"}
    holdout = resolve_holdout(["Autumn Leaves", "Not In Data", "", "   "], groups)
    assert holdout == frozenset({"tune:autumn leaves"})


def test_empty_holdout_is_the_historical_assignment():
    records = _records()
    assert tune_assignment(records, holdout=frozenset()) == tune_assignment(records)


def test_summarize_counts_holdout_in_test():
    titles = [f"Bench {i}" for i in range(12)]
    records = _tune_records(titles)
    groups = {rec.split_group for rec in records}
    holdout = resolve_holdout(titles, groups)
    summary = summarize(records, holdout=holdout)
    filobass = summary["sources"]["filobass"]
    assert filobass["tunes_by_split"]["test"] == 12
    assert filobass["tunes_by_split"]["train"] == 0
    assert filobass["tunes_by_split"]["validation"] == 0

