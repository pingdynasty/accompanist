#!/usr/bin/env python
"""Build train/validation/test splits by tune and a data report (DEL1).

One command reads every data source whose data is present (through the existing
loaders), reduces each to :class:`accompanist.splits.SplitRecord` records,
assigns a deterministic split by tune (no tune in two splits), writes the split
index under ``$RUNS_DIR`` (never committed) and a human-readable data report in
Markdown.

Each source names its split-by-tune unit:

* **Weimar (WJazzD)** -- grouped by solo *title*, so every take of the same tune
  shares a split. Reports the solo's musical key and its composition form
  (``Blues`` and the like).
* **Groove MIDI** -- drum performances have no tune, so they are grouped by
  *drummer*: a drummer never appears in two splits. Keys do not apply to drums
  (reported as ``n/a``); the style label stands in for form.
* **FiloBass** -- grouped by *track* (one bassline per jazz standard).
* **Jazz Harmony Treebank** and the **MMA Songs archive** -- chord charts of
  jazz standards, grouped by tune title.

The chart/performance sources that name a real tune (Weimar, FiloBass, the Jazz
Harmony Treebank, the MMA Songs archive) share one cross-source grouping key per
tune (``normalize_tune_title``), so a standard that appears in several of them
lands in a single split and does not leak across the train/validation/test
boundary. Groove stays source-local (by drummer).

Sources that are not yet present are skipped with a note, and new loaders slot
in by adding a :data:`SOURCES` entry; the split logic and report need no
reshaping.

A forced holdout (``--holdout``, default ``$DATA_DIR/aebersold/filobass_verified.json``
when present) pins a named set of tunes -- the FiloBass-verified bass-transcription
benchmark -- to the test split, so they never leak into train or validation. Only
the tune titles are read from that file; it is never committed.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from accompanist.filobass import find_filobass_root, load_filobass
from accompanist.groove import find_info_csv, load_groove
from accompanist.jht import find_jht_root, load_jht
from accompanist.mma_songs import find_mma_songs_root, load_mma_songs
from accompanist.splits import (
    DEFAULT_SEED,
    SPLITS,
    SplitProportions,
    SplitRecord,
    normalize_tune_title,
    resolve_holdout,
    split_records,
    summarize,
    tune_assignment,
)
from accompanist.weimar import load_solos

_UNKNOWN = "unknown"


def _tune_group(title: str) -> str:
    """Cross-source split group for a named tune, or ``""`` when the title is empty."""
    norm = normalize_tune_title(title)
    return f"tune:{norm}" if norm else ""


def _read_licence(license_path: Path) -> str:
    """The licence name recorded in a dataset's ``LICENSE.txt``.

    The download scripts write a ``Licence:`` line; return its text, falling back
    to an ``SPDX:`` identifier, then to ``"unknown"`` when neither is present.
    """
    if not license_path.is_file():
        return _UNKNOWN
    spdx = ""
    for line in license_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("licence:"):
            return stripped.split(":", 1)[1].strip()
        if stripped.lower().startswith("license:"):
            return stripped.split(":", 1)[1].strip()
        if not spdx and stripped.upper().startswith("SPDX:"):
            spdx = stripped.split(":", 1)[1].strip().split()[0]
    return spdx or _UNKNOWN


def _load_holdout_titles(path: Path) -> list[str]:
    """Tune titles to hold out of train/validation, read from a JSON file.

    Accepts the operator's ``filobass_verified.json`` (a list of objects, each
    with a ``tune`` title and a ``status``; only ``"verified"`` entries are
    used) or a plain JSON list of tune-title strings. Reads only tune
    identities, never any audio-derived per-track fields, so nothing
    Aebersold-derived is copied out of the file. The file itself stays under
    ``$DATA_DIR`` (or wherever the operator keeps it) and is never committed.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    titles: list[str] = []
    for entry in data:
        if isinstance(entry, str):
            titles.append(entry)
            continue
        if entry.get("status", "verified") != "verified":
            continue
        tune = entry.get("tune")
        if tune:
            titles.append(tune)
    return titles


@dataclass(frozen=True)
class SourceSpec:
    """A data source: how to locate it and turn its loader into split records."""

    name: str
    locate: Callable[[Path], Path]
    records: Callable[[Path, str], Iterator[SplitRecord]]

    def data_root(self, data_dir: Path) -> Path:
        return data_dir / self.name


def _weimar_records(root: Path, licence: str) -> Iterator[SplitRecord]:
    db_path = root / "wjazzd.db"
    for solo in load_solos(db_path):
        title = solo.title.strip()
        # Group takes of the same tune together regardless of title casing.
        tune_id = title.casefold() or f"melid-{solo.melid}"
        yield SplitRecord(
            source="weimar",
            record_id=f"weimar/{solo.melid}",
            tune_id=tune_id,
            key=solo.key or _UNKNOWN,
            form=solo.template or _UNKNOWN,
            licence=licence,
            split_group=_tune_group(title),
            extra={"performer": solo.performer, "title": title},
        )


def _groove_records(root: Path, licence: str) -> Iterator[SplitRecord]:
    for perf in load_groove(root):
        drummer = perf.id.split("/", 1)[0]
        yield SplitRecord(
            source="groove",
            record_id=f"groove/{perf.id}",
            tune_id=drummer,
            key="n/a",
            form=perf.style or _UNKNOWN,
            licence=licence,
            extra={"drummer": drummer, "genre": perf.genre},
        )


def _filobass_records(root: Path, licence: str) -> Iterator[SplitRecord]:
    for track in load_filobass(root):
        yield SplitRecord(
            source="filobass",
            record_id=f"filobass/{track.name}",
            tune_id=track.name,
            key=_UNKNOWN,
            form=_UNKNOWN,
            licence=licence,
            split_group=_tune_group(track.title),
            extra={"bassist": track.bassist, "title": track.title},
        )


def _jht_records(root: Path, licence: str) -> Iterator[SplitRecord]:
    for tune in load_jht(root):
        title = tune.title.strip()
        yield SplitRecord(
            source="jht",
            record_id=f"jht/{title.casefold()}",
            tune_id=title.casefold() or _UNKNOWN,
            key=tune.key or _UNKNOWN,
            form=_UNKNOWN,
            licence=licence,
            split_group=_tune_group(title),
            extra={"meter": tune.meter, "title": title},
        )


def _mma_songs_records(root: Path, licence: str) -> Iterator[SplitRecord]:
    for song in load_mma_songs(root):
        title = song.title.strip()
        yield SplitRecord(
            source="mma_songs",
            record_id=f"mma_songs/{song.source_file}",
            tune_id=title.casefold() or song.source_file,
            key=song.key or _UNKNOWN,
            form=_UNKNOWN,
            licence=licence,
            split_group=_tune_group(title),
            extra={"meter": song.meter, "title": title, "file": song.source_file},
        )


def _locate_weimar(data_dir: Path) -> Path:
    root = data_dir / "wjazzd"
    if not (root / "wjazzd.db").is_file():
        raise FileNotFoundError(f"no wjazzd.db under {root}")
    return root


def _locate_groove(data_dir: Path) -> Path:
    root = data_dir / "groove"
    find_info_csv(root)  # raises FileNotFoundError when absent
    return root


def _locate_filobass(data_dir: Path) -> Path:
    return find_filobass_root(data_dir / "filobass")


def _locate_jht(data_dir: Path) -> Path:
    return find_jht_root(data_dir / "jht")


def _locate_mma_songs(data_dir: Path) -> Path:
    return find_mma_songs_root(data_dir / "mma_songs")


# Append a SourceSpec to add a loader; nothing else changes.
SOURCES: list[SourceSpec] = [
    SourceSpec("weimar", _locate_weimar, _weimar_records),
    SourceSpec("groove", _locate_groove, _groove_records),
    SourceSpec("filobass", _locate_filobass, _filobass_records),
    SourceSpec("jht", _locate_jht, _jht_records),
    SourceSpec("mma_songs", _locate_mma_songs, _mma_songs_records),
]


def collect_records(data_dir: Path) -> tuple[list[SplitRecord], list[str]]:
    """Load records from every present source; return records and skip notes."""
    records: list[SplitRecord] = []
    skipped: list[str] = []
    for spec in SOURCES:
        root = spec.data_root(data_dir)
        try:
            located = spec.locate(data_dir)
        except FileNotFoundError:
            skipped.append(f"{spec.name}: not present under {root}")
            continue
        licence = _read_licence(located / "LICENSE.txt")
        if licence == _UNKNOWN:
            licence = _read_licence(data_dir / spec.name / "LICENSE.txt")
        count = 0
        for rec in spec.records(located, licence):
            records.append(rec)
            count += 1
        skipped.append(f"{spec.name}: loaded {count} records (licence: {licence})")
    return records, skipped


def _split_index(
    records: list[SplitRecord],
    seed: int,
    proportions: SplitProportions,
    holdout: frozenset[str] = frozenset(),
) -> dict:
    by_split = split_records(
        records, seed=seed, proportions=proportions, holdout=holdout
    )
    assignment = tune_assignment(
        records, seed=seed, proportions=proportions, holdout=holdout
    )
    tunes: dict[str, list[dict[str, str]]] = {name: [] for name in SPLITS}
    for (source, tune_id), split in sorted(assignment.items()):
        tunes[split].append({"source": source, "tune_id": tune_id})
    return {
        "seed": seed,
        "proportions": {
            "train": proportions.train,
            "validation": proportions.validation,
            "test": proportions.test,
        },
        "holdout_groups": sorted(holdout),
        "records": {
            name: [rec.record_id for rec in by_split[name]] for name in SPLITS
        },
        "tunes": tunes,
    }


def _render_report(
    summary: dict, notes: list[str], seed: int, holdout: frozenset[str] = frozenset()
) -> str:
    totals = summary["totals"]
    lines: list[str] = []
    lines.append("# DEL1 data report: splits by tune")
    lines.append("")
    lines.append(
        "Train/validation/test splits built by tune across the loaded data "
        "sources, with no tune in two splits. The split is a stable hash of "
        f"`(seed, group)` (seed `{seed}`), where the group is a cross-source "
        "normalised tune title for the chart/performance sources and "
        "`source:tune_id` for Groove. Re-running reproduces it, a standard shared "
        "by several sources stays in one split, and adding a source never "
        "reshuffles the tunes already placed."
    )
    lines.append("")
    if holdout:
        lines.append(
            f"A forced holdout pins {len(holdout)} tune group(s) to the test "
            "split regardless of their hash, so a fixed benchmark never leaks "
            "into train or validation. Held-out groups: "
            + ", ".join(f"`{g}`" for g in sorted(holdout))
            + "."
        )
    else:
        lines.append("No forced holdout was applied (empty holdout set).")
    lines.append("")

    lines.append("## Totals")
    lines.append("")
    lines.append("| | train | validation | test | total |")
    lines.append("|---|---:|---:|---:|---:|")
    rbs = totals["records_by_split"]
    tbs = totals["tunes_by_split"]
    lines.append(
        f"| records | {rbs['train']} | {rbs['validation']} | {rbs['test']} "
        f"| {totals['records']} |"
    )
    lines.append(
        f"| tunes/groups | {tbs['train']} | {tbs['validation']} | {tbs['test']} "
        f"| {totals['tunes']} |"
    )
    lines.append("")

    lines.append("## Per source")
    lines.append("")
    grouping = {
        "weimar": "tune title (shared across chart sources)",
        "groove": "drummer (drums have no tune)",
        "filobass": "tune title (shared across chart sources)",
        "jht": "tune title (shared across chart sources)",
        "mma_songs": "tune title (shared across chart sources)",
    }
    for name, src in summary["sources"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- Licence: {src['licence']}")
        lines.append(f"- Split-by-tune unit: {grouping.get(name, 'tune')}")
        lines.append(
            f"- Records: {src['records']} across {src['tunes']} tunes/groups"
        )
        rbs = src["records_by_split"]
        tbs = src["tunes_by_split"]
        lines.append(
            f"- Records per split: train {rbs['train']}, "
            f"validation {rbs['validation']}, test {rbs['test']}"
        )
        lines.append(
            f"- Tunes/groups per split: train {tbs['train']}, "
            f"validation {tbs['validation']}, test {tbs['test']}"
        )
        lines.append("")
        lines.append("Form (records):")
        lines.append("")
        for form, n in src["forms"].items():
            lines.append(f"- {form}: {n}")
        lines.append("")
        lines.append("Key (records):")
        lines.append("")
        for key, n in src["keys"].items():
            lines.append(f"- {key}: {n}")
        lines.append("")

    lines.append("## Source load notes")
    lines.append("")
    for note in notes:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("DATA_DIR", "")),
        help="dataset root (default $DATA_DIR)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="where to write the split index (default $RUNS_DIR/splits)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="path for the Markdown data report (default: alongside the index)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--validation", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument(
        "--holdout",
        type=Path,
        default=None,
        help=(
            "JSON file naming tunes to force into the test split (the "
            "FiloBass-verified bass benchmark). Default: "
            "$DATA_DIR/aebersold/filobass_verified.json if present. Only tune "
            "titles are read; the file is never committed."
        ),
    )
    args = parser.parse_args(argv)

    if not args.data_dir or not args.data_dir.is_dir():
        parser.error(f"data dir not found: {args.data_dir!r} (set $DATA_DIR)")

    proportions = SplitProportions(args.train, args.validation, args.test)
    out_dir = args.out_dir or Path(os.environ.get("RUNS_DIR", ".")) / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    records, notes = collect_records(args.data_dir)
    if not records:
        parser.error("no records loaded from any source; nothing to split")

    holdout_path = args.holdout
    if holdout_path is None:
        default_holdout = args.data_dir / "aebersold" / "filobass_verified.json"
        if default_holdout.is_file():
            holdout_path = default_holdout
    holdout: frozenset[str] = frozenset()
    if holdout_path is not None:
        if not holdout_path.is_file():
            parser.error(f"holdout file not found: {holdout_path}")
        titles = _load_holdout_titles(holdout_path)
        groups = {rec.split_group for rec in records if rec.split_group}
        holdout = resolve_holdout(titles, groups)
        notes.append(
            f"holdout: {len(holdout)} tune group(s) forced to test from "
            f"{len(titles)} verified tune title(s) ({holdout_path})"
        )
    else:
        notes.append("holdout: none (no verified-tunes file given or found)")

    index = _split_index(records, args.seed, proportions, holdout)
    index_path = out_dir / "split-index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    summary = summarize(
        records, seed=args.seed, proportions=proportions, holdout=holdout
    )
    summary_path = out_dir / "split-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    report = _render_report(summary, notes, args.seed, holdout)
    report_path = args.report or (out_dir / "del1-data-report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    print(f"split index: {index_path}")
    print(f"split summary: {summary_path}")
    print(f"data report: {report_path}")
    for note in notes:
        print(f"  {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
