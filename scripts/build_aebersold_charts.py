"""Build symbolic chord charts for the Aebersold tier-0 tunes (manual, offline).

This constructs one chord chart per tier-0 Aebersold track from the track's
*form* and *key* and writes it under ``$DATA_DIR/aebersold/derived/charts/``.
Tier 0 is the 48 tracks the manifest marks with ``tier 0``: the 38 tracks
verified against FiloBass (``why: filobass:<id>``) and the 10 coverage tracks
(``why: coverage:<kind>``).

Chart source
------------
- Verified tracks take their harmony from FiloBass's own MusicXML transcription
  (``$DATA_DIR/filobass/musicxml_no_repeats/<id>.xml``), parsed by
  :mod:`accompanist.musicxml_charts`. The stored chart is the full per-measure
  chord progression plus a detected form period (bars per chorus) as a hint;
  reducing it to one aligned chorus is the audio/alignment slice (issue45,
  blocked on issue44) and is not done here.
- Coverage tracks take a standard transposable form from
  :mod:`accompanist.charts` (the volume decides which) transposed to the track's
  key, read from the track title or the volume book OCR.

A track whose form or key cannot be determined is written with
``status: "unresolved"`` and a reason, never a guessed chart.

LICENCE: the Aebersold recordings are private research only, all rights
reserved. This script reads them and FiloBass but writes only under
``$DATA_DIR/aebersold/derived/`` and never commits anything. It needs the
datasets present, so it is run manually, never in a gate; its chart-construction
helpers are unit-tested on synthetic fixtures so the gate needs no data.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.charts import (  # noqa: E402
    NOTE_NAMES,
    STANDARD_CHARTS,
    chart_bar_names,
)
from accompanist.musicxml_charts import detect_period, parse_musicxml  # noqa: E402

# Coverage "why" tag -> standard transposable form. Tags with no standard
# single-key form (a ballad or bossa is a feel, not a reusable progression) map
# to None and are recorded unresolved rather than guessed.
COVERAGE_FORM: dict[str, str | None] = {
    "coverage:blues": "blues_major",
    "coverage:minor blues": "blues_minor",
    "coverage:ii-V": "ii_V_I",
    "coverage:ii-V/cycles": "circle_of_fifths",
    "coverage:rhythm changes": "rhythm_changes",
    "coverage:modal": "modal_vamp",
    "coverage:ballad": None,
    "coverage:bossa": None,
}

# Forms whose play-along cycles through all 12 keys rather than sitting in one.
CYCLING_FORMS = {"ii_V_I", "circle_of_fifths"}

# Pitch class of each key name the title parser may produce.
_KEY_PC = {name: pc for pc, name in enumerate(NOTE_NAMES)}
_KEY_PC.update({"C#": 1, "D#": 3, "F#": 6, "G#": 8, "A#": 10})


def _coverage_tag(why: list[str]) -> str:
    """The coverage kind of a why list, dropping any parenthetical aside."""
    for tag in why:
        if tag.startswith("coverage"):
            return tag.split("(")[0].strip()
    return ""


def key_pc_from_title(title: str) -> tuple[str, int] | None:
    """Key named in a track title as ``(name, pitch_class)``, or ``None``.

    Aebersold titles put the key either first with an accidental ("Bb Rhythm",
    "C# Minor Blues") or last ("Blues In F", "Blues in All Keys - 03 - C"). A
    bare leading letter is left alone so a tune title such as "C Jam Blues" is
    not misread as a key.
    """
    text = (title or "").strip()
    match = re.match(r"([A-G](?:#|b))(?=\s|$)", text)
    if match is None:
        match = re.search(r"[-\s]([A-G](?:#|b)?)\s*$", text)
    if match is None:
        return None
    name = match.group(1)
    pc = _KEY_PC.get(name)
    if pc is None:
        return None
    return name, pc


@dataclass
class TrackChart:
    aebersold_file: str
    volume: int
    volume_title: str
    tune: str
    source: str
    form: str | None
    key: str | None
    key_pc: int | None
    tempo: float | None
    bars_per_chorus: int | None
    status: str
    note: str
    chart: object = None


def _book_ocr(data_dir: Path, volume: int) -> str:
    path = data_dir / "aebersold" / f"vol_{volume:03d}" / "book_ocr.txt"
    return path.read_text(errors="replace") if path.is_file() else ""


def _tune_from_file(file: str) -> str:
    stem = Path(file).stem
    stem = re.sub(r"^\d+[-.\s]+", "", stem)
    return stem.replace("_", " ").strip()


def _coverage_tempo(ocr: str, tune: str) -> float | None:
    """Best-effort tempo from a book OCR line near the tune, else ``None``."""
    if not ocr:
        return None
    for line in ocr.splitlines():
        if tune.split()[0].lower() in line.lower():
            m = re.search(r"[=\-]\s?(\d{2,3})\b", line)
            if m:
                bpm = int(m.group(1))
                if 40 <= bpm <= 320:
                    return float(bpm)
    return None


def build_coverage_chart(track: dict, data_dir: Path) -> TrackChart:
    volume = track["volume"]
    tune = _tune_from_file(track["file"])
    tag = _coverage_tag(track["why"])
    form = COVERAGE_FORM.get(tag)
    base = TrackChart(
        aebersold_file=track["file"],
        volume=volume,
        volume_title=track.get("volume_title", ""),
        tune=tune,
        source="volume_form",
        form=form,
        key=None,
        key_pc=None,
        tempo=None,
        bars_per_chorus=None,
        status="unresolved",
        note="",
    )
    if form is None:
        base.note = (
            f"{tag!r} has no standard transposable form (tune-specific changes); "
            "left to the audio/alignment slice of issue45"
        )
        return base

    ocr = _book_ocr(data_dir, volume)
    base.tempo = _coverage_tempo(ocr, tune)
    cycling = form in CYCLING_FORMS
    chart = STANDARD_CHARTS[form]
    base.bars_per_chorus = chart.bars_per_chorus

    if cycling:
        base.status = "resolved"
        base.key = "all"
        base.note = "practice track cycles the form through all 12 keys"
        base.chart = {
            "cycling": True,
            "keys": {NOTE_NAMES[pc]: chart_bar_names(chart, pc) for pc in range(12)},
        }
        return base

    key = key_pc_from_title(tune)
    if key is None:
        # Form is known but the concrete key is not determinable without the
        # audio or a lead sheet (for example "Maiden Voyage"). Leave it
        # unresolved per task, but still provide the transposable form in all 12
        # keys so the audio/alignment slice can drop in the right one.
        base.note = (
            f"form {form!r} assigned but concrete key not determinable from title "
            f"{tune!r}; key pending the audio/alignment slice of issue45"
        )
        base.chart = {
            "cycling": False,
            "key_undetermined": True,
            "keys": {NOTE_NAMES[pc]: chart_bar_names(chart, pc) for pc in range(12)},
        }
        if tag == "coverage:modal":
            base.note += "; tune cycles several dorian centres, reduced to the two-chord vamp"
        return base
    name, pc = key
    base.status = "resolved"
    base.key = name
    base.key_pc = pc
    base.chart = {"cycling": False, "bars": chart_bar_names(chart, pc)}
    if tag == "coverage:modal":
        base.note = (
            "generic two-chord dorian vamp per task scope; the tune actually "
            "cycles several dorian centres"
        )
    return base


def build_verified_chart(track: dict, filobass_id: str, data_dir: Path) -> TrackChart:
    tune = _tune_from_file(track["file"])
    base = TrackChart(
        aebersold_file=track["file"],
        volume=track["volume"],
        volume_title=track.get("volume_title", ""),
        tune=tune,
        source="filobass_musicxml",
        form="filobass",
        key=None,
        key_pc=None,
        tempo=None,
        bars_per_chorus=None,
        status="unresolved",
        note="",
    )
    xml_path = data_dir / "filobass" / "musicxml_no_repeats" / f"{filobass_id}.xml"
    if not xml_path.is_file():
        xml_path = data_dir / "filobass" / "musicxml" / f"{filobass_id}.xml"
    if not xml_path.is_file():
        base.note = f"no FiloBass MusicXML for id {filobass_id}"
        return base

    score = parse_musicxml(xml_path)
    if not any(score.measures):
        base.note = f"FiloBass MusicXML id {filobass_id} has no harmony annotations"
        return base

    period, confidence = detect_period(score.measures)
    base.status = "resolved"
    base.key = score.key_name
    base.key_pc = _KEY_PC.get(score.key_name) if score.key_name else None
    base.tempo = score.tempo
    base.bars_per_chorus = period
    base.note = (
        f"full FiloBass chord annotation ({score.n_measures} measures); detected "
        f"form period {period} bars at confidence {confidence}; one-chorus "
        "reduction and bar alignment deferred to issue45 (blocked on issue44)"
    )
    base.chart = {
        "filobass_id": filobass_id,
        "key_fifths": score.key_fifths,
        "key_mode": score.key_mode,
        "n_measures": score.n_measures,
        "period_confidence": confidence,
        "measures": [[c.symbol for c in m] for m in score.measures],
    }
    return base


def _filobass_id(why: list[str]) -> str | None:
    for tag in why:
        if tag.startswith("filobass:"):
            return tag.split(":", 1)[1]
    return None


def build_all(data_dir: Path) -> list[TrackChart]:
    manifest = json.loads((data_dir / "aebersold" / "manifest.json").read_text())
    tier0 = [t for t in manifest["tracks"] if 0 in t.get("tiers", [])]
    charts: list[TrackChart] = []
    for track in tier0:
        why = track.get("why", [])
        fb_id = _filobass_id(why)
        if fb_id is not None:
            charts.append(build_verified_chart(track, fb_id, data_dir))
        else:
            charts.append(build_coverage_chart(track, data_dir))
    return charts


def _summarise(charts: list[TrackChart]) -> dict:
    by_form: dict[str, int] = {}
    resolved = 0
    for c in charts:
        if c.status == "resolved":
            resolved += 1
            key = c.form or "unknown"
            by_form[key] = by_form.get(key, 0) + 1
    return {
        "tier0_tracks": len(charts),
        "resolved": resolved,
        "unresolved": len(charts) - resolved,
        "resolved_by_form": by_form,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("DATA_DIR"),
        help="dataset root holding aebersold/ and filobass/ (default: $DATA_DIR)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output dir (default: <data-dir>/aebersold/derived/charts)",
    )
    args = parser.parse_args(argv)
    if not args.data_dir:
        raise SystemExit("set DATA_DIR or pass --data-dir")
    data_dir = Path(args.data_dir)
    out = Path(args.out) if args.out else data_dir / "aebersold" / "derived" / "charts"
    out.mkdir(parents=True, exist_ok=True)

    charts = build_all(data_dir)
    for chart in charts:
        stem = f"vol{chart.volume:03d}_{Path(chart.aebersold_file).stem}"
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
        (out / f"{stem}.json").write_text(json.dumps(asdict(chart), indent=2) + "\n")

    summary = _summarise(charts)
    (out / "_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {len(charts)} track charts to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
