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
from accompanist.jht import load_jht  # noqa: E402
from accompanist.mma_songs import load_mma_songs  # noqa: E402
from accompanist.musicxml_charts import detect_period, parse_musicxml  # noqa: E402
from accompanist.splits import normalize_tune_title  # noqa: E402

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

# Tier-1 volumes whose every track shares one transposable form; each track's
# concrete key comes from its title. Volumes not listed (the standards and
# mixed-exercise volumes) have no single volume form, so a tier-1 track there is
# resolved only when its own title names a form (a blues or rhythm-changes
# keyword) and a key, else left unresolved rather than guessed.
TIER1_VOLUME_FORM: dict[int, str] = {
    42: "blues_major",   # Blues in All Keys
    47: "rhythm_changes",  # "I Got Rhythm" changes in all keys
    57: "blues_minor",   # Minor Blues in All Keys
}

# Volumes whose bare-chord tracks ("C7", "Bb7", ...) are a single static
# dominant-seventh vamp.
DOMINANT_WORKOUT_VOLUMES = {84}

# ---------------------------------------------------------------------------
# Upgraded (sub-bar) harmonic rhythm for the complex tier-1 forms.
# ---------------------------------------------------------------------------
# The default one-chord-per-bar forms in :mod:`accompanist.charts` are too coarse
# for the bebop blues (Vol 42 "Blues in All Keys") and the bebop rhythm changes
# (Vol 47 "'I Got Rhythm' changes in all keys", and the Vol 16 rhythm-changes
# track): those rhythm sections change harmony twice a bar in the turnaround and
# ii-V bars, so a one-chord-per-bar chart disagrees with the bass across half of
# those bars. Each upgraded form is a transposable scale-degree progression (I=0,
# bII=1, ii=2, bIII=3, III=4, IV=5, bV=6, V=7, bVI=8, VI=9, bVII=10, VII=11) in
# which a bar is either a single ``(degree, quality)`` chord or a list of chords
# that subdivide the bar evenly. They are verified against the Jazz Harmony
# Treebank (``$DATA_DIR/jht``) lead sheets cited below, and the gain is confirmed
# per track by re-measuring bass chord-tone agreement (see the tier-1 report).
# The basic forms in charts.py are unchanged, so tier 0 and the synthetic render
# pipeline are untouched; only these named tier-1 forms are re-timed.

# Bebop/jazz 12-bar blues, grounded in JHT "Bags' Groove" (F): the iii-VI in bar
# 8, the ii-V in bars 9-10 and the I-VI | ii-V turnaround in bars 11-12.
JAZZ_BLUES_FORM: tuple[object, ...] = (
    (0, "7"), (5, "7"), (0, "7"), (0, "7"),
    (5, "7"), (5, "7"), (0, "7"), [(4, "m7"), (9, "7")],
    (2, "m7"), (7, "7"), [(0, "7"), (9, "7")], [(2, "m7"), (7, "7")],
)

# Bebop 32-bar AABA rhythm changes, A section grounded in JHT "Anthropology"
# (Bb): two chords a bar through the A sections (I VI | ii V | iii VI | ii V |
# v I7 | IV bVII | iii VI | ii V); the bridge is the III-VI-II-V dominant cycle,
# one chord held two bars, as in the basic form.
_RC_A: tuple[object, ...] = (
    [(0, "maj7"), (9, "7")], [(2, "m7"), (7, "7")],
    [(4, "m7"), (9, "7")], [(2, "m7"), (7, "7")],
    [(7, "m7"), (0, "7")], [(5, "7"), (10, "7")],
    [(4, "m7"), (9, "7")], [(2, "m7"), (7, "7")],
)
_RC_BRIDGE: tuple[object, ...] = (
    (4, "7"), (4, "7"), (9, "7"), (9, "7"),
    (2, "7"), (2, "7"), (7, "7"), (7, "7"),
)
RHYTHM_CHANGES_BEBOP_FORM: tuple[object, ...] = _RC_A + _RC_A + _RC_BRIDGE + _RC_A

# Upgrade-form name -> its transposable degree spec.
UPGRADED_FORMS: dict[str, tuple[object, ...]] = {
    "jazz_blues": JAZZ_BLUES_FORM,
    "rhythm_changes_bebop": RHYTHM_CHANGES_BEBOP_FORM,
}

# Volumes whose "Blues in All Keys" tracks are the bebop/jazz blues (Vol 42),
# not a plain blues; only these get the jazz-blues upgrade.
JAZZ_BLUES_VOLUMES = {42}


def _degree_name(degree: int, quality: str, key_pc: int) -> str:
    """MMA chord name for a scale degree in a key (matching chart_bar_names)."""
    return f"{NOTE_NAMES[(degree + key_pc) % 12]}{quality}"


def upgraded_bars(spec: tuple[object, ...], key_pc: int) -> list[object]:
    """One chorus of an upgraded form in a key: a str or sub-bar list per bar."""
    bars: list[object] = []
    for entry in spec:
        if isinstance(entry, list):
            bars.append([_degree_name(d, q, key_pc) for d, q in entry])
        else:
            d, q = entry
            bars.append(_degree_name(d, q, key_pc))
    return bars


def _tier1_upgrade_name(track_chart: TrackChart, volume: int) -> str | None:
    """Which upgraded form, if any, a resolved tier-1 chart should re-time to.

    Rhythm-changes tracks (Vol 47 and the Vol 16 rhythm-changes track) take the
    bebop A-section harmonic rhythm; the Vol 42 "Blues in All Keys" bebop blues
    takes the jazz blues. A plain blues (a slow or straight blues in another
    volume) keeps the basic one-chord-per-bar form, where it already agrees.
    """
    if track_chart.status != "resolved":
        return None
    if track_chart.form == "rhythm_changes":
        return "rhythm_changes_bebop"
    if track_chart.form == "blues_major" and volume in JAZZ_BLUES_VOLUMES:
        return "jazz_blues"
    return None


def apply_tier1_upgrade(track_chart: TrackChart, volume: int) -> TrackChart:
    """Re-time a resolved tier-1 chart to its upgraded sub-bar form, in place.

    Rebuilds the chart's bars (single-key) or every key's bars (12-key cycling)
    from the upgraded degree spec, keeping the same chorus length. A chart with
    no upgrade (or unresolved, or a FiloBass measures chart) is returned
    unchanged.
    """
    name = _tier1_upgrade_name(track_chart, volume)
    chart = track_chart.chart
    if name is None or not isinstance(chart, dict):
        return track_chart
    spec = UPGRADED_FORMS[name]
    if chart.get("cycling"):
        track_chart.chart = {
            "cycling": True,
            "keys": {NOTE_NAMES[pc]: upgraded_bars(spec, pc) for pc in range(12)},
        }
    elif "bars" in chart:
        key_pc = track_chart.key_pc if track_chart.key_pc is not None else 0
        track_chart.chart = {"cycling": False, "bars": upgraded_bars(spec, key_pc)}
    else:
        return track_chart
    track_chart.bars_per_chorus = len(spec)
    track_chart.source = f"{track_chart.source}+upgraded:{name}"
    track_chart.note = (
        f"{track_chart.note}; " if track_chart.note else ""
    ) + f"harmonic rhythm upgraded to {name} (sub-bar turnaround/ii-V)"
    return track_chart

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
    # Strip a leading track index, including the tier-2 multi-part form
    # ("25.1.03 - Title", "27.02 - Title") as well as the plain "03 - Title".
    stem = re.sub(r"^\d+(?:\.\d+)*[-.\s]+", "", stem)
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


# ---------------------------------------------------------------------------
# Tier 1: charts from each track's volume form and title key.
# ---------------------------------------------------------------------------
_LEADING_KEY = re.compile(r"^\s*([A-G](?:#|b)?)(?=[\s7]|$)")
_TRAILING_KEY = re.compile(r"[-\s]([A-G](?:#|b)?)\s*$")
_BARE_DOMINANT = re.compile(r"^\s*([A-G](?:#|b)?)7\s*$")
_CYCLING_TITLE = re.compile(r"\b(?:all keys|each key|all twelve keys|twelve keys)\b", re.I)


def track_key_from_title(title: str) -> tuple[str, int] | None:
    """Key named by a tier-1 track title as ``(name, pitch_class)``, or ``None``.

    Reads a key at the front of the title (``"Bb Rhytm"``, ``"D Minor Blues"``,
    ``"C# Minor Blues"``) or at the end (``"Blues In F"``, ``"... - 03 - C"``).
    A leading bare letter is accepted here because tier-1 volume/keyword routing
    only calls this where the leading token is reliably the key.
    """
    text = (title or "").strip()
    for match in (_LEADING_KEY.match(text), _TRAILING_KEY.search(text)):
        if match is not None:
            pc = _KEY_PC.get(match.group(1))
            if pc is not None:
                return match.group(1), pc
    return None


def _title_form(tune: str) -> str | None:
    """A transposable form named by keywords in a track title, else ``None``."""
    low = tune.lower()
    if "minor blues" in low or ("blues" in low and "minor" in low):
        return "blues_minor"
    if "rhythm" in low or "rhytm" in low:
        return "rhythm_changes"
    if "blues" in low:
        return "blues_major"
    return None


def _resolved_standard_chart(base: TrackChart, form: str, cycling: bool) -> None:
    """Fill ``base`` with a resolved standard-form chart (single key or cycling)."""
    chart = STANDARD_CHARTS[form]
    base.form = form
    base.bars_per_chorus = chart.bars_per_chorus
    if cycling:
        base.status = "resolved"
        base.key = "all"
        base.note = "practice track cycles the form through all 12 keys"
        base.chart = {
            "cycling": True,
            "keys": {NOTE_NAMES[pc]: chart_bar_names(chart, pc) for pc in range(12)},
        }
        return
    name, pc = track_key_from_title(base.tune)  # caller guarantees a key
    base.status = "resolved"
    base.key = name
    base.key_pc = pc
    base.chart = {"cycling": False, "bars": chart_bar_names(chart, pc)}


# ---------------------------------------------------------------------------
# Lead-sheet matching: chart the tune-specific tracks from JHT / MMA-songs.
# ---------------------------------------------------------------------------
# The volume-form rules above resolve the blues/rhythm/vamp practice volumes, but
# the tune-specific volumes (Vol 50 "The Magic of Miles", Vol 54 "Maiden Voyage",
# Vol 88 "Millennium Blues", and the standards scattered through Vols 16/84) carry
# real tunes whose changes cannot be reconstructed from a form and a key. Those
# are charted here by matching the track's tune to a lead sheet in the Jazz
# Harmony Treebank (``$DATA_DIR/jht``, CC-BY-NC-SA-4.0) or the MMA-songs archive
# (``$DATA_DIR/mma_songs``, educational/private-research use), reusing the chart
# representation (the sub-bar harmonic-rhythm cells) rather than inventing a new
# format. A track whose tune has no lead-sheet match stays unresolved: a cycle /
# turnaround / "Dim" exercise, or an Aebersold original, is never charted on a
# guess. Nothing from either corpus is committed; the matched charts are generic
# concrete chord progressions written only under ``$DATA_DIR/aebersold/derived/``.
#
# JHT leadsheet operators (``^`` major, ``%``/``h`` half-diminished, ``o``
# diminished, ``m^`` minor-major, ``+`` augmented, ``-`` minor) and MMA's ``M``
# major are rewritten to the canonical quality spellings that
# :func:`accompanist.aebersold.chord_to_pitch_classes` and ``to_band_chord_label``
# parse; everything else (``7``, ``m7``, ``m6``, ``6``, ``sus``, extensions)
# passes through unchanged.


def leadsheet_symbol_to_canonical(label: str | None) -> str | None:
    """Rewrite a JHT / MMA leadsheet chord symbol to the canonical spelling.

    Keeps the root, drops any slash bass (it does not change the chord tones the
    gate judges), and translates the leadsheet quality operators to the forms the
    Aebersold chord parser understands. Returns ``None`` for an empty or
    rootless label.
    """
    text = (label or "").strip()
    if not text:
        return None
    root = None
    quality = ""
    for length in (2, 1):
        if text[:length] in _KEY_PC:
            root = text[:length]
            quality = text[length:]
            break
    if root is None:
        return None
    quality = quality.split("/", 1)[0].strip()
    if quality.startswith("m^") or quality.startswith("-^"):
        canon = "mmaj7"
    elif quality.startswith("^"):
        canon = "maj" + quality[1:]
    elif quality[:1] == "M" and not quality.startswith(("Maj", "Min", "M7b5")):
        canon = "maj" + quality[1:]
    elif quality[:1] in ("%", "h"):
        canon = "m7b5"
    elif quality[:1] in ("o", "\u00b0"):
        canon = "dim7" if "7" in quality else "dim"
    elif quality[:1] == "+":
        canon = "aug"
    elif quality[:1] == "-":
        canon = "m" + quality[1:]
    else:
        canon = quality
    return f"{root}{canon}"


def _even_divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _reduce_bar_cells(
    per_beat: list[str | None], beats_per_bar: int
) -> list[str] | str | None:
    """Collapse per-beat sounding chords to the minimal even sub-bar cell.

    ``per_beat`` is the chord sounding at each beat of the bar (a sustained chord
    repeats). The smallest even subdivision of the bar whose segments are each a
    single chord becomes the cell: a bar held on one chord is a single label, a
    chord that changes at the half-bar is a two-label cell, and so on. A bar with
    no chord is ``None``; a bar whose changes do not fall on an even grid falls
    back to one label per beat.
    """
    if all(v is None for v in per_beat):
        return None
    for d in _even_divisors(beats_per_bar):
        seg = beats_per_bar // d
        reps: list[str] = []
        ok = True
        for i in range(d):
            chunk = [c for c in per_beat[i * seg:(i + 1) * seg] if c is not None]
            if not chunk or any(c != chunk[0] for c in chunk):
                ok = False
                break
            reps.append(chunk[0])
        if ok:
            return reps[0] if d == 1 else reps
    first = next(v for v in per_beat if v is not None)
    return [v if v is not None else first for v in per_beat]


def leadsheet_bars_to_cells(
    onsets: list[tuple[int, float, str | None]],
    num_bars: int,
    beats_per_bar: int,
) -> list[object]:
    """Per-bar chart cells for a lead sheet's chord onsets.

    ``onsets`` is ``(bar, beat, canonical_label)`` with ``beat`` 1-indexed; a
    chord sustains until the next onset, carrying across bars. For a 4/4 tune each
    bar becomes a sub-bar cell (:func:`_reduce_bar_cells`); for any other meter
    each bar collapses to the chord on its downbeat, because the detected-bar
    alignment subdivides a bar on a four-beat grid and an odd-meter sub-bar chord
    would land off the beat.
    """
    by_bar: dict[int, dict[int, str | None]] = {}
    for bar, beat, label in onsets:
        slot = max(1, min(beats_per_bar, int(round(beat))))
        by_bar.setdefault(bar, {})[slot] = label
    cells: list[object] = []
    carry: str | None = None
    for b in range(num_bars):
        slots = by_bar.get(b, {})
        per_beat: list[str | None] = []
        for s in range(1, beats_per_bar + 1):
            if s in slots:
                carry = slots[s]
            per_beat.append(carry)
        if beats_per_bar == 4:
            cells.append(_reduce_bar_cells(per_beat, 4))
        else:
            cells.append(per_beat[0])
    return cells


def _meter_beats(meter: str) -> int:
    """Beats per bar from a ``"num/den"`` meter string, defaulting to 4."""
    if meter and "/" in meter:
        num = meter.split("/", 1)[0]
        if num.isdigit() and int(num) > 0:
            return int(num)
    return 4


def _leadsheet_entry(
    source: str, title: str, key: str, num_bars: int, cells: list[object]
) -> dict:
    return {"source": source, "title": title, "key": key,
            "bars_per_chorus": num_bars, "cells": cells}


def load_leadsheet_index(data_dir: Path) -> dict[str, dict]:
    """Normalised-tune-title -> matched lead-sheet chart, JHT preferred over MMA.

    Each value is the tune's chart as per-bar cells plus its bar count and key,
    ready to drop into a :class:`TrackChart`. MMA-songs are loaded first and JHT
    second so a tune present in both takes the hand-curated treebank chart. A
    corpus that is not present under ``data_dir`` is skipped, so the matcher
    simply resolves fewer tracks rather than failing.
    """
    index: dict[str, dict] = {}
    try:
        for song in load_mma_songs(data_dir):
            norm = normalize_tune_title(song.title)
            if not norm or song.num_bars <= 0:
                continue
            onsets = [
                (c.bar, c.beat, leadsheet_symbol_to_canonical(c.label))
                for c in song.chords
            ]
            cells = leadsheet_bars_to_cells(
                onsets, song.num_bars, _meter_beats(song.meter))
            if any(c is not None for c in cells):
                index.setdefault(norm, _leadsheet_entry(
                    "mma", song.title, song.key, song.num_bars, cells))
    except (FileNotFoundError, OSError):
        pass
    try:
        for tune in load_jht(data_dir):
            norm = normalize_tune_title(tune.title)
            if not norm or tune.num_bars <= 0:
                continue
            onsets = [
                (c.bar, c.beat, leadsheet_symbol_to_canonical(c.label))
                for c in tune.chords
            ]
            cells = leadsheet_bars_to_cells(
                onsets, tune.num_bars, _meter_beats(tune.meter))
            if any(c is not None for c in cells):
                index[norm] = _leadsheet_entry(
                    "jht", tune.title, tune.key, tune.num_bars, cells)
    except (FileNotFoundError, OSError):
        pass
    return index


def match_leadsheet_chart(base: TrackChart, index: dict[str, dict]) -> TrackChart | None:
    """Resolve an otherwise-unresolved tier-1 track from a lead-sheet match.

    Looks the track's tune up in the lead-sheet index by normalised title. On a
    match, fills ``base`` with the matched chart (sub-bar cells, bar count and
    key) and returns it; on no match returns ``None`` so the track stays
    unresolved rather than guessed.
    """
    norm = normalize_tune_title(base.tune or "")
    entry = index.get(norm) if norm else None
    if entry is None:
        return None
    base.status = "resolved"
    base.source = f"leadsheet_{entry['source']}:{entry['title']}"
    base.form = "leadsheet"
    base.key = entry["key"] or None
    base.key_pc = None
    base.bars_per_chorus = entry["bars_per_chorus"]
    base.note = (
        f"matched to {entry['source'].upper()} lead sheet {entry['title']!r} "
        f"({entry['bars_per_chorus']} bars); sub-bar harmonic rhythm from the "
        "lead sheet, not committed"
    )
    base.chart = {
        "cycling": False,
        "bars": entry["cells"],
        "leadsheet_source": entry["source"],
        "leadsheet_title": entry["title"],
    }
    return base


def build_tier1_chart(
    track: dict, data_dir: Path, leadsheet_index: dict[str, dict] | None = None
) -> TrackChart:
    """Build a tier-1 chart for one track, with upgraded harmonic rhythm.

    Resolves the chart as :func:`_build_tier1_chart_raw` does, then re-times the
    complex built forms (bebop blues for Vol 42, bebop rhythm changes for the
    rhythm-changes tracks) to their sub-bar harmonic rhythm via
    :func:`apply_tier1_upgrade`. FiloBass, dominant-vamp and plain-blues charts
    pass through unchanged. A track the form/key rules cannot resolve is matched
    to a JHT / MMA-songs lead sheet (:func:`match_leadsheet_chart`) when a
    ``leadsheet_index`` is supplied, so the tune-specific standards are charted
    from a real lead sheet rather than left out; a matched chart already carries
    the lead sheet's own harmonic rhythm, so the built-form upgrade is skipped.
    """
    raw = _build_tier1_chart_raw(track, data_dir)
    if raw.status != "resolved" and leadsheet_index:
        matched = match_leadsheet_chart(raw, leadsheet_index)
        if matched is not None:
            return matched
    return apply_tier1_upgrade(raw, track["volume"])


def _build_tier1_chart_raw(track: dict, data_dir: Path) -> TrackChart:
    """Resolve a tier-1 chart from form + key (before any harmonic-rhythm upgrade).

    A track that carries a tier-0 ``why`` tag keeps the authoritative tier-0
    chart: a FiloBass-verified track uses its hand-checked FiloBass MusicXML
    harmony, and a coverage track its standard form, so a track that sits in both
    tiers gets the same (better) chart either build writes. An untagged tier-1
    track is charted from its volume form and title key.

    For an untagged track, resolution runs in order: a bare dominant-chord title
    in a dominant-workout volume becomes a one-bar dominant vamp; a blues/rhythm
    keyword in the title plus a key gives that form in that key; otherwise the
    volume's form (vols 42, 47, 57) plus the title key, cycling through all keys
    when the title says so. A track whose form or key cannot be determined is left
    ``unresolved`` with a reason rather than charted on a guess, so the dataset
    gate drops it.
    """
    why = track.get("why", [])
    fb_id = _filobass_id(why)
    if fb_id is not None:
        return build_verified_chart(track, fb_id, data_dir)
    if any(w.startswith("coverage") for w in why):
        return build_coverage_chart(track, data_dir)

    volume = track["volume"]
    tune = _tune_from_file(track["file"])
    base = TrackChart(
        aebersold_file=track["file"],
        volume=volume,
        volume_title=track.get("volume_title", ""),
        tune=tune,
        source="volume_form",
        form=None,
        key=None,
        key_pc=None,
        tempo=_coverage_tempo(_book_ocr(data_dir, volume), tune),
        bars_per_chorus=None,
        status="unresolved",
        note="",
    )

    dom = _BARE_DOMINANT.match(tune)
    if dom is not None and volume in DOMINANT_WORKOUT_VOLUMES:
        pc = _KEY_PC.get(dom.group(1))
        if pc is not None:
            base.source = "dominant_vamp"
            base.form = "dominant_vamp"
            base.key = dom.group(1)
            base.key_pc = pc
            base.bars_per_chorus = 1
            base.status = "resolved"
            base.note = "single static dominant-seventh vamp (one-bar form)"
            base.chart = {"cycling": False, "bars": [f"{NOTE_NAMES[pc]}7"]}
            return base

    cycling = bool(_CYCLING_TITLE.search(tune))
    form = _title_form(tune) or TIER1_VOLUME_FORM.get(volume)
    if form is None:
        base.note = (
            f"vol {volume} track {tune!r}: no volume form and no blues/rhythm "
            "keyword in the title; left unresolved rather than guessed"
        )
        return base
    key = track_key_from_title(tune)
    # A concrete key in the title wins over a cycling hint: a per-key track in an
    # "all keys" volume carries "All Keys" in its name but states one key.
    if key is not None:
        cycling = False
    elif not cycling:
        base.form = form
        base.note = (
            f"form {form!r} assigned from "
            f"{'title keyword' if _title_form(tune) else f'vol {volume}'} but no "
            f"key determinable from title {tune!r}; left unresolved"
        )
        return base
    _resolved_standard_chart(base, form, cycling)
    return base


def build_all(data_dir: Path, tier: int = 0) -> list[TrackChart]:
    manifest = json.loads((data_dir / "aebersold" / "manifest.json").read_text())
    tracks = [t for t in manifest["tracks"] if tier in t.get("tiers", [])]
    leadsheet_index = load_leadsheet_index(data_dir) if tier != 0 else None
    charts: list[TrackChart] = []
    for track in tracks:
        if tier == 0:
            why = track.get("why", [])
            fb_id = _filobass_id(why)
            if fb_id is not None:
                charts.append(build_verified_chart(track, fb_id, data_dir))
            else:
                charts.append(build_coverage_chart(track, data_dir))
        else:
            charts.append(build_tier1_chart(track, data_dir, leadsheet_index))
    return charts


def _summarise(charts: list[TrackChart]) -> dict:
    by_form: dict[str, int] = {}
    by_leadsheet_source: dict[str, int] = {}
    resolved = 0
    for c in charts:
        if c.status == "resolved":
            resolved += 1
            key = c.form or "unknown"
            by_form[key] = by_form.get(key, 0) + 1
            if isinstance(c.chart, dict) and c.chart.get("leadsheet_source"):
                src = c.chart["leadsheet_source"]
                by_leadsheet_source[src] = by_leadsheet_source.get(src, 0) + 1
    return {
        "tracks": len(charts),
        "resolved": resolved,
        "unresolved": len(charts) - resolved,
        "resolved_by_form": by_form,
        "leadsheet_matches_by_source": by_leadsheet_source,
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
    parser.add_argument(
        "--tier", type=int, default=0, choices=[0, 1, 2],
        help="which manifest tier to build charts for (default 0). Tiers 1 and 2 "
             "both chart from the volume form/key rules with a JHT/MMA-songs "
             "lead-sheet fallback; tier 2 is the standards outside the tier-1 "
             "volumes whose tune has a lead sheet",
    )
    args = parser.parse_args(argv)
    if not args.data_dir:
        raise SystemExit("set DATA_DIR or pass --data-dir")
    data_dir = Path(args.data_dir)
    out = Path(args.out) if args.out else data_dir / "aebersold" / "derived" / "charts"
    out.mkdir(parents=True, exist_ok=True)

    charts = build_all(data_dir, tier=args.tier)
    for chart in charts:
        stem = f"vol{chart.volume:03d}_{Path(chart.aebersold_file).stem}"
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
        (out / f"{stem}.json").write_text(json.dumps(asdict(chart), indent=2) + "\n")

    summary = _summarise(charts)
    summary["tier"] = args.tier
    (out / f"_summary_tier{args.tier}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {len(charts)} tier-{args.tier} track charts to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
