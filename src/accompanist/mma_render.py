"""Render standard charts to backing-track MIDI with MMA and extract their parts.

This module bridges :mod:`accompanist.charts` (offline chart definitions) and
:mod:`accompanist.tokenizer` (the common note/token format). Rendering, the only
part that launches the MMA subprocess, is kept in :func:`render_chart` and
isolated from charting and extraction so the rest runs offline: part extraction
and :func:`tokenize_midi` work on an already-rendered MIDI file and are what the
tests exercise on committed fixtures.

MMA renders a multi-instrument backing (drums, chord comping, bass). There are
two ways to read it back:

- :func:`extract_part` pulls one named MMA part into a single-part MIDI file (the
  PH3 M1 duet-pair path: a performer solo paired against the bass).
- :func:`extract_parts` pulls the whole band at once into separate per-part note
  streams -- bass, comping piano and drums -- for the DEL5 stage (a) multi-part
  pretrain. Drums are kept as their percussion notes. This is a note
  representation only: mapping the parts onto the multi-part token layout belongs
  to the tokenizer M2 extension and the dataset builder, not here.

Randomised render sets (:func:`accompanist.charts.make_render_set`) draw a groove
and MMA humanise amounts (``RTime``/``RVolume``/``RSkip``) per unit so a set
spans many grooves and feels; :func:`render_multipart_set` renders such a set and
writes the per-part streams.

On-disk output layout
---------------------
:func:`render_backing_set` (single part) and :func:`render_multipart_set`
(multi-part) write, under an output directory (which must sit in ``$RUNS_DIR`` or
``$DATA_DIR`` and is never committed)::

    <out>/
      meta.json          run-level metadata (below)
      units.jsonl        one JSON record per rendered unit (below)
      midi/<unit>.mid            the full MMA backing track
      part/<unit>.<part>.mid     each extracted part

``<unit>`` is ``<chart>_<key>_<tempo>bpm`` (see :func:`accompanist.charts.unit_id`).

For the single-part format, ``meta.json`` holds::

    {"format": "accompanist-backing-v1",
     "groove": "Swing", "part": "Bass", "choruses": 2,
     "charts": {"blues_major": 12, "ii_V_I": 4, "circle_of_fifths": 8},
     "keys": ["C", "Db", ...], "tempos": [120, 160],
     "num_units": 72,
     "tokenizer_config": { ... TokenizerConfig fields ... }}

and each ``units.jsonl`` record holds ``id``, ``chart``, ``key``, ``key_pc``,
``tempo``, ``groove``, ``choruses``, ``bars_per_chorus``, ``total_bars``,
``part``, ``num_notes``, ``num_tokens``, ``midi``, ``part_midi`` and
``token_ids`` (ids over the tokenizer vocabulary fixed by ``tokenizer_config``).
The duet-pair builder reads this file, pairs each unit with a solo, tags it
synthetic and splits it by chart.

For the multi-part format (:func:`render_multipart_set`), ``meta.json`` records
``"format": "accompanist-multipart-v1"``, the ``parts`` extracted, the groove
pool and the per-unit humanise randomisation, and each ``units.jsonl`` record
carries the groove and humanise amounts actually used plus, per part, the note
count and per-part MIDI path. It carries no token ids: the multi-part token
layout is the tokenizer/dataset-builder's job, downstream of this module.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import mido

from .charts import (
    NOTE_NAMES,
    STANDARD_CHARTS,
    BackingSpec,
    chart_to_mma,
    unit_id,
)
from .tokenizer import Note, Token, Tokenizer, TokenizerConfig

__all__ = [
    "MMA_BIN",
    "DEFAULT_PART",
    "DEFAULT_PART_TRACKS",
    "OUTPUT_FORMAT",
    "MULTIPART_FORMAT",
    "render_chart",
    "extract_part",
    "extract_parts",
    "tokenize_midi",
    "render_backing_set",
    "render_multipart_set",
]

MMA_BIN = "mma"
DEFAULT_PART = "Bass"
OUTPUT_FORMAT = "accompanist-backing-v1"
MULTIPART_FORMAT = "accompanist-multipart-v1"

# The band parts :func:`extract_parts` pulls from a rendered backing, each mapped
# to the MMA track-name prefixes that belong to it (case-insensitive). MMA names
# tracks by role, not instrument, so the comping "piano" part is the chord-family
# tracks (``Chord``, ``Chord-Piano``, ``Chord-Guitar``, ``Arpeggio``,
# ``Plectrum``, ``Scale``) whatever voice the groove assigns them; the bass part
# is the bass/walking-bass tracks; drums are MMA's ``Drum`` track, kept as
# percussion notes. A source track is assigned to the first part it matches, so
# the prefix sets must not overlap.
DEFAULT_PART_TRACKS: dict[str, tuple[str, ...]] = {
    "bass": ("bass", "walk"),
    "piano": ("chord", "arpeggio", "plectrum", "scale"),
    "drums": ("drum",),
}


def _track_has_notes(track: mido.MidiTrack) -> bool:
    return any(msg.type == "note_on" and msg.velocity > 0 for msg in track)


def render_chart(
    mma_text: str,
    out_midi: str | Path,
    *,
    mma_bin: str = MMA_BIN,
    timeout: float = 120.0,
) -> Path:
    """Render MMA input text to a MIDI file by invoking MMA.

    Writes ``mma_text`` to a ``.mma`` file beside ``out_midi`` and runs MMA with
    ``-f`` to produce ``out_midi``. This is the only function that launches a
    subprocess and is never called from a test or a gate.
    """
    out_midi = Path(out_midi)
    out_midi.parent.mkdir(parents=True, exist_ok=True)
    mma_file = out_midi.with_suffix(".mma")
    mma_file.write_text(mma_text)
    result = subprocess.run(
        [mma_bin, "-f", str(out_midi), str(mma_file)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0 or not out_midi.is_file():
        raise RuntimeError(
            f"MMA failed (exit {result.returncode}) for {mma_file}:\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return out_midi


def extract_part(
    midi_path: str | Path,
    out_path: str | Path,
    *,
    part: str = DEFAULT_PART,
) -> int:
    """Write the named MMA part's tracks from a backing MIDI to ``out_path``.

    Tracks are matched by name (case-insensitive prefix) and must carry notes,
    so the file-name/tempo track is skipped. Returns the number of tracks kept;
    zero means the part was not found.
    """
    source = mido.MidiFile(str(midi_path))
    out = mido.MidiFile(ticks_per_beat=source.ticks_per_beat)
    prefix = part.lower()
    kept = 0
    for track in source.tracks:
        if (track.name or "").lower().startswith(prefix) and _track_has_notes(track):
            out.tracks.append(track)
            kept += 1
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(str(out_path))
    return kept


def _assign_tracks_to_parts(
    source: mido.MidiFile,
    parts: dict[str, tuple[str, ...]],
) -> dict[str, list[mido.MidiTrack]]:
    """Group a backing's note-bearing tracks by part.

    A track is assigned to the first part whose prefix set its (lower-cased)
    name starts with; the file-name/tempo track and any unmatched track are
    skipped. Returns a list of tracks per requested part (empty if none matched).
    """
    assigned: dict[str, list[mido.MidiTrack]] = {part: [] for part in parts}
    for track in source.tracks:
        if not _track_has_notes(track):
            continue
        name = (track.name or "").lower()
        for part, prefixes in parts.items():
            if name.startswith(prefixes):
                assigned[part].append(track)
                break
    return assigned


def _notes_from_tracks(tracks: list[mido.MidiTrack], ppq: int) -> list[Note]:
    """Parse notes (in beats) from MIDI tracks.

    Mirrors the per-track read path of :meth:`Tokenizer.read_midi` -- which has
    no public per-track entry point -- so a part's notes match what the tokenizer
    would read from the same tracks: a retriggered pitch closes the prior note,
    and a note without a note_off is dropped. Notes are merged across the part's
    tracks and sorted by onset then pitch. Drum tracks come through as their
    percussion note numbers, unchanged.
    """
    notes: list[Note] = []
    for track in tracks:
        abs_tick = 0
        sounding: dict[tuple[int, int], tuple[int, int]] = {}
        for msg in track:
            abs_tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                key = (msg.channel, msg.note)
                prior = sounding.pop(key, None)
                if prior is not None:
                    start_tick, vel = prior
                    notes.append(
                        Note(
                            pitch=msg.note,
                            velocity=vel,
                            start=start_tick / ppq,
                            end=max(abs_tick, start_tick + 1) / ppq,
                        )
                    )
                sounding[key] = (abs_tick, msg.velocity)
            elif msg.type == "note_off" or (
                msg.type == "note_on" and msg.velocity == 0
            ):
                key = (msg.channel, msg.note)
                prior = sounding.pop(key, None)
                if prior is not None:
                    start_tick, vel = prior
                    notes.append(
                        Note(
                            pitch=msg.note,
                            velocity=vel,
                            start=start_tick / ppq,
                            end=max(abs_tick, start_tick + 1) / ppq,
                        )
                    )
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def extract_parts(
    midi_path: str | Path,
    *,
    parts: dict[str, tuple[str, ...]] = DEFAULT_PART_TRACKS,
) -> dict[str, list[Note]]:
    """Pull every band part from a backing MIDI into separate note streams.

    Returns one entry per requested part (default bass, comping piano, drums;
    see :data:`DEFAULT_PART_TRACKS`), mapping the part name to its notes in
    beats; a part with no matching track maps to an empty list. Drums are kept
    as their percussion notes. This is a note representation only -- it does not
    assign the tokenizer voice grid or the multi-part token layout, which is the
    tokenizer M2 extension's and the dataset builder's job.
    """
    source = mido.MidiFile(str(midi_path))
    assigned = _assign_tracks_to_parts(source, parts)
    return {
        part: _notes_from_tracks(tracks, source.ticks_per_beat)
        for part, tracks in assigned.items()
    }


def _save_part_tracks(
    source: mido.MidiFile,
    tracks: list[mido.MidiTrack],
    out_path: str | Path,
) -> None:
    """Write the given source tracks to their own MIDI file, verbatim.

    Copying the tracks (rather than round-tripping notes) preserves the MMA
    channels and names, so drums stay on their percussion channel.
    """
    out = mido.MidiFile(ticks_per_beat=source.ticks_per_beat)
    out.tracks.extend(tracks)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(str(out_path))


def tokenize_midi(
    midi_path: str | Path,
    *,
    tokenizer: Tokenizer | None = None,
) -> list[Token]:
    """Tokenize a (single-part) MIDI file through the common tokenizer read path."""
    tokenizer = tokenizer or Tokenizer(TokenizerConfig())
    return tokenizer.encode(tokenizer.read_midi(midi_path))


def render_backing_set(
    out_dir: str | Path,
    specs: list[BackingSpec],
    *,
    part: str = DEFAULT_PART,
    tokenizer: Tokenizer | None = None,
    mma_bin: str = MMA_BIN,
) -> dict:
    """Render, extract and tokenize every spec, writing the documented layout.

    Returns the run-level metadata written to ``meta.json``. Launches MMA once
    per spec through :func:`render_chart`, so it runs only in a Worker task,
    never in a gate.
    """
    out_dir = Path(out_dir)
    (out_dir / "midi").mkdir(parents=True, exist_ok=True)
    (out_dir / "part").mkdir(parents=True, exist_ok=True)
    tokenizer = tokenizer or Tokenizer(TokenizerConfig())

    records: list[dict] = []
    for spec in specs:
        stem = unit_id(spec.chart, spec.key, spec.tempo)
        midi_path = out_dir / "midi" / f"{stem}.mid"
        part_path = out_dir / "part" / f"{stem}.{part}.mid"

        mma_text = chart_to_mma(
            STANDARD_CHARTS[spec.chart],
            tempo=spec.tempo,
            key_pc=spec.key_pc,
            groove=spec.groove,
            choruses=spec.choruses,
            rtime=spec.rtime,
            rvolume=spec.rvolume,
            rskip=spec.rskip,
        )
        render_chart(mma_text, midi_path, mma_bin=mma_bin)
        kept = extract_part(midi_path, part_path, part=part)
        if kept == 0:
            raise RuntimeError(
                f"part {part!r} not found in {midi_path}; check the groove"
            )
        tokens = tokenize_midi(part_path, tokenizer=tokenizer)
        notes = tokenizer.read_midi(part_path)
        records.append(
            {
                "id": stem,
                "chart": spec.chart,
                "key": spec.key,
                "key_pc": spec.key_pc,
                "tempo": spec.tempo,
                "groove": spec.groove,
                "choruses": spec.choruses,
                "bars_per_chorus": spec.bars_per_chorus,
                "total_bars": spec.total_bars,
                "part": part,
                "num_notes": len(notes),
                "num_tokens": len(tokens),
                "midi": f"midi/{stem}.mid",
                "part_midi": f"part/{stem}.{part}.mid",
                "token_ids": tokenizer.vocab.encode_ids(tokens),
            }
        )

    with (out_dir / "units.jsonl").open("w") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")

    charts_meta = {name: STANDARD_CHARTS[name].bars_per_chorus for name in STANDARD_CHARTS}
    present_charts = sorted({s.chart for s in specs})
    meta = {
        "format": OUTPUT_FORMAT,
        "groove": specs[0].groove if specs else None,
        "part": part,
        "choruses": specs[0].choruses if specs else None,
        "charts": {name: charts_meta[name] for name in present_charts},
        "keys": sorted({s.key for s in specs}, key=NOTE_NAMES.index),
        "tempos": sorted({s.tempo for s in specs}),
        "num_units": len(records),
        "tokenizer_config": asdict(tokenizer.config),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def render_multipart_set(
    out_dir: str | Path,
    specs: list[BackingSpec],
    *,
    parts: dict[str, tuple[str, ...]] = DEFAULT_PART_TRACKS,
    mma_bin: str = MMA_BIN,
) -> dict:
    """Render a (randomised) render set and write every part's note stream.

    For each spec -- typically from :func:`accompanist.charts.make_render_set`,
    so the groove and the ``RTime``/``RVolume``/``RSkip`` humanise amounts vary
    per unit -- this renders the full band with MMA, then writes each part's
    MIDI (bass, comping piano, drums by default) and records its note count. It
    produces the multi-part note representation only and writes no token ids: the
    multi-part token layout is the tokenizer M2 extension's and the dataset
    builder's job. Launches MMA once per spec through :func:`render_chart`, so it
    runs only in a Worker task, never in a gate.

    Returns the run-level metadata written to ``meta.json``
    (``accompanist-multipart-v1``).
    """
    out_dir = Path(out_dir)
    (out_dir / "midi").mkdir(parents=True, exist_ok=True)
    (out_dir / "part").mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for spec in specs:
        stem = unit_id(spec.chart, spec.key, spec.tempo)
        midi_path = out_dir / "midi" / f"{stem}.mid"

        mma_text = chart_to_mma(
            STANDARD_CHARTS[spec.chart],
            tempo=spec.tempo,
            key_pc=spec.key_pc,
            groove=spec.groove,
            choruses=spec.choruses,
            rtime=spec.rtime,
            rvolume=spec.rvolume,
            rskip=spec.rskip,
        )
        render_chart(mma_text, midi_path, mma_bin=mma_bin)

        source = mido.MidiFile(str(midi_path))
        assigned = _assign_tracks_to_parts(source, parts)
        part_notes: dict[str, int] = {}
        part_midi: dict[str, str] = {}
        for part, tracks in assigned.items():
            if not tracks:
                part_notes[part] = 0
                continue
            rel = f"part/{stem}.{part}.mid"
            _save_part_tracks(source, tracks, out_dir / rel)
            part_notes[part] = len(_notes_from_tracks(tracks, source.ticks_per_beat))
            part_midi[part] = rel

        records.append(
            {
                "id": stem,
                "chart": spec.chart,
                "key": spec.key,
                "key_pc": spec.key_pc,
                "tempo": spec.tempo,
                "groove": spec.groove,
                "choruses": spec.choruses,
                "bars_per_chorus": spec.bars_per_chorus,
                "total_bars": spec.total_bars,
                "rtime": spec.rtime,
                "rvolume": spec.rvolume,
                "rskip": spec.rskip,
                "midi": f"midi/{stem}.mid",
                "part_notes": part_notes,
                "part_midi": part_midi,
            }
        )

    with (out_dir / "units.jsonl").open("w") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")

    charts_meta = {name: STANDARD_CHARTS[name].bars_per_chorus for name in STANDARD_CHARTS}
    present_charts = sorted({s.chart for s in specs})
    meta = {
        "format": MULTIPART_FORMAT,
        "parts": list(parts),
        "grooves": sorted({s.groove for s in specs}),
        "humanise": {
            "rtime": sorted({s.rtime for s in specs if s.rtime is not None}),
            "rvolume": sorted({s.rvolume for s in specs if s.rvolume is not None}),
            "rskip": sorted({s.rskip for s in specs if s.rskip is not None}),
        },
        "choruses": specs[0].choruses if specs else None,
        "charts": {name: charts_meta[name] for name in present_charts},
        "keys": sorted({s.key for s in specs}, key=NOTE_NAMES.index),
        "tempos": sorted({s.tempo for s in specs}),
        "num_units": len(records),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
