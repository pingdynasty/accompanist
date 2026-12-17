"""Render standard charts to backing-track MIDI with MMA and tokenize them.

This module bridges :mod:`accompanist.charts` (offline chart definitions) and
:mod:`accompanist.tokenizer` (the common token format). Rendering, the only part
that launches the MMA subprocess, is kept in :func:`render_chart` and isolated
from charting and tokenizing so the rest runs offline: :func:`extract_part` and
:func:`tokenize_midi` work on an already-rendered MIDI file and are what the
tests exercise on a committed fixture.

MMA renders a multi-instrument backing (drums, chords, bass). A backing unit is
tokenized from a single accompaniment *part*, selected by MMA track name and
defaulting to the bass, because the PH3 M1 duet-pair dataset pairs a performer
solo against the bass the model learns to play. The part is a monophonic line,
so it fits the tokenizer's voice grid without redefining it.

On-disk output layout
---------------------
:func:`render_backing_set` writes, under an output directory (which must sit in
``$RUNS_DIR`` or ``$DATA_DIR`` and is never committed)::

    <out>/
      meta.json          run-level metadata (below)
      units.jsonl        one JSON record per rendered unit (below)
      midi/<unit>.mid            the full MMA backing track
      part/<unit>.<part>.mid     the extracted accompaniment part

``<unit>`` is ``<chart>_<key>_<tempo>bpm`` (see :func:`accompanist.charts.unit_id`).

``meta.json`` holds::

    {"format": "accompanist-backing-v1",
     "groove": "Swing", "part": "Bass", "choruses": 2,
     "charts": {"blues_major": 12, "ii_V_I": 4, "circle_of_fifths": 8},
     "keys": ["C", "Db", ...], "tempos": [120, 160],
     "num_units": 72,
     "tokenizer_config": { ... TokenizerConfig fields ... }}

Each ``units.jsonl`` record holds::

    {"id": "blues_major_C_120bpm",
     "chart": "blues_major", "key": "C", "key_pc": 0, "tempo": 120,
     "groove": "Swing", "choruses": 2,
     "bars_per_chorus": 12, "total_bars": 24, "part": "Bass",
     "num_notes": 48, "num_tokens": 1536,
     "midi": "midi/blues_major_C_120bpm.mid",
     "part_midi": "part/blues_major_C_120bpm.Bass.mid",
     "token_ids": [ ... ]}

The ``token_ids`` are ids over the tokenizer vocabulary fixed by
``tokenizer_config``; the duet-pair builder reads this file, pairs each unit with
a solo, tags it synthetic and splits it by chart.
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
from .tokenizer import Token, Tokenizer, TokenizerConfig

__all__ = [
    "MMA_BIN",
    "DEFAULT_PART",
    "OUTPUT_FORMAT",
    "render_chart",
    "extract_part",
    "tokenize_midi",
    "render_backing_set",
]

MMA_BIN = "mma"
DEFAULT_PART = "Bass"
OUTPUT_FORMAT = "accompanist-backing-v1"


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
