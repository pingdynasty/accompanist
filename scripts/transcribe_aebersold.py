"""Run the Aebersold tier-0 transcription pipeline (DEL1 / DEL5, offline, CPU).

For each tier-0 track this decodes the recording, splits the stereo channels per
the manifest layout, detects beats/downbeats (Beat This!), transcribes the bass
(left channel, torchcrepe) and piano (right channel, basic-pitch), aligns the
pre-built chord chart to the detected bars, emits the project multi-part tokens,
and measures the pipeline against FiloBass ground truth and the chart. All models
run on CPU. Outputs land under ``$DATA_DIR/aebersold/derived/`` and are never
committed; the aggregate numbers go into the validation report by hand.

LICENCE: the Aebersold recordings are private research only, all rights
reserved. This script reads them and writes only derived data under
``$DATA_DIR/aebersold/derived/``. Run it manually, never in a gate: it needs the
datasets and the audio models. The pipeline's gate-safe helpers live in
:mod:`accompanist.aebersold` and are unit-tested on a synthetic fixture.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from accompanist import aebersold as A  # noqa: E402
from accompanist.tokenizer import Tokenizer  # noqa: E402


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def filobass_id_to_tune(data_dir: Path) -> dict[str, str]:
    """Map FiloBass track id -> track name, from Edit_Data.csv."""
    path = data_dir / "filobass" / "notebooks_and_scripts" / "Edit_Data.csv"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            tid = (row.get("Track ID") or "").strip()
            name = (row.get("Track Name") or "").strip()
            if tid and name:
                out[tid] = name
    return out


def filobass_midi_index(data_dir: Path) -> dict[str, Path]:
    """Map a normalised tune name -> fully-aligned bass MIDI path."""
    root = data_dir / "filobass" / "midi_fully_aligned"
    return {_norm(p.stem): p for p in root.glob("*.mid")} if root.is_dir() else {}


def filobass_syncpoints_index(data_dir: Path) -> dict[str, Path]:
    root = data_dir / "filobass" / "syncpoints"
    return {_norm(p.stem): p for p in root.glob("*.json")} if root.is_dir() else {}


def load_verified_offsets() -> dict[str, dict]:
    """Operator-verified FiloBass offsets, keyed by FiloBass id (read-only)."""
    path = (
        Path.home() / "devel" / "jazz-10km" / "operator-reports"
        / "aebersold" / "filobass_verified.json"
    )
    if not path.is_file():
        return {}
    out: dict[str, dict] = {}
    for rec in json.loads(path.read_text()):
        out[str(rec["id"])] = rec
    return out


def chart_alignment_check(alignment: A.ChartAlignment) -> dict:
    """How cleanly the chart's chorus length divides the detected bars."""
    bpc = alignment.bars_per_chorus
    n = alignment.n_bars
    if not bpc:
        return {"bars_per_chorus": bpc, "n_bars": n, "implied_choruses": None,
                "bar_remainder": None}
    choruses = n / bpc
    remainder = (n % bpc) / bpc
    return {
        "bars_per_chorus": bpc,
        "n_bars": n,
        "implied_choruses": round(choruses, 3),
        "bar_remainder": round(min(remainder, 1 - remainder), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--out", default=None, help="derived dir, default <data>/aebersold/derived")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", default=None, help="substring filter on the track file path")
    parser.add_argument(
        "--only-verified", action="store_true", help="only the FiloBass-verified tracks"
    )
    parser.add_argument("--crepe-model", default="tiny", choices=["tiny", "full"])
    parser.add_argument(
        "--resume", action="store_true", help="skip tracks whose metrics already exist"
    )
    parser.add_argument("--onset-tol", type=float, default=0.05)
    args = parser.parse_args(argv)
    if not args.data_dir:
        raise SystemExit("set DATA_DIR or pass --data-dir")

    data_dir = Path(args.data_dir)
    derived = Path(args.out) if args.out else data_dir / "aebersold" / "derived"
    charts_dir = derived / "charts"
    trans_dir = derived / "transcriptions"
    tokens_dir = derived / "tokens"
    metrics_dir = derived / "metrics"
    work_dir = derived / "_work"
    for d in (trans_dir, tokens_dir, metrics_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    import librosa
    import soundfile as sf
    import torch
    import torchcrepe  # noqa: F401
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import Model, predict
    from beat_this.inference import File2Beats

    torch.set_num_threads(os.cpu_count() or 4)
    file2beats = File2Beats(device="cpu", dbn=False)
    bp_model = Model(build_icassp_2022_model_path(FilenameSuffix.onnx))

    def bp_predict(path: str):
        _, _, events = predict(str(path), bp_model)
        return events

    id_to_tune = filobass_id_to_tune(data_dir)
    midi_index = filobass_midi_index(data_dir)
    sync_index = filobass_syncpoints_index(data_dir)
    verified = load_verified_offsets()

    tracks = A.load_tier0_tracks(data_dir)
    if args.only:
        tracks = [t for t in tracks if args.only in t.file]
    if args.only_verified:
        tracks = [t for t in tracks if t.filobass_id is not None]
    if args.limit:
        tracks = tracks[: args.limit]

    summary: list[dict] = []
    for idx, track in enumerate(tracks, 1):
        stem = A.track_stem(track)
        metrics_path = metrics_dir / f"{stem}.json"
        if args.resume and metrics_path.is_file():
            summary.append(json.loads(metrics_path.read_text()))
            print(f"[{idx}/{len(tracks)}] skip (done) {track.file}")
            continue

        path = A.audio_path(data_dir, track)
        t0 = time.time()
        print(f"[{idx}/{len(tracks)}] {track.file} ({track.stereo_layout})", flush=True)
        try:
            audio, sr = librosa.load(str(path), sr=None, mono=False)
        except Exception as exc:  # noqa: BLE001
            rec = {"stem": stem, "file": track.file, "error": f"decode: {exc}"}
            metrics_path.write_text(json.dumps(rec, indent=2) + "\n")
            summary.append(rec)
            continue

        bass_ch, piano_ch, separated = A.split_channels(audio, track.stereo_layout)
        beats, downbeats = A.detect_beats(path, file2beats=file2beats)

        bass = A.transcribe_bass(bass_ch, sr, model=args.crepe_model)
        work_wav = work_dir / f"{stem}.piano.wav"
        sf.write(str(work_wav), piano_ch, sr)
        piano = A.transcribe_piano(work_wav, predict_fn=bp_predict)
        work_wav.unlink(missing_ok=True)

        chart_path = charts_dir / f"{stem}.json"
        chart_doc = json.loads(chart_path.read_text()) if chart_path.is_file() else {}
        alignment = A.align_chart(chart_doc, downbeats, beats)
        score, cfg = A.build_score(bass, piano, beats, alignment)
        tokenizer = Tokenizer(cfg)
        try:
            token_ids = tokenizer.encode_parts_ids(score)
        except Exception as exc:  # noqa: BLE001
            token_ids = []
            token_error = str(exc)
        else:
            token_error = None

        drift = A.tempo_drift(beats)
        piano_ct = A.chord_tone_rate(piano, beats, alignment)
        align_check = chart_alignment_check(alignment)

        rec: dict = {
            "stem": stem,
            "file": track.file,
            "volume": track.volume,
            "layout": track.stereo_layout,
            "channels_separated": separated,
            "seconds": track.seconds,
            "filobass_id": track.filobass_id,
            "coverage_kind": track.coverage_kind,
            "n_beats": int(len(beats)),
            "n_downbeats": int(len(downbeats)),
            "n_bass_notes": len(bass),
            "n_piano_notes": len(piano),
            "n_tokens": len(token_ids),
            "token_error": token_error,
            "tempo": drift,
            "piano_chord_tone_rate": piano_ct,
            "chart_alignment": align_check,
            "chart_status": chart_doc.get("status"),
            "chart_form": chart_doc.get("form"),
        }

        # Bass onset F1 / pitch accuracy against FiloBass on verified tracks.
        if track.filobass_id is not None:
            rec["bass_eval"] = eval_bass_against_filobass(
                track, bass, beats, downbeats, id_to_tune, midi_index,
                sync_index, verified, tol=args.onset_tol,
            )

        # Persist derived artefacts (never committed).
        (trans_dir / f"{stem}.json").write_text(json.dumps({
            "stem": stem,
            "beats_s": [round(float(x), 4) for x in beats],
            "downbeats_s": [round(float(x), 4) for x in downbeats],
            "bass": [asdict(n) for n in bass],
            "piano": [asdict(n) for n in piano],
        }) + "\n")
        (tokens_dir / f"{stem}.json").write_text(json.dumps({
            "stem": stem, "token_ids": token_ids,
            "part_names": list(cfg.part_names), "vocab_size": len(tokenizer.vocab),
        }) + "\n")
        metrics_path.write_text(json.dumps(rec, indent=2) + "\n")
        summary.append(rec)
        print(f"    {time.time() - t0:.1f}s  bass={len(bass)} piano={len(piano)} "
              f"beats={len(beats)} tokens={len(token_ids)}", flush=True)

    (metrics_dir / "_summary.json").write_text(json.dumps(
        {"n_tracks": len(summary), "tracks": summary}, indent=2) + "\n")
    print(f"\nwrote {len(summary)} track metrics to {metrics_dir}")
    return 0


def eval_bass_against_filobass(track, bass, beats, downbeats, id_to_tune,
                               midi_index, sync_index, verified, *, tol=0.05):
    """Bass onset F1 + pitch accuracy and a downbeat F1 against FiloBass."""
    fid = track.filobass_id
    tune = id_to_tune.get(fid, "")
    key = _norm(tune) if tune else None
    out: dict = {"filobass_id": fid, "tune": tune}
    midi_path = midi_index.get(key) if key else None
    if midi_path is None:
        out["error"] = f"no fully-aligned MIDI for id {fid} ({tune!r})"
        return out

    ref = A.read_midi_notes_seconds(midi_path)
    out["n_ref_notes"] = len(ref)
    prior = verified.get(fid, {})
    prior_off = prior.get("offset_s")

    # Candidate offsets: around +/- the operator prior and zero, fine grid.
    grid: list[float] = []
    for centre in {0.0, prior_off, -prior_off} - {None}:
        grid.extend(np.arange(centre - 3.0, centre + 3.0, 0.05))
    if not grid:
        grid = list(np.arange(-90.0, 90.0, 0.25))
    pred_on = [n.onset for n in bass]
    ref_on = [n.onset for n in ref]
    offset, n_match = A.best_offset(pred_on, ref_on, search=grid, tolerance=tol)
    out["prior_offset_s"] = prior_off
    out["coarse_matched"] = n_match
    out["bass"] = A.bass_onset_metrics(bass, ref, offset=offset, tolerance=tol)

    # Downbeat F1: FiloBass syncpoints (measure starts) shifted to our clock.
    sp_path = sync_index.get(key) if key else None
    if sp_path is not None:
        sp = json.loads(sp_path.read_text())
        ref_down = [float(e[1]) for e in sp]
        # best_offset adds the offset to the reference; reuse the bass offset's
        # neighbourhood but refine for downbeats at a looser tolerance.
        d_grid = list(np.arange(offset - 1.0, offset + 1.0, 0.02))
        d_off, _ = A.best_offset(list(downbeats), ref_down, search=d_grid, tolerance=0.12)
        matched = A.onset_match(list(downbeats), [t + d_off for t in ref_down], tolerance=0.12)
        p = len(matched) / len(downbeats) if len(downbeats) else 0.0
        r = len(matched) / len(ref_down) if ref_down else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        out["downbeat"] = {
            "offset_s": d_off, "tolerance_s": 0.12, "n_detected": len(downbeats),
            "n_ref": len(ref_down), "n_matched": len(matched),
            "precision": p, "recall": r, "f1": f1,
        }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
