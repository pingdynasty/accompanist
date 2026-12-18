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


def transcribe_bass_filtered(bass_ch, sr: int, librosa, *, model: str = "tiny"):
    """Bass transcription with the drum/transient pre-filter before torchcrepe.

    The bass channel is resampled to torchcrepe's rate once, drum/transient bleed
    is suppressed (:func:`accompanist.aebersold.prefilter_bass_channel`), and the
    cleaned signal is pitch-tracked. Resampling first keeps the prefilter at the
    rate its frame parameters assume and lets torchcrepe skip its own resample.
    """
    y = np.asarray(bass_ch, dtype=np.float32)
    if sr != A.CREPE_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=A.CREPE_SR)
    return A.transcribe_bass(y, A.CREPE_SR, prefilter=True, model=model)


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
    """How cleanly the chart's chorus length divides the detected form bars.

    The remainder is measured over the *form* bars (detected bars after the
    count-in/intro anchor), so it reflects phase-correct alignment rather than
    the raw detected-bar count.
    """
    bpc = alignment.bars_per_chorus
    n = alignment.n_bars
    anchor = alignment.anchor_bar
    n_form = max(0, n - anchor)
    if not bpc:
        return {"bars_per_chorus": bpc, "n_bars": n, "anchor_bar": anchor,
                "n_form_bars": n_form, "implied_choruses": None,
                "bar_remainder": None}
    choruses = n_form / bpc
    remainder = (n_form % bpc) / bpc
    return {
        "bars_per_chorus": bpc,
        "n_bars": n,
        "anchor_bar": anchor,
        "n_form_bars": n_form,
        "implied_choruses": round(choruses, 3),
        "bar_remainder": round(min(remainder, 1 - remainder), 3),
    }


def anchor_bar_for(chart_doc, bass, piano, downbeats, beats) -> int:
    """Count-in/intro anchor from chart-to-bass harmonic agreement.

    Delegates to :func:`accompanist.aebersold.anchor_chart_phase`: the bass
    states the chord root on each bar, so the anchor is the small bar shift whose
    chart chords best agree with the transcribed bass (piano as the fallback).
    """
    return A.anchor_chart_phase(chart_doc, downbeats, beats, bass, piano)


def _chart_resolved(charts_dir: Path, track) -> bool:
    """True when the track's derived chart exists and resolved to a progression."""
    chart_path = charts_dir / f"{A.track_stem(track)}.json"
    if not chart_path.is_file():
        return False
    try:
        return json.loads(chart_path.read_text()).get("status") == "resolved"
    except (OSError, ValueError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--out", default=None, help="derived dir, default <data>/aebersold/derived")
    parser.add_argument(
        "--tier", type=int, default=0, choices=[0, 1, 2],
        help="which manifest tier to transcribe (default 0)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", default=None, help="substring filter on the track file path")
    parser.add_argument(
        "--only-verified", action="store_true", help="only the FiloBass-verified tracks"
    )
    parser.add_argument("--crepe-model", default="tiny", choices=["tiny", "full"])
    parser.add_argument(
        "--resume", action="store_true", help="skip tracks whose metrics already exist"
    )
    parser.add_argument(
        "--skip-unresolved", action="store_true",
        help="skip tracks whose derived chart is missing or unresolved (only tracks "
             "with a resolved chart can enter the dataset)",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="re-align/re-measure from saved transcriptions (no audio, no models, CPU-only)",
    )
    parser.add_argument(
        "--refilter-bass",
        action="store_true",
        help="re-transcribe only the bass with the drum/transient pre-filter, reusing "
             "cached beats/downbeats/piano (no Beat This!, no basic-pitch); resumable",
    )
    parser.add_argument(
        "--skip-above", type=float, default=0.60,
        help="in --refilter-bass, skip a track whose cached bass already agrees with "
             "the chart at or above this rate (leave the clean cache untouched)",
    )
    parser.add_argument("--onset-tol", type=float, default=0.05)
    parser.add_argument(
        "--max-minutes", type=float, default=None,
        help="stop starting new tracks after this wall-clock budget (resumable)",
    )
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

    if args.rescore:
        return rescore(data_dir, derived, args)

    if args.refilter_bass:
        return refilter_bass(data_dir, derived, args)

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

    tracks = A.load_tracks(data_dir, args.tier)
    if args.only:
        tracks = [t for t in tracks if args.only in t.file]
    if args.only_verified:
        tracks = [t for t in tracks if t.filobass_id is not None]
    if args.skip_unresolved:
        tracks = [t for t in tracks if _chart_resolved(charts_dir, t)]
    if args.limit:
        tracks = tracks[: args.limit]

    summary: list[dict] = []
    run_start = time.time()
    budget_s = args.max_minutes * 60 if args.max_minutes else None
    for idx, track in enumerate(tracks, 1):
        stem = A.track_stem(track)
        metrics_path = metrics_dir / f"{stem}.json"
        if args.resume and metrics_path.is_file():
            summary.append(json.loads(metrics_path.read_text()))
            print(f"[{idx}/{len(tracks)}] skip (done) {track.file}")
            continue
        if budget_s is not None and time.time() - run_start > budget_s:
            print(f"[{idx}/{len(tracks)}] time budget reached, stopping "
                  f"(resume to continue)", flush=True)
            break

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

        bass = transcribe_bass_filtered(bass_ch, sr, librosa, model=args.crepe_model)
        work_wav = work_dir / f"{stem}.piano.wav"
        sf.write(str(work_wav), piano_ch, sr)
        piano = A.transcribe_piano(work_wav, predict_fn=bp_predict)
        work_wav.unlink(missing_ok=True)

        chart_path = charts_dir / f"{stem}.json"
        chart_doc = json.loads(chart_path.read_text()) if chart_path.is_file() else {}
        anchor = anchor_bar_for(chart_doc, bass, piano, downbeats, beats)
        alignment = A.align_chart(chart_doc, downbeats, beats, anchor_bar=anchor)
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
            "anchor_bar": anchor,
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


def _tnote(d: dict) -> A.TNote:
    return A.TNote(
        pitch=int(d["pitch"]),
        onset=float(d["onset"]),
        offset=float(d["offset"]),
        velocity=int(d.get("velocity", 80)),
        confidence=float(d.get("confidence", 1.0)),
    )


def rescore(data_dir: Path, derived: Path, args) -> int:
    """Re-align and re-measure every tier-0 track from its saved transcription.

    Reuses the beats/downbeats/bass/piano already written under
    ``derived/transcriptions`` (no audio decode, no models, CPU-only), recomputes
    the count-in/intro anchor and chart alignment, and refreshes the
    alignment-dependent fields (chart_alignment, anchor, piano chord-tone rate,
    tokens) of each metrics record. Fields from the heavy run (bass_eval, note
    counts) are preserved.
    """
    charts_dir = derived / "charts"
    trans_dir = derived / "transcriptions"
    tokens_dir = derived / "tokens"
    metrics_dir = derived / "metrics"

    tracks = A.load_tracks(data_dir, args.tier)
    if args.only:
        tracks = [t for t in tracks if args.only in t.file]
    if args.only_verified:
        tracks = [t for t in tracks if t.filobass_id is not None]
    if args.limit:
        tracks = tracks[: args.limit]

    summary: list[dict] = []
    for idx, track in enumerate(tracks, 1):
        stem = A.track_stem(track)
        trans_path = trans_dir / f"{stem}.json"
        metrics_path = metrics_dir / f"{stem}.json"
        if not trans_path.is_file():
            print(f"[{idx}/{len(tracks)}] no transcription, skip {track.file}")
            if metrics_path.is_file():
                summary.append(json.loads(metrics_path.read_text()))
            continue
        tr = json.loads(trans_path.read_text())
        beats = np.asarray(tr["beats_s"], dtype=np.float64)
        downbeats = np.asarray(tr["downbeats_s"], dtype=np.float64)
        bass = [_tnote(d) for d in tr["bass"]]
        piano = [_tnote(d) for d in tr["piano"]]

        chart_path = charts_dir / f"{stem}.json"
        chart_doc = json.loads(chart_path.read_text()) if chart_path.is_file() else {}
        anchor = anchor_bar_for(chart_doc, bass, piano, downbeats, beats)
        alignment = A.align_chart(chart_doc, downbeats, beats, anchor_bar=anchor)
        score, cfg = A.build_score(bass, piano, beats, alignment)
        tokenizer = Tokenizer(cfg)
        try:
            token_ids = tokenizer.encode_parts_ids(score)
            token_error = None
        except Exception as exc:  # noqa: BLE001
            token_ids = []
            token_error = str(exc)

        rec = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {
            "stem": stem, "file": track.file, "filobass_id": track.filobass_id,
        }
        rec["anchor_bar"] = anchor
        rec["n_tokens"] = len(token_ids)
        rec["token_error"] = token_error
        rec["piano_chord_tone_rate"] = A.chord_tone_rate(piano, beats, alignment)
        rec["chart_alignment"] = chart_alignment_check(alignment)
        rec.setdefault("chart_status", chart_doc.get("status"))
        rec.setdefault("chart_form", chart_doc.get("form"))

        (tokens_dir / f"{stem}.json").write_text(json.dumps({
            "stem": stem, "token_ids": token_ids,
            "part_names": list(cfg.part_names), "vocab_size": len(tokenizer.vocab),
        }) + "\n")
        metrics_path.write_text(json.dumps(rec, indent=2) + "\n")
        summary.append(rec)
        ca = rec["chart_alignment"]
        print(f"[{idx}/{len(tracks)}] {stem} anchor={anchor} "
              f"remainder={ca.get('bar_remainder')} status={rec.get('chart_status')}",
              flush=True)

    (metrics_dir / "_summary.json").write_text(json.dumps(
        {"n_tracks": len(summary), "tracks": summary}, indent=2) + "\n")
    print(f"\nrescored {len(summary)} tracks into {metrics_dir}")
    return 0


def refilter_bass(data_dir: Path, derived: Path, args) -> int:
    """Re-transcribe the bass of the affected tracks with the drum/transient filter.

    For each tier track whose cached bass agrees with the chart below
    ``--skip-above`` (the excluded and flagged tracks), re-decode the audio, apply
    the drum/transient pre-filter to the bass channel and re-run torchcrepe.
    Beats, downbeats and the piano part are reused from the cache (no Beat This!,
    no basic-pitch), so only what the new filter changes is recomputed. The
    filtered bass replaces the cache **only when it agrees with the chart at least
    as well** as the original; otherwise the original bass is kept, so the filter
    can never regress a track. Tracks already at or above ``--skip-above`` keep
    their cache untouched. The pre-filter and pitch tracker are CPU-only. With
    ``--resume`` a track already carrying a bass-prefilter marker is skipped, so
    the pass is resumable under ``--max-minutes``.
    """
    import librosa
    import torch

    torch.set_num_threads(os.cpu_count() or 4)

    charts_dir = derived / "charts"
    trans_dir = derived / "transcriptions"
    tokens_dir = derived / "tokens"
    metrics_dir = derived / "metrics"

    tracks = A.load_tracks(data_dir, args.tier)
    if args.only:
        tracks = [t for t in tracks if args.only in t.file]
    if args.only_verified:
        tracks = [t for t in tracks if t.filobass_id is not None]
    if args.limit:
        tracks = tracks[: args.limit]

    run_start = time.time()
    budget_s = args.max_minutes * 60 if args.max_minutes else None
    summary: list[dict] = []
    for idx, track in enumerate(tracks, 1):
        stem = A.track_stem(track)
        trans_path = trans_dir / f"{stem}.json"
        metrics_path = metrics_dir / f"{stem}.json"
        if not trans_path.is_file():
            print(f"[{idx}/{len(tracks)}] no transcription, skip {track.file}")
            continue
        tr = json.loads(trans_path.read_text())
        if args.resume and tr.get("bass_prefilter"):
            print(f"[{idx}/{len(tracks)}] skip (done) {track.file}")
            if metrics_path.is_file():
                summary.append(json.loads(metrics_path.read_text()))
            continue

        beats = np.asarray(tr["beats_s"], dtype=np.float64)
        downbeats = np.asarray(tr["downbeats_s"], dtype=np.float64)
        piano = [_tnote(d) for d in tr.get("piano", [])]
        old_bass = [_tnote(d) for d in tr.get("bass", [])]

        chart_path = charts_dir / f"{stem}.json"
        chart_doc = json.loads(chart_path.read_text()) if chart_path.is_file() else {}
        before = A.anchor_chart_phase_detail(chart_doc, downbeats, beats, old_bass, piano)

        if before.rate is not None and before.rate >= args.skip_above:
            print(f"[{idx}/{len(tracks)}] skip (rate {before.rate:.3f} >= "
                  f"{args.skip_above}) {track.file}")
            if metrics_path.is_file():
                summary.append(json.loads(metrics_path.read_text()))
            continue
        if budget_s is not None and time.time() - run_start > budget_s:
            print(f"[{idx}/{len(tracks)}] time budget reached, stopping "
                  f"(resume to continue)", flush=True)
            break

        path = A.audio_path(data_dir, track)
        t0 = time.time()
        print(f"[{idx}/{len(tracks)}] {track.file} ({track.stereo_layout})", flush=True)
        try:
            audio, sr = librosa.load(str(path), sr=None, mono=False)
        except Exception as exc:  # noqa: BLE001
            print(f"    decode error: {exc}", flush=True)
            continue
        bass_ch, _piano_ch, _sep = A.split_channels(audio, track.stereo_layout)
        filtered = transcribe_bass_filtered(bass_ch, sr, librosa, model=args.crepe_model)
        after = A.anchor_chart_phase_detail(chart_doc, downbeats, beats, filtered, piano)

        br = before.rate if before.rate is not None else -1.0
        ar = after.rate if after.rate is not None else -1.0
        if ar >= br:
            bass, marker, kept = filtered, "hpss", "filtered"
        else:
            bass, marker, kept = old_bass, "original", "original"

        chosen = after if kept == "filtered" else before
        alignment = A.align_chart(chart_doc, downbeats, beats, anchor_bar=chosen.anchor)
        score, cfg = A.build_score(bass, piano, beats, alignment)
        tokenizer = Tokenizer(cfg)
        try:
            token_ids = tokenizer.encode_parts_ids(score)
            token_error = None
        except Exception as exc:  # noqa: BLE001
            token_ids = []
            token_error = str(exc)

        tr["bass"] = [asdict(n) for n in bass]
        tr["bass_prefilter"] = marker
        trans_path.write_text(json.dumps(tr) + "\n")
        (tokens_dir / f"{stem}.json").write_text(json.dumps({
            "stem": stem, "token_ids": token_ids,
            "part_names": list(cfg.part_names), "vocab_size": len(tokenizer.vocab),
        }) + "\n")

        rec = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {
            "stem": stem, "file": track.file, "filobass_id": track.filobass_id,
        }
        rec["n_bass_notes"] = len(bass)
        rec["n_tokens"] = len(token_ids)
        rec["token_error"] = token_error
        rec["anchor_bar"] = chosen.anchor
        rec["piano_chord_tone_rate"] = A.chord_tone_rate(piano, beats, alignment)
        rec["chart_alignment"] = chart_alignment_check(alignment)
        rec["bass_prefilter"] = marker
        rec["bass_anchor_rate_before"] = None if before.rate is None else round(before.rate, 4)
        rec["bass_anchor_rate_filtered"] = None if after.rate is None else round(after.rate, 4)
        rec["bass_anchor_rate_after"] = None if chosen.rate is None else round(chosen.rate, 4)
        metrics_path.write_text(json.dumps(rec, indent=2) + "\n")
        summary.append(rec)
        fr = "n/a" if after.rate is None else f"{after.rate:.3f}"
        br_s = "n/a" if before.rate is None else f"{before.rate:.3f}"
        print(f"    {time.time() - t0:.1f}s  bass {len(old_bass)}->{len(bass)}  "
              f"rate {br_s}->filt {fr} kept={kept}", flush=True)

    (metrics_dir / "_summary.json").write_text(json.dumps(
        {"n_tracks": len(summary), "tracks": summary}, indent=2) + "\n")
    print(f"\nrefiltered {len(summary)} tracks into {metrics_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
