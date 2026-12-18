"""Assemble the DEL5 Aebersold tier-1 real rhythm-section dataset (offline, CPU).

This turns the per-track transcriptions produced by
``scripts/transcribe_aebersold.py`` into a split-by-tune band dataset of **real**
bass (and piano, where the split channel supports it) rhythm-section parts with
chart tokens, in the project multi-part token format
(:class:`accompanist.tokenizer.MultiPartScore` over the band vocabulary). It runs
purely from the saved derived transcriptions and charts -- no audio decode, no
models, no network -- so it is CPU-only and does not contend with a parallel
training run, and it is **resumable**: it assembles whatever tracks have been
transcribed so far and reports coverage, so a timed-out transcription run picked
up next cycle simply grows the dataset.

Per-track quality gate (issue57)
--------------------------------
A chart that is mis-built or mis-phased, or a track whose bass transcription is
too weak, would poison the fine-tune set, so each track passes a gate before it
is admitted (:func:`accompanist.aebersold.quality_gate`): the chart must resolve,
the tokens must encode, bass must be present, enough onsets must be judged
against a chord, and the harmony part's chord-tone agreement with the
phase-anchored chart (:class:`accompanist.aebersold.AnchorConfidence`) must clear
the threshold. Tracks in the review band or with a tempo-drift (half/double-time)
slip are kept but flagged; tracks below threshold are excluded. The per-track
signal, the chosen anchor and the include/flag/exclude decision are written to a
quality manifest.

LICENCE / privacy
-----------------
The Aebersold recordings are private research only, all rights reserved. This
script reads only derived transcriptions/charts and writes only under
``$DATA_DIR/aebersold/derived/`` (default ``derived/dataset``); it never commits
audio or anything derived from it. Run it manually, never in a gate. The
assembly and gate helpers are unit-tested on synthetic transcriptions so the gate
needs no ``$DATA_DIR`` data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from accompanist import aebersold as A  # noqa: E402
from accompanist.duet import (  # noqa: E402
    BandPair,
    band_tokenizer_config,
    write_band_dataset,
)
from accompanist.splits import (  # noqa: E402
    normalize_tune_title,
    resolve_holdout,
)
from accompanist.tokenizer import Tokenizer  # noqa: E402

# Aebersold is its own data source for the split (arbitrary string key; the
# split machinery only compares source/tune_id/split_group strings).
SOURCE_AEBERSOLD = "aebersold"
# DEL5 real fine-tune stage, matching the stage (c) real sources in build_m2.
STAGE_REAL = "c"


def _tnote(d: dict) -> A.TNote:
    return A.TNote(
        pitch=int(d["pitch"]),
        onset=float(d["onset"]),
        offset=float(d["offset"]),
        velocity=int(d.get("velocity", 80)),
        confidence=float(d.get("confidence", 1.0)),
    )


def _tune_group(title: str) -> str:
    """Cross-source split group for a tune title, ``""`` when the title is empty."""
    norm = normalize_tune_title(title or "")
    return f"tune:{norm}" if norm else ""


def assemble_track(
    track,
    derived: Path,
    config,
    tokenizer: Tokenizer,
    *,
    min_len: int,
    min_rate: float,
    review_rate: float,
    min_judged: int,
    max_drift: float,
) -> dict | None:
    """Gate and encode one transcribed track into a dataset entry.

    Returns ``None`` when the track has no saved transcription yet (not done,
    resume later). Otherwise returns a record with the quality-gate decision and,
    when included, the encoded band-pair ``ids`` and split fields. Reads only the
    derived transcription and chart; decodes no audio and loads no model.
    """
    stem = A.track_stem(track)
    trans_path = derived / "transcriptions" / f"{stem}.json"
    if not trans_path.is_file():
        return None
    tr = json.loads(trans_path.read_text())
    beats = np.asarray(tr["beats_s"], dtype=np.float64)
    downbeats = np.asarray(tr["downbeats_s"], dtype=np.float64)
    bass = [_tnote(d) for d in tr.get("bass", [])]
    piano = [_tnote(d) for d in tr.get("piano", [])]

    chart_path = derived / "charts" / f"{stem}.json"
    chart_doc = json.loads(chart_path.read_text()) if chart_path.is_file() else {}
    chart_status = chart_doc.get("status")

    confidence = A.anchor_chart_phase_detail(chart_doc, downbeats, beats, bass, piano)
    alignment = A.align_chart(chart_doc, downbeats, beats, anchor_bar=confidence.anchor)
    score, _ = A.build_score(bass, piano, beats, alignment, config=config)
    try:
        ids = tokenizer.encode_parts_ids(score)
        token_error = None
    except Exception as exc:  # noqa: BLE001
        ids = []
        token_error = str(exc)

    drift = A.tempo_drift(beats).get("drift_bpm_per_min")
    gate = A.quality_gate(
        confidence,
        chart_status=chart_status,
        token_error=token_error,
        n_bass_notes=len(bass),
        drift_bpm_per_min=drift,
        min_rate=min_rate,
        review_rate=review_rate,
        min_judged=min_judged,
        max_drift=max_drift,
    )
    if gate["include"] and len(ids) < min_len:
        reason = "empty_tokens" if len(ids) == 0 else "too_short"
        gate = {**gate, "status": "excluded", "include": False,
                "reasons": gate["reasons"] + [reason]}

    tune = chart_doc.get("tune") or _tune_from_stem(track)
    rec = {
        "stem": stem,
        "file": track.file,
        "volume": track.volume,
        "tune": tune,
        "chart_form": chart_doc.get("form"),
        "chart_key": chart_doc.get("key"),
        "chart_status": chart_status,
        "parts": sorted(score.parts.keys()),
        "n_bass_notes": len(bass),
        "n_piano_notes": len(piano),
        "n_tokens": len(ids),
        "drift_bpm_per_min": drift,
        "gate": gate,
        "split_group": _tune_group(tune),
        "tune_id": stem,
    }
    if gate["include"]:
        rec["ids"] = [int(i) for i in ids]
    return rec


def _tune_from_stem(track) -> str:
    from pathlib import Path as _P

    stem = _P(track.file).stem
    import re

    # Match _tune_from_file in build_aebersold_charts: strip a leading track
    # index, including the tier-2 multi-part form ("25.1.03 - Title").
    return re.sub(r"^\d+(?:\.\d+)*[-.\s]+", "", stem).replace("_", " ").strip()


def load_holdout_titles(path: Path) -> list[str]:
    """FiloBass-verified tune titles from the issue47 holdout file."""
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


def resolve_dataset_holdout(records: list[dict], holdout_path: Path | None) -> frozenset[str]:
    if holdout_path is None or not holdout_path.is_file():
        return frozenset()
    titles = load_holdout_titles(holdout_path)
    groups = {r["split_group"] for r in records if r.get("split_group")}
    return resolve_holdout(titles, groups)


def _default_holdout_path(data_dir: Path) -> str | None:
    """The FiloBass-verified holdout list, resolved without a home-relative path.

    In priority order: the ``AEBERSOLD_HOLDOUT`` environment variable (an explicit
    override), the ``$DATA_DIR`` copy, then the operator's read-only reports copy
    located beside ``$DATA_DIR`` (``$DATA_DIR/../operator-reports/...``, the
    transcriber's own source). Resolving the reports copy relative to the
    configured ``$DATA_DIR`` rather than ``$HOME`` keeps the behaviour this loop
    relies on while dropping the hardcoded home directory.
    """
    env = os.environ.get("AEBERSOLD_HOLDOUT")
    candidates = [
        Path(env) if env else None,
        data_dir / "aebersold" / "filobass_verified.json",
        data_dir.parent / "operator-reports" / "aebersold" / "filobass_verified.json",
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return str(path)
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--out", default=None,
                        help="dataset dir (default: <data>/aebersold/derived/dataset "
                             "for tier 1, <...>/dataset_tier<N> otherwise, so a "
                             "tier-2 build never overwrites the tier-1 dataset)")
    parser.add_argument("--tier", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--min-len", type=int, default=16,
                        help="drop a track whose encoded sequence is shorter than this")
    parser.add_argument("--max-choruses", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-rate", type=float, default=A.QUALITY_MIN_RATE)
    parser.add_argument("--review-rate", type=float, default=A.QUALITY_REVIEW_RATE)
    parser.add_argument("--min-judged", type=int, default=A.QUALITY_MIN_JUDGED)
    parser.add_argument("--max-drift", type=float, default=A.QUALITY_MAX_DRIFT)
    parser.add_argument("--holdout", default=None,
                        help="FiloBass-verified holdout JSON (default: "
                             "$DATA_DIR/aebersold/filobass_verified.json if present)")
    return parser.parse_args(argv)


def default_out_dir(derived: Path, tier: int) -> Path:
    """Default dataset output dir for a tier.

    Tier 1 keeps the canonical ``derived/dataset`` it has always written; any
    other tier gets its own ``derived/dataset_tier<N>`` so a tier-2 build never
    overwrites the tier-1 dataset a later training cycle folds into stage (c).
    """
    return derived / "dataset" if tier == 1 else derived / f"dataset_tier{tier}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.data_dir:
        raise SystemExit("set DATA_DIR or pass --data-dir")
    data_dir = Path(args.data_dir)
    derived = data_dir / "aebersold" / "derived"
    out = Path(args.out) if args.out else default_out_dir(derived, args.tier)

    config = band_tokenizer_config(max_choruses=args.max_choruses)
    tokenizer = Tokenizer(config)

    tracks = A.load_tracks(data_dir, args.tier)
    records: list[dict] = []
    not_transcribed = 0
    for track in tracks:
        rec = assemble_track(
            track, derived, config, tokenizer,
            min_len=args.min_len,
            min_rate=args.min_rate, review_rate=args.review_rate,
            min_judged=args.min_judged, max_drift=args.max_drift,
        )
        if rec is None:
            not_transcribed += 1
            continue
        records.append(rec)

    included = [r for r in records if r["gate"]["include"]]
    pairs = [
        BandPair(
            ids=r["ids"],
            source=SOURCE_AEBERSOLD,
            tune_id=r["tune_id"],
            synthetic=False,
            stage=STAGE_REAL,
            split_group=r["split_group"],
        )
        for r in included
    ]

    holdout_path = args.holdout
    if holdout_path is None:
        holdout_path = _default_holdout_path(data_dir)
    holdout = resolve_dataset_holdout(records, Path(holdout_path) if holdout_path else None)

    summary = write_band_dataset(out, pairs, config, seed=args.seed, holdout=holdout)
    summary["tier"] = args.tier
    summary["coverage"] = {
        "tier_tracks": len(tracks),
        "transcribed": len(records),
        "not_transcribed_yet": not_transcribed,
        "included": len(included),
        "flagged": sum(1 for r in included if r["gate"]["status"] == "flagged"),
        "excluded": sum(1 for r in records if not r["gate"]["include"]),
    }
    summary["quality_gate"] = {
        "min_rate": args.min_rate, "review_rate": args.review_rate,
        "min_judged": args.min_judged, "max_drift": args.max_drift,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    quality = {
        "tier": args.tier,
        "quality_gate": summary["quality_gate"],
        "coverage": summary["coverage"],
        "tracks": [
            {k: v for k, v in r.items() if k != "ids"} for r in records
        ],
    }
    (out / "quality_manifest.json").write_text(json.dumps(quality, indent=2) + "\n")

    print(f"build_aebersold_dataset: tier {args.tier} -> {out}")
    print(json.dumps(summary["coverage"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
