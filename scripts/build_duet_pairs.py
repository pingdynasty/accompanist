"""Build the M1 duet-pair training dataset (synthetic Weimar+MMA and real).

Synthetic pairs pair each Weimar solo (performer) with a bassline MMA renders
from that solo's own chord annotations, transposed to all 12 keys. Real pairs
pair a performer part with a bass accompaniment of the same tune; the only
symbolic bass source, FiloBass, carries the bass alone, so a real pair needs a
performer transcription of the same tune (FiloSax) that is not in ``$DATA_DIR``.
When no performer source is present, no real pairs are produced and the run
reports that; the synthetic set is written regardless.

The output is one ``accompanist-idseq-v1`` dataset directory per split with a
``records.jsonl`` sidecar tagging each pair synthetic or real (see
:mod:`accompanist.duet`). It is written under ``$RUNS_DIR`` or ``$DATA_DIR`` and
is never committed.

Only this script launches the MMA subprocess (through
:func:`accompanist.mma_render.render_chart`); the pairing and dataset writing it
calls are offline.

Examples::

    python scripts/build_duet_pairs.py --out "$RUNS_DIR/m1_duet_pairs"
    python scripts/build_duet_pairs.py --out "$RUNS_DIR/m1_duet_smoke" \
        --limit-weimar 4 --num-keys 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.charts import NOTE_NAMES  # noqa: E402
from accompanist.duet import (  # noqa: E402
    SOURCE_FILOBASS,
    SOURCE_WEIMAR,
    DuetPair,
    key_offsets,
    make_pair,
    transposed_pairs,
    write_duet_dataset,
)
from accompanist.duet_coupling import (  # noqa: E402
    CouplingParams,
    couple_bass_to_performer,
    coupling_stats,
)
from accompanist.filobass import find_filobass_root, load_filobass  # noqa: E402
from accompanist.mma_render import extract_part, render_chart  # noqa: E402
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig, TokenType  # noqa: E402
from accompanist.weimar import load_solos  # noqa: E402
from accompanist.weimar_chords import map_chord  # noqa: E402

DEFAULT_TEMPO = 160
DEFAULT_GROOVE = "Swing"


def _default_out() -> str:
    base = os.environ.get("RUNS_DIR") or os.environ.get("DATA_DIR")
    if not base:
        raise SystemExit("set RUNS_DIR or DATA_DIR, or pass --out")
    return str(Path(base) / "m1_duet_pairs")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the M1 duet-pair dataset.")
    parser.add_argument("--out", help="output directory (default: $RUNS_DIR/m1_duet_pairs)")
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("DATA_DIR"),
        help="dataset root holding filobass/ and wjazzd/ (default: $DATA_DIR)",
    )
    parser.add_argument("--limit-weimar", type=int, default=None, help="cap Weimar solos")
    parser.add_argument(
        "--num-keys", type=int, default=12, help="transpositions per synthetic solo (1..12)"
    )
    parser.add_argument("--tempo", type=int, default=DEFAULT_TEMPO)
    parser.add_argument("--groove", default=DEFAULT_GROOVE)
    parser.add_argument(
        "--max-bars",
        type=int,
        default=0,
        help="truncate both parts of a solo to this many bars (0 = whole solo)",
    )
    parser.add_argument(
        "--min-len", type=int, default=16, help="drop pairs shorter than this many ids"
    )
    parser.add_argument("--mma-bin", default="mma")
    parser.add_argument("--no-weimar", action="store_true", help="skip synthetic pairs")
    parser.add_argument("--no-filobass", action="store_true", help="skip real pairs")
    parser.add_argument(
        "--no-couple",
        action="store_true",
        help="do not couple the synthetic bass to the performer (build the "
        "performer-independent walking bass instead)",
    )
    return parser.parse_args(argv)


def melody_and_chords(
    tokens, tokenizer: Tokenizer
) -> tuple[list[Note], dict[int, str], int]:
    """Melody notes, per-beat chord labels and total beats from a solo stream."""
    config = tokenizer.config
    spb = config.steps_per_beat
    spbar = config.steps_per_bar
    bar = -1
    position = 0
    chords: dict[int, str] = {}
    max_step = 0
    for tok in tokens:
        if tok.type is TokenType.BAR:
            bar += 1
        elif tok.type is TokenType.POSITION:
            position = tok.value
            max_step = max(max_step, max(bar, 0) * spbar + position)
        elif tok.type is TokenType.CHORD:
            beat = (max(bar, 0) * spbar + position) // spb
            chords[beat] = tok.value
    notes = tokenizer.decode(list(tokens))
    for n in notes:
        max_step = max(max_step, math.ceil(n.end * spb))
    total_beats = (max_step + spb - 1) // spb
    # Round up to whole bars.
    bpb = config.beats_per_bar
    if total_beats % bpb:
        total_beats += bpb - (total_beats % bpb)
    return notes, chords, max(total_beats, bpb)


def build_mma_text(
    chords: dict[int, str],
    total_beats: int,
    config: TokenizerConfig,
    *,
    tempo: int,
    groove: str,
) -> tuple[str, int, int] | None:
    """Build MMA input for the per-beat chords; ``None`` if nothing maps.

    Returns ``(text, mapped_beats, total_beats_with_chord)``. Beats whose chord
    is absent or unmappable carry the previous mapped chord forward; leading beats
    before the first mapped chord use the first one.
    """
    bpb = config.beats_per_bar
    mapped_beats = 0
    chord_beats = 0
    per_beat: list[str | None] = []
    current: str | None = None
    for beat in range(total_beats):
        label = chords.get(beat)
        if label is not None:
            chord_beats += 1
            mapped = map_chord(label)
            if mapped is not None:
                current = mapped
                mapped_beats += 1
        per_beat.append(current)
    first = next((name for name in per_beat if name is not None), None)
    if first is None:
        return None
    per_beat = [name if name is not None else first for name in per_beat]

    lines = [f"Tempo {tempo}", f"Groove {groove}", ""]
    num_bars = total_beats // bpb
    for bar in range(num_bars):
        names = per_beat[bar * bpb : (bar + 1) * bpb]
        lines.append(f"{bar + 1} " + " ".join(names))
    return "\n".join(lines) + "\n", mapped_beats, chord_beats


def _clip_to_beats(notes: list[Note], total_beats: float) -> list[Note]:
    """Keep notes starting before ``total_beats``, clipped to end by then."""
    out: list[Note] = []
    for n in notes:
        if n.start >= total_beats:
            continue
        end = min(n.end, total_beats)
        if end <= n.start:
            continue
        out.append(Note(n.pitch, n.velocity, n.start, end, n.voice))
    return out


def render_bass_notes(
    text: str, tokenizer: Tokenizer, work: Path, *, mma_bin: str
) -> list[Note]:
    """Render MMA text to a bassline and read it back as notes."""
    midi = work / "backing.mid"
    part = work / "backing.bass.mid"
    render_chart(text, midi, mma_bin=mma_bin)
    kept = extract_part(midi, part, part="Bass")
    if kept == 0:
        raise RuntimeError("no Bass part in rendered backing; check the groove")
    return tokenizer.read_midi(part)


def build_synthetic(
    args: argparse.Namespace, tokenizer: Tokenizer
) -> tuple[list[DuetPair], dict]:
    """Build synthetic Weimar+MMA pairs and the chord-mapping coverage."""
    db = Path(args.data_dir) / "wjazzd" / "wjazzd.db"
    if not db.is_file():
        raise SystemExit(f"weimar database not found at {db}")
    offsets = key_offsets(args.num_keys)

    def key_name(offset: int) -> str:
        return NOTE_NAMES[offset % 12]

    pairs: list[DuetPair] = []
    solos_used = 0
    solos_skipped = 0
    mapped_beats = 0
    chord_beats = 0
    couple = not args.no_couple
    coupling_params = CouplingParams()
    coupled_solos = 0
    agg = {
        "beats_by_region": {"busy": 0, "sparse": 0, "medium": 0},
        "original_onsets_by_region": {"busy": 0, "sparse": 0, "medium": 0},
        "coupled_onsets_by_region": {"busy": 0, "sparse": 0, "medium": 0},
    }
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for i, solo in enumerate(load_solos(db)):
            if args.limit_weimar is not None and i >= args.limit_weimar:
                break
            if not solo.tokens:
                solos_skipped += 1
                continue
            melody, chords, total_beats = melody_and_chords(solo.tokens, tokenizer)
            if args.max_bars:
                total_beats = min(total_beats, args.max_bars * tokenizer.config.beats_per_bar)
            melody = _clip_to_beats(melody, total_beats)
            if not melody or not chords:
                solos_skipped += 1
                continue
            built = build_mma_text(
                chords, total_beats, tokenizer.config, tempo=args.tempo, groove=args.groove
            )
            if built is None:
                solos_skipped += 1
                continue
            text, mapped, total = built
            mapped_beats += mapped
            chord_beats += total
            try:
                bass = render_bass_notes(text, tokenizer, work, mma_bin=args.mma_bin)
            except RuntimeError as exc:
                print(f"  skip melid {solo.melid}: {exc}", file=sys.stderr)
                solos_skipped += 1
                continue
            if couple:
                coupled = couple_bass_to_performer(melody, bass, coupling_params)
                stats = coupling_stats(melody, bass, coupled, coupling_params)
                for key in agg:
                    for region, count in stats[key].items():
                        agg[key][region] += count
                coupled_solos += 1
                bass = coupled
            tune_id = solo.title.strip() or f"melid-{solo.melid}"
            kept_here = 0
            for pair in transposed_pairs(
                melody,
                bass,
                tokenizer,
                source=SOURCE_WEIMAR,
                tune_id=tune_id,
                synthetic=True,
                offsets=offsets,
                key_name=key_name,
            ):
                if len(pair.ids) >= args.min_len:
                    pairs.append(pair)
                    kept_here += 1
            if kept_here:
                solos_used += 1
            else:
                solos_skipped += 1
    coverage = {
        "solos_used": solos_used,
        "solos_skipped": solos_skipped,
        "keys_per_solo": len(offsets),
        "chord_beats": chord_beats,
        "mapped_chord_beats": mapped_beats,
        "coverage": (mapped_beats / chord_beats) if chord_beats else 0.0,
    }
    beats_total = sum(agg["beats_by_region"].values())

    def _per_beat(onsets: dict) -> dict:
        beats = agg["beats_by_region"]
        return {
            region: (onsets[region] / beats[region]) if beats[region] else 0.0
            for region in beats
        }

    coverage["coupling"] = {
        "enabled": couple,
        "params": {
            "window_beats": coupling_params.window_beats,
            "busy_rate": coupling_params.busy_rate,
            "sparse_rate": coupling_params.sparse_rate,
        },
        "coupled_solos": coupled_solos,
        "beats_by_region": agg["beats_by_region"],
        "beats_total": beats_total,
        "original_onsets_per_beat": _per_beat(agg["original_onsets_by_region"]),
        "coupled_onsets_per_beat": _per_beat(agg["coupled_onsets_by_region"]),
    }
    return pairs, coverage


def build_real(args: argparse.Namespace, tokenizer: Tokenizer) -> tuple[list[DuetPair], dict]:
    """Build real pairs from FiloBass bass and an aligned performer part.

    FiloBass supplies only the bass, so a real pair needs a performer
    transcription of the same tune. None is available in ``$DATA_DIR`` (FiloSax
    is gated), so the bass tracks are counted but no real pair is formed.
    """
    data_dir = Path(args.data_dir)
    try:
        find_filobass_root(data_dir)
    except FileNotFoundError:
        return [], {"bass_tracks": 0, "performer_tracks": 0, "pairs": 0}

    bass_tunes: dict[str, list[Note]] = {}
    for track in load_filobass(data_dir, tokenizer=tokenizer):
        if track.notes:
            bass_tunes[track.name] = track.notes

    # A real pair pairs a performer part of the same tune with the bass. No
    # performer transcription is available, so this mapping is empty.
    performer_tunes: dict[str, list[Note]] = {}
    pairs: list[DuetPair] = []
    for name, performer in performer_tunes.items():
        bass = bass_tunes.get(name)
        if bass is None:
            continue
        pair = make_pair(
            performer,
            bass,
            tokenizer,
            source=SOURCE_FILOBASS,
            tune_id=name,
            synthetic=False,
        )
        if len(pair.ids) >= args.min_len:
            pairs.append(pair)
    return pairs, {
        "bass_tracks": len(bass_tunes),
        "performer_tracks": len(performer_tunes),
        "pairs": len(pairs),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.data_dir:
        raise SystemExit("set DATA_DIR or pass --data-dir")
    tokenizer = Tokenizer(TokenizerConfig())

    pairs: list[DuetPair] = []
    coverage: dict = {}
    real_stats: dict = {}
    if not args.no_weimar:
        print("building synthetic Weimar+MMA pairs ...")
        syn, coverage = build_synthetic(args, tokenizer)
        pairs.extend(syn)
        print(f"  synthetic pairs: {len(syn)} ({coverage})")
    if not args.no_filobass:
        print("building real FiloBass pairs ...")
        real, real_stats = build_real(args, tokenizer)
        pairs.extend(real)
        print(f"  real pairs: {len(real)} ({real_stats})")

    if not pairs:
        raise SystemExit("no duet pairs produced; check --data-dir and sources")

    out = Path(args.out) if args.out else Path(_default_out())
    summary = write_duet_dataset(out, pairs, tokenizer.config)
    summary["chord_mapping"] = coverage
    summary["filobass"] = real_stats
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"build_duet_pairs: wrote {out}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
