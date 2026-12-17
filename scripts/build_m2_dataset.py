"""Build the DEL5 M2 multi-part performer-coupled band dataset (staged).

This assembles the three staged training datasets of the M2 design
(``reports/del5-m2-design.md``, Decision 3), all in the project's multi-part
token layout (:class:`accompanist.tokenizer.MultiPartScore`), split by tune and
tagged synthetic/real:

* **Stage (a) -- MMA-empty-performer pretrain.** MMA renders the band (bass,
  comping piano, drums) over the standard G2 charts x 12 keys x a spread of
  tempos x many grooves, with the performer part absent, so the model learns
  harmony, form and part grammar. The chart drives per-beat ``CHORD`` and
  per-bar ``CHORUS`` tokens. Groove and MMA's ``RTime``/``RVolume``/``RSkip``
  humanise amounts are randomised per unit (the anti-overfitting limit).
* **Stage (b) -- Weimar-over-MMA performer-coupled band.** A Weimar solo is the
  performer; MMA renders the band from the solo's own chords; the band is then
  coupled to the performer (:func:`couple_band_to_performer`) so it reacts to the
  soloist, and the pair is transposed to several keys.
* **Stage (c) -- real fine-tune sources.** FiloBass (real bass), JazzSAMBA (real
  band and horn lines, giving a second melodic voice), and Groove MIDI (real drum
  feel). Aebersold tier-1 is **not** assembled: it is not available yet (issue46,
  blocked on issue44), so it is skipped and reported.

The split is the DEL1 tune-disjoint split (:mod:`accompanist.splits`), honouring
the issue47 FiloBass-verified holdout when its file is present. Only this script
launches the MMA subprocess (through :func:`accompanist.mma_render.render_chart`);
the pairing, coupling and dataset writing it calls are offline. The output goes
under ``$RUNS_DIR`` or ``$DATA_DIR`` and is never committed.

Examples::

    python scripts/build_m2_dataset.py --out "$RUNS_DIR/m2_band"
    python scripts/build_m2_dataset.py --out "$RUNS_DIR/m2_smoke" \
        --tempos 160 --limit-weimar 4 --num-keys 2 --stage-a-choruses 2 \
        --limit-filobass 4 --limit-jazzsamba 4 --limit-groove 4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.charts import (  # noqa: E402
    NOTE_NAMES,
    STANDARD_CHARTS,
    chart_to_mma,
    make_render_set,
)
from accompanist.duet import (  # noqa: E402
    SOURCE_FILOBASS,
    SOURCE_GROOVE,
    SOURCE_JAZZSAMBA,
    SOURCE_MMA,
    SOURCE_WEIMAR,
    BandPair,
    band_tokenizer_config,
    key_offsets,
    make_band_pair,
    make_band_score,
    transposed_band_pairs,
    write_band_dataset,
)
from accompanist.duet_coupling import (  # noqa: E402
    CouplingParams,
    band_coupling_stats,
    couple_band_to_performer,
)
from accompanist.mma_render import extract_parts, render_chart  # noqa: E402
from accompanist.splits import normalize_tune_title, resolve_holdout  # noqa: E402
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig, TokenType  # noqa: E402
from accompanist.weimar_chords import map_chord  # noqa: E402

# A render callable: MMA input text -> the band's per-part note streams.
RenderBand = Callable[[str], dict[str, list[Note]]]

_REGIONS = ("busy", "sparse", "medium")


def _tune_group(title: str) -> str:
    """Cross-source split group for a named tune, ``""`` when the title is empty."""
    norm = normalize_tune_title(title or "")
    return f"tune:{norm}" if norm else ""


# ---------------------------------------------------------------------------
# Offline chart / solo helpers (no MMA, no network).
# ---------------------------------------------------------------------------
def chart_chords_and_choruses(
    chart_name: str,
    key_pc: int,
    choruses: int,
    beats_per_bar: int,
) -> tuple[dict[int, str], dict[int, int], int]:
    """Per-beat chord labels and per-bar chorus indices for a rendered chart.

    Returns ``(chords, choruses_by_bar, total_beats)``: every beat of every bar
    gets the bar's chord (anticipatory ``CHORD``), each bar gets its chorus
    index, over ``choruses`` passes of the chart transposed into ``key_pc``.
    """
    chart = STANDARD_CHARTS[chart_name].transpose(key_pc)
    bars_per_chorus = chart.bars_per_chorus
    total_bars = bars_per_chorus * choruses
    chords: dict[int, str] = {}
    choruses_by_bar: dict[int, int] = {}
    for bar in range(total_bars):
        name = chart.bars[bar % bars_per_chorus].mma_name()
        for beat in range(beats_per_bar):
            chords[bar * beats_per_bar + beat] = name
        choruses_by_bar[bar] = bar // bars_per_chorus
    return chords, choruses_by_bar, total_bars * beats_per_bar


def _clip_to_beats(notes: Sequence[Note], total_beats: float) -> list[Note]:
    """Keep notes starting before ``total_beats``, clipped to end by then."""
    out: list[Note] = []
    for n in notes:
        if n.start >= total_beats:
            continue
        end = min(n.end, total_beats)
        if end > n.start:
            out.append(Note(n.pitch, n.velocity, n.start, end, n.voice))
    return out


def solo_chart(
    solo, tokenizer: Tokenizer
) -> tuple[list[Note], dict[int, str], dict[int, int], int]:
    """Melody notes, raw per-beat chord symbols, per-bar choruses and total beats."""
    config = tokenizer.config
    spb = config.steps_per_beat
    spbar = config.steps_per_bar
    bpb = config.beats_per_bar
    bar = -1
    position = 0
    raw_chords: dict[int, str] = {}
    choruses_by_bar: dict[int, int] = {}
    for tok in solo.tokens:
        if tok.type is TokenType.BAR:
            bar += 1
        elif tok.type is TokenType.POSITION:
            position = tok.value
        elif tok.type is TokenType.CHORD:
            raw_chords[(max(bar, 0) * spbar + position) // spb] = tok.value
        elif tok.type is TokenType.CHORUS:
            choruses_by_bar[max(bar, 0)] = tok.value
    melody = tokenizer.decode(list(solo.tokens))
    mel_end = max((n.end for n in melody), default=0.0)
    total_beats = max((max(raw_chords) + 1) if raw_chords else 0, math.ceil(mel_end))
    if total_beats % bpb:
        total_beats += bpb - (total_beats % bpb)
    return melody, raw_chords, choruses_by_bar, max(total_beats, bpb)


def mapped_chords(raw_chords: dict[int, str], total_beats: int) -> list[str] | None:
    """Per-beat MMA chord names, carrying the last mapped chord forward.

    A beat with no chord, or whose Weimar symbol does not map, carries the
    previous mapped chord; leading beats before the first use the first mapped
    chord. Returns ``None`` if no beat maps at all.
    """
    per_beat: list[str | None] = []
    current: str | None = None
    for beat in range(total_beats):
        symbol = raw_chords.get(beat)
        if symbol is not None:
            mapped = map_chord(symbol)
            if mapped is not None:
                current = mapped
        per_beat.append(current)
    first = next((name for name in per_beat if name is not None), None)
    if first is None:
        return None
    return [name if name is not None else first for name in per_beat]


def mma_text_from_chords(
    per_beat: Sequence[str], beats_per_bar: int, *, tempo: int, groove: str
) -> str:
    """MMA input text for a per-beat chord sequence, one bar per line."""
    lines = [f"Tempo {tempo}", f"Groove {groove}", ""]
    num_bars = len(per_beat) // beats_per_bar
    for bar in range(num_bars):
        names = per_beat[bar * beats_per_bar : (bar + 1) * beats_per_bar]
        lines.append(f"{bar + 1} " + " ".join(names))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Coupling-stats aggregation for the report.
# ---------------------------------------------------------------------------
def _empty_region_counts() -> dict[str, int]:
    return {region: 0 for region in _REGIONS}


def _new_coupling_agg() -> dict[str, dict]:
    return {}


def _accumulate_coupling(agg: dict[str, dict], stats: dict[str, dict]) -> None:
    for part, part_stats in stats.items():
        bucket = agg.setdefault(
            part,
            {
                "beats_by_region": _empty_region_counts(),
                "original_onsets_by_region": _empty_region_counts(),
                "coupled_onsets_by_region": _empty_region_counts(),
            },
        )
        for key in bucket:
            for region, count in part_stats[key].items():
                bucket[key][region] += count


def _finalise_coupling(agg: dict[str, dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for part, bucket in agg.items():
        beats = bucket["beats_by_region"]

        def per_beat(onsets: dict[str, int], beats=beats) -> dict[str, float]:
            return {
                region: (onsets[region] / beats[region]) if beats[region] else 0.0
                for region in _REGIONS
            }

        out[part] = {
            "beats_by_region": beats,
            "original_onsets_per_beat": per_beat(bucket["original_onsets_by_region"]),
            "coupled_onsets_per_beat": per_beat(bucket["coupled_onsets_by_region"]),
        }
    return out


# ---------------------------------------------------------------------------
# Stage (a): MMA-empty-performer pretrain.
# ---------------------------------------------------------------------------
def build_stage_a(
    specs: Sequence,
    config: TokenizerConfig,
    tokenizer: Tokenizer,
    render_band: RenderBand,
    *,
    min_len: int = 16,
) -> tuple[list[BandPair], dict]:
    """Render the band over each spec and build performer-empty band pairs."""
    pairs: list[BandPair] = []
    units = 0
    skipped = 0
    for spec in specs:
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
        band = render_band(mma_text)
        chords, choruses, _ = chart_chords_and_choruses(
            spec.chart, spec.key_pc, spec.choruses, config.beats_per_bar
        )
        score = make_band_score(
            {name: band.get(name, []) for name in ("bass", "piano", "drums")},
            config,
            chords=chords,
            choruses=choruses,
        )
        pair = make_band_pair(
            score,
            tokenizer,
            source=SOURCE_MMA,
            tune_id=spec.chart,
            synthetic=True,
            stage="a",
            key=spec.key,
        )
        if len(pair.ids) >= min_len:
            pairs.append(pair)
            units += 1
        else:
            skipped += 1
    return pairs, {"units": units, "skipped": skipped}


# ---------------------------------------------------------------------------
# Stage (b): Weimar-over-MMA performer-coupled band.
# ---------------------------------------------------------------------------
def build_stage_b(
    solos: Iterable,
    config: TokenizerConfig,
    tokenizer: Tokenizer,
    render_band: RenderBand,
    *,
    offsets: Sequence[int],
    tempo: int,
    groove: str,
    params: CouplingParams | None = None,
    min_len: int = 16,
    max_bars: int = 0,
) -> tuple[list[BandPair], dict]:
    """Build coupled Weimar-over-MMA band pairs, transposed to each key."""
    params = params or CouplingParams()
    bpb = config.beats_per_bar

    def key_name(offset: int) -> str:
        return NOTE_NAMES[offset % 12]

    pairs: list[BandPair] = []
    solos_used = 0
    solos_skipped = 0
    agg = _new_coupling_agg()
    for solo in solos:
        if not solo.tokens:
            solos_skipped += 1
            continue
        melody, raw_chords, choruses, total_beats = solo_chart(solo, tokenizer)
        if max_bars:
            total_beats = min(total_beats, max_bars * bpb)
        melody = _clip_to_beats(melody, total_beats)
        per_beat = mapped_chords(raw_chords, total_beats) if melody else None
        if per_beat is None:
            solos_skipped += 1
            continue
        band = render_band(mma_text_from_chords(per_beat, bpb, tempo=tempo, groove=groove))
        coupled = couple_band_to_performer(melody, band, params)
        _accumulate_coupling(agg, band_coupling_stats(melody, band, coupled, params))
        chords = {beat: per_beat[beat] for beat in range(len(per_beat))}
        score = make_band_score(
            {"performer": melody, **coupled}, config, chords=chords, choruses=choruses
        )
        tune_id = solo.title.strip().casefold() or f"melid-{solo.melid}"
        kept = 0
        for pair in transposed_band_pairs(
            score,
            tokenizer,
            source=SOURCE_WEIMAR,
            tune_id=tune_id,
            synthetic=True,
            stage="b",
            offsets=offsets,
            key_name=key_name,
            split_group=_tune_group(solo.title),
        ):
            if len(pair.ids) >= min_len:
                pairs.append(pair)
                kept += 1
        solos_used += 1 if kept else 0
        solos_skipped += 0 if kept else 1
    return pairs, {
        "solos_used": solos_used,
        "solos_skipped": solos_skipped,
        "keys_per_solo": len(offsets),
        "coupling": _finalise_coupling(agg),
    }


# ---------------------------------------------------------------------------
# Stage (c): real fine-tune sources (offline loaders, no MMA).
# ---------------------------------------------------------------------------
def filobass_band_pairs(
    tracks: Iterable, config: TokenizerConfig, tokenizer: Tokenizer, *, min_len: int = 16
) -> list[BandPair]:
    """Real bass pairs from FiloBass tracks (bass part only)."""
    pairs: list[BandPair] = []
    for track in tracks:
        if not track.notes:
            continue
        score = make_band_score({"bass": track.notes}, config)
        pair = make_band_pair(
            score,
            tokenizer,
            source=SOURCE_FILOBASS,
            tune_id=track.name,
            synthetic=False,
            stage="c",
            split_group=_tune_group(track.title),
        )
        if len(pair.ids) >= min_len:
            pairs.append(pair)
    return pairs


def groove_band_pairs(
    performances: Iterable,
    config: TokenizerConfig,
    tokenizer: Tokenizer,
    *,
    min_len: int = 16,
) -> list[BandPair]:
    """Real drum pairs from Groove MIDI performances (drums part only).

    Grouped by drummer for the split (Groove has no tune identity), matching the
    DEL1 split builder.
    """
    pairs: list[BandPair] = []
    for perf in performances:
        if not perf.notes:
            continue
        score = make_band_score({"drums": perf.notes}, config)
        pair = make_band_pair(
            score,
            tokenizer,
            source=SOURCE_GROOVE,
            tune_id=perf.id.split("/", 1)[0],
            synthetic=False,
            stage="c",
        )
        if len(pair.ids) >= min_len:
            pairs.append(pair)
    return pairs


_HORN_INSTRUMENTS = ("trumpet", "saxophone_alto", "saxophone_tenor")


def jazzsamba_band_pairs(
    tracks: Iterable, config: TokenizerConfig, tokenizer: Tokenizer, *, min_len: int = 16
) -> list[BandPair]:
    """Real band pairs from JazzSAMBA takes (horns as performer/melodic, plus bass).

    A take's AMT stems are grouped by take directory; the first horn becomes the
    performer, a second horn the melodic accompaniment voice (G1), and the bass
    its own part. A take with neither a horn nor a bass is skipped.
    """
    takes: dict[Path, dict[str, object]] = {}
    for track in tracks:
        takes.setdefault(track.midi_path.parent, {})[track.instrument] = track
    pairs: list[BandPair] = []
    for take_dir in sorted(takes, key=str):
        stems = takes[take_dir]
        horns = [stems[name] for name in _HORN_INSTRUMENTS if name in stems]
        bass = stems.get("bass")
        parts: dict[str, list[Note]] = {}
        title = ""
        if horns:
            parts["performer"] = horns[0].notes
            title = horns[0].title
            if len(horns) > 1:
                parts["melodic"] = horns[1].notes
        if bass is not None:
            parts["bass"] = bass.notes
            title = title or bass.title
        if not any(parts.values()):
            continue
        score = make_band_score(parts, config)
        pair = make_band_pair(
            score,
            tokenizer,
            source=SOURCE_JAZZSAMBA,
            tune_id=title.strip().casefold() or take_dir.name,
            synthetic=False,
            stage="c",
            split_group=_tune_group(title),
        )
        if len(pair.ids) >= min_len:
            pairs.append(pair)
    return pairs


def build_stage_c(
    data_dir: Path,
    config: TokenizerConfig,
    tokenizer: Tokenizer,
    *,
    min_len: int = 16,
    limit_filobass: int | None = None,
    limit_jazzsamba: int | None = None,
    limit_groove: int | None = None,
) -> tuple[list[BandPair], dict]:
    """Build the real-source pairs from whichever DEL1 datasets are present."""
    from accompanist.filobass import find_filobass_root, load_filobass
    from accompanist.groove import find_info_csv, load_groove
    from accompanist.jazzsamba import find_jazzsamba_root, load_jazzsamba

    pairs: list[BandPair] = []
    stats: dict = {}

    # The loaders only supply each pair's raw notes here; the builder re-fits
    # every part to the band's voice budget in ``make_band_score``, so the pair
    # ids come from the band ``tokenizer`` below, not from the loader. Let each
    # loader use its own source-appropriate default tokenizer (Groove needs more
    # than four voices for stacked kick/snare/hats/cymbals) rather than forcing
    # the 4-voice band tokenizer on it, which would reject real drum polyphony
    # while reading notes the builder then thins anyway.
    try:
        find_filobass_root(data_dir / "filobass")
    except FileNotFoundError:
        stats["filobass"] = "not present"
    else:
        tracks = list(load_filobass(data_dir / "filobass", limit=limit_filobass))
        fb = filobass_band_pairs(tracks, config, tokenizer, min_len=min_len)
        pairs.extend(fb)
        stats["filobass"] = {"tracks": len(tracks), "pairs": len(fb)}

    try:
        find_jazzsamba_root(data_dir / "jazzsamba")
    except FileNotFoundError:
        stats["jazzsamba"] = "not present"
    else:
        tracks = list(load_jazzsamba(data_dir / "jazzsamba", limit=limit_jazzsamba))
        js = jazzsamba_band_pairs(tracks, config, tokenizer, min_len=min_len)
        pairs.extend(js)
        stats["jazzsamba"] = {"stems": len(tracks), "pairs": len(js)}

    try:
        find_info_csv(data_dir / "groove")
    except FileNotFoundError:
        stats["groove"] = "not present"
    else:
        perfs = list(load_groove(data_dir / "groove", limit=limit_groove))
        gr = groove_band_pairs(perfs, config, tokenizer, min_len=min_len)
        pairs.extend(gr)
        stats["groove"] = {"performances": len(perfs), "pairs": len(gr)}

    stats["aebersold"] = "skipped: not available yet (issue46, blocked on issue44)"
    return pairs, stats


# ---------------------------------------------------------------------------
# Holdout, CLI and main.
# ---------------------------------------------------------------------------
def load_holdout_titles(path: Path) -> list[str]:
    """Verified tune titles from the issue47 holdout file (tune identities only)."""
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


def resolve_dataset_holdout(
    pairs: Sequence[BandPair], holdout_path: Path | None
) -> frozenset[str]:
    """The FiloBass-verified tune groups to force to the test split, if any."""
    if holdout_path is None or not holdout_path.is_file():
        return frozenset()
    titles = load_holdout_titles(holdout_path)
    groups = {p.split_group for p in pairs if p.split_group}
    return resolve_holdout(titles, groups)


def _default_out() -> str:
    base = os.environ.get("RUNS_DIR") or os.environ.get("DATA_DIR")
    if not base:
        raise SystemExit("set RUNS_DIR or DATA_DIR, or pass --out")
    return str(Path(base) / "m2_band")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the DEL5 M2 band dataset.")
    parser.add_argument("--out", help="output directory (default: $RUNS_DIR/m2_band)")
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("DATA_DIR"),
        help="dataset root holding the DEL1 sources (default: $DATA_DIR)",
    )
    parser.add_argument("--mma-bin", default="mma")
    parser.add_argument("--min-len", type=int, default=16)
    parser.add_argument("--max-choruses", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-stage-a", action="store_true")
    parser.add_argument("--no-stage-b", action="store_true")
    parser.add_argument("--no-stage-c", action="store_true")
    # Stage (a)/(b) rendering knobs.
    parser.add_argument(
        "--tempos", type=int, nargs="+", default=[120, 180], help="tempos to render"
    )
    parser.add_argument("--stage-a-choruses", type=int, default=2)
    parser.add_argument("--limit-weimar", type=int, default=None)
    parser.add_argument("--num-keys", type=int, default=12, help="stage (b) keys (1..12)")
    parser.add_argument("--stage-b-tempo", type=int, default=160)
    parser.add_argument("--stage-b-groove", default="Swing")
    parser.add_argument("--max-bars", type=int, default=0, help="truncate solos (0=all)")
    # Stage (c) limits.
    parser.add_argument("--limit-filobass", type=int, default=None)
    parser.add_argument("--limit-jazzsamba", type=int, default=None)
    parser.add_argument("--limit-groove", type=int, default=None)
    parser.add_argument(
        "--holdout",
        default=None,
        help="FiloBass-verified holdout JSON (default: "
        "$DATA_DIR/aebersold/filobass_verified.json if present)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.data_dir:
        raise SystemExit("set DATA_DIR or pass --data-dir")
    data_dir = Path(args.data_dir)
    config = band_tokenizer_config(max_choruses=args.max_choruses)
    tokenizer = Tokenizer(config)

    pairs: list[BandPair] = []
    stage_stats: dict = {}

    if not args.no_stage_a or not args.no_stage_b:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)

            def render_band(mma_text: str) -> dict[str, list[Note]]:
                midi = work / "band.mid"
                render_chart(mma_text, midi, mma_bin=args.mma_bin)
                return extract_parts(midi)

            if not args.no_stage_a:
                specs = make_render_set(
                    tempos=args.tempos, choruses=args.stage_a_choruses, seed=args.seed
                )
                print(f"stage (a): rendering {len(specs)} MMA band units ...")
                a_pairs, stage_stats["a"] = build_stage_a(
                    specs, config, tokenizer, render_band, min_len=args.min_len
                )
                pairs.extend(a_pairs)
                print(f"  stage (a) pairs: {len(a_pairs)}")

            if not args.no_stage_b:
                from accompanist.weimar import load_solos

                db = data_dir / "wjazzd" / "wjazzd.db"
                if not db.is_file():
                    raise SystemExit(f"weimar database not found at {db}")
                solos = load_solos(db, melids=None)
                if args.limit_weimar is not None:
                    solos = _islice(solos, args.limit_weimar)
                print("stage (b): coupling Weimar-over-MMA band pairs ...")
                b_pairs, stage_stats["b"] = build_stage_b(
                    solos,
                    config,
                    tokenizer,
                    render_band,
                    offsets=key_offsets(args.num_keys),
                    tempo=args.stage_b_tempo,
                    groove=args.stage_b_groove,
                    min_len=args.min_len,
                    max_bars=args.max_bars,
                )
                pairs.extend(b_pairs)
                print(f"  stage (b) pairs: {len(b_pairs)}")

    if not args.no_stage_c:
        print("stage (c): building real-source pairs ...")
        c_pairs, stage_stats["c"] = build_stage_c(
            data_dir,
            config,
            tokenizer,
            min_len=args.min_len,
            limit_filobass=args.limit_filobass,
            limit_jazzsamba=args.limit_jazzsamba,
            limit_groove=args.limit_groove,
        )
        pairs.extend(c_pairs)
        print(f"  stage (c) pairs: {len(c_pairs)} ({stage_stats['c']})")

    if not pairs:
        raise SystemExit("no band pairs produced; check --data-dir and stage flags")

    holdout_path = args.holdout
    if holdout_path is None:
        default_holdout = data_dir / "aebersold" / "filobass_verified.json"
        if default_holdout.is_file():
            holdout_path = default_holdout
    holdout = resolve_dataset_holdout(pairs, Path(holdout_path) if holdout_path else None)

    out = Path(args.out) if args.out else Path(_default_out())
    summary = write_band_dataset(out, pairs, config, seed=args.seed, holdout=holdout)
    summary["stages"] = stage_stats
    summary["aebersold"] = "skipped: not available yet (issue46, blocked on issue44)"
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"build_m2_dataset: wrote {out}")
    print(json.dumps(summary, indent=2))
    return 0


def _islice(iterable: Iterable, limit: int) -> list:
    out = []
    for i, item in enumerate(iterable):
        if i >= limit:
            break
        out.append(item)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
