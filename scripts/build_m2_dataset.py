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
  band and horn lines, giving a second melodic voice), Groove MIDI (real drum
  feel), and the pre-built Aebersold tier-1 charted rhythm-section set (DEL5
  lever (a): real jazz-harmony changes), folded in read-only from
  ``$DATA_DIR/aebersold/derived/dataset`` when present (``--no-aebersold`` opts
  out, absent it is skipped and reported).

The split is the DEL1 tune-disjoint split (:mod:`accompanist.splits`), honouring
the issue47 FiloBass-verified holdout. The Aebersold tier-1 set carries its own
recorded holdout groups, which are unioned into the split so its
train/validation/test assignment is reproduced and the folded set stays
tune-disjoint across sources. Only this script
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
import random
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
from accompanist.dataset import DATASET_FORMAT, tokenizer_config_to_dict  # noqa: E402
from accompanist.duet import (  # noqa: E402
    RECORDS_NAME,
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

# The pre-built Aebersold tier-1 real-pair set folded into stage (c). It is
# assembled by the Aebersold pipeline (scripts/build_aebersold_dataset.py) under
# $DATA_DIR and read here read-only; this script never writes it.
SOURCE_AEBERSOLD = "aebersold"
AEBERSOLD_DATASET_SUBPATH = Path("aebersold") / "derived" / "dataset"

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


def _expected_band_meta(config: TokenizerConfig) -> dict:
    """The band tokenizer meta a stage dataset must carry, as JSON-comparable data."""
    meta = tokenizer_config_to_dict(config)
    meta["part_names"] = list(config.part_names)
    return json.loads(json.dumps(meta))


def _read_jsonl(path: Path) -> list:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def aebersold_tier1_pairs(
    dataset_dir: Path,
    config: TokenizerConfig,
    tokenizer: Tokenizer,
    *,
    min_len: int = 16,
    splits: Sequence[str] = ("train", "validation", "test"),
) -> tuple[list[BandPair], dict]:
    """Reconstruct the pre-built Aebersold tier-1 band pairs for the stage (c) fold.

    The tier-1 set is assembled by the Aebersold pipeline under ``$DATA_DIR`` in
    the ``accompanist-idseq-v1`` band format (one directory per split, each with
    ``meta.json``, ``sequences.jsonl`` and the ``records.jsonl`` sidecar). It is
    read **read-only**: one :class:`BandPair` is reconstructed per sequence,
    keeping its ``source``/``tune_id``/``stage``/``split_group`` so the combined
    tune-disjoint split reproduces the issue47 split the tier-1 build recorded
    (train->train, validation->validation, test->test).

    The band vocabulary and ``part_names`` must match the stage (c) band config
    exactly or the folded ids would be out of range: every split's tokenizer meta
    is checked against :func:`_expected_band_meta`, and the vocabulary size
    against the stage config, and a mismatch raises :class:`ValueError` loudly.
    Returns ``(pairs, stats)`` where ``stats`` carries the per-split pair and
    token counts and the ``holdout_groups`` the tier-1 build recorded (the issue47
    FiloBass-verified groups), so the caller can force the same groups to the test
    split and keep the fold tune-disjoint across sources.
    """
    expected_meta = _expected_band_meta(config)
    expected_vocab = len(tokenizer.vocab)
    pairs: list[BandPair] = []
    per_split: dict[str, dict[str, int]] = {}
    for split in splits:
        split_dir = dataset_dir / split
        meta_path = split_dir / "meta.json"
        seq_path = split_dir / "sequences.jsonl"
        rec_path = split_dir / RECORDS_NAME
        if not meta_path.is_file() or not seq_path.is_file():
            raise ValueError(
                f"aebersold tier-1 dataset at {dataset_dir} is missing split {split!r}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tok_meta = meta.get("tokenizer")
        if tok_meta != expected_meta:
            raise ValueError(
                f"aebersold tier-1 split {split!r} tokenizer meta does not match the "
                f"stage (c) band config (part_names/vocab must be identical to fold); "
                f"got {tok_meta!r}"
            )
        rebuilt_vocab = len(Tokenizer(tokenizer_meta_to_config(tok_meta)).vocab)
        if rebuilt_vocab != expected_vocab:
            raise ValueError(
                f"aebersold tier-1 split {split!r} vocab {rebuilt_vocab} != "
                f"stage (c) band vocab {expected_vocab}"
            )
        seqs = _read_jsonl(seq_path)
        recs = _read_jsonl(rec_path) if rec_path.is_file() else [{}] * len(seqs)
        if len(seqs) != len(recs):
            raise ValueError(
                f"aebersold tier-1 split {split!r}: {len(seqs)} sequences but "
                f"{len(recs)} records"
            )
        kept = 0
        tokens = 0
        for ids, rec in zip(seqs, recs, strict=True):
            if len(ids) < min_len:
                continue
            source = rec.get("source", SOURCE_AEBERSOLD)
            if source != SOURCE_AEBERSOLD:
                raise ValueError(
                    f"aebersold tier-1 split {split!r} has a non-aebersold record "
                    f"(source {source!r}); not a tier-1 set"
                )
            pairs.append(
                BandPair(
                    ids=[int(i) for i in ids],
                    source=source,
                    tune_id=rec.get("tune_id", ""),
                    synthetic=bool(rec.get("synthetic", False)),
                    stage=rec.get("stage", "c"),
                    key=rec.get("key", ""),
                    split_group=rec.get("split_group", ""),
                )
            )
            kept += 1
            tokens += len(ids)
        per_split[split] = {"pairs": kept, "tokens": tokens}

    summary_path = dataset_dir / "summary.json"
    holdout_groups: list[str] = []
    if summary_path.is_file():
        holdout_groups = list(
            json.loads(summary_path.read_text(encoding="utf-8")).get(
                "holdout_groups", []
            )
        )
    stats = {
        "dataset": str(dataset_dir),
        "pairs": len(pairs),
        "tokens": sum(len(p.ids) for p in pairs),
        "by_prebuilt_split": per_split,
        "holdout_groups": holdout_groups,
    }
    return pairs, stats


def tokenizer_meta_to_config(meta: dict) -> TokenizerConfig:
    """Rebuild a band :class:`TokenizerConfig` from a dataset ``meta['tokenizer']``."""
    return TokenizerConfig(
        steps_per_beat=meta["steps_per_beat"],
        beats_per_bar=meta["beats_per_bar"],
        num_voices=meta["num_voices"],
        min_pitch=meta["min_pitch"],
        max_pitch=meta["max_pitch"],
        velocity_bins=meta["velocity_bins"],
        microtiming_bins=meta["microtiming_bins"],
        chord_labels=tuple(meta["chord_labels"]),
        max_choruses=meta["max_choruses"],
        ticks_per_beat=meta["ticks_per_beat"],
        part_names=tuple(meta["part_names"]),
    )


def build_stage_c(
    data_dir: Path,
    config: TokenizerConfig,
    tokenizer: Tokenizer,
    *,
    min_len: int = 16,
    limit_filobass: int | None = None,
    limit_jazzsamba: int | None = None,
    limit_groove: int | None = None,
    include_aebersold: bool = True,
    aebersold_dataset: Path | None = None,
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

    # Aebersold tier-1: the pre-built real charted rhythm-section set (DEL5 lever
    # (a)). Folded in read-only when present so the stage (c) real fine-tune has
    # real jazz-harmony changes to match; absent (e.g. in a gate with no
    # $DATA_DIR) it is skipped like any other source.
    if include_aebersold:
        aeb_dir = aebersold_dataset or (data_dir / AEBERSOLD_DATASET_SUBPATH)
        if aeb_dir.is_dir():
            aeb_pairs, stats["aebersold"] = aebersold_tier1_pairs(
                aeb_dir, config, tokenizer, min_len=min_len
            )
            pairs.extend(aeb_pairs)
        else:
            stats["aebersold"] = "not present"
    else:
        stats["aebersold"] = "disabled (--no-aebersold)"
    return pairs, stats


# ---------------------------------------------------------------------------
# Mixed fine-tune split (DEL5 lever (b): replay/mixed fine-tune).
# ---------------------------------------------------------------------------
def read_prebuilt_band_pairs(
    stage_dir: Path,
    config: TokenizerConfig,
    tokenizer: Tokenizer,
    *,
    splits: Sequence[str] = ("train", "validation", "test"),
    min_len: int = 16,
) -> dict[str, list[BandPair]]:
    """Read back the band pairs of a pre-built stage dataset, one list per split.

    Generalises the read-back :func:`aebersold_tier1_pairs` does to any band
    source so the mixed fine-tune split (DEL5 lever (b)) can recombine
    already-built ``$RUNS_DIR`` stage directories without rebuilding or
    re-rendering them. Pairs are read READ-ONLY, keeping each pair's
    ``source``/``tune_id``/``synthetic``/``stage``/``key``/``split_group`` so the
    recombination preserves the pre-built tune-disjoint split.

    Every split's tokenizer meta must equal the band config's
    (:func:`_expected_band_meta`) and its rebuilt vocabulary the stage vocab, or
    the combined ids would be out of range; a mismatch raises :class:`ValueError`
    loudly (the vocab/part-set assertion the mix requires).
    """
    expected_meta = _expected_band_meta(config)
    expected_vocab = len(tokenizer.vocab)
    out: dict[str, list[BandPair]] = {}
    for split in splits:
        split_dir = stage_dir / split
        meta_path = split_dir / "meta.json"
        seq_path = split_dir / "sequences.jsonl"
        rec_path = split_dir / RECORDS_NAME
        if not meta_path.is_file() or not seq_path.is_file():
            raise ValueError(f"stage dataset at {stage_dir} is missing split {split!r}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tok_meta = meta.get("tokenizer")
        if tok_meta != expected_meta:
            raise ValueError(
                f"stage {stage_dir} split {split!r} tokenizer meta does not match the "
                f"band config (part_names/vocab must be identical to mix); got {tok_meta!r}"
            )
        rebuilt_vocab = len(Tokenizer(tokenizer_meta_to_config(tok_meta)).vocab)
        if rebuilt_vocab != expected_vocab:
            raise ValueError(
                f"stage {stage_dir} split {split!r} vocab {rebuilt_vocab} != "
                f"band vocab {expected_vocab}"
            )
        seqs = _read_jsonl(seq_path)
        recs = _read_jsonl(rec_path) if rec_path.is_file() else [{}] * len(seqs)
        if len(seqs) != len(recs):
            raise ValueError(
                f"stage {stage_dir} split {split!r}: {len(seqs)} sequences but "
                f"{len(recs)} records"
            )
        pairs: list[BandPair] = []
        for ids, rec in zip(seqs, recs, strict=True):
            if len(ids) < min_len:
                continue
            pairs.append(
                BandPair(
                    ids=[int(i) for i in ids],
                    source=rec.get("source", ""),
                    tune_id=rec.get("tune_id", ""),
                    synthetic=bool(rec.get("synthetic", False)),
                    stage=rec.get("stage", ""),
                    key=rec.get("key", ""),
                    split_group=rec.get("split_group", ""),
                )
            )
        out[split] = pairs
    return out


def _count_by_source(pairs: Sequence[BandPair]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for pair in pairs:
        counts[pair.source] = counts.get(pair.source, 0) + 1
    return dict(sorted(counts.items()))


def _write_band_split_dir(
    split_dir: Path, split: str, pairs: Sequence[BandPair], config: TokenizerConfig
) -> None:
    """Write one ``accompanist-idseq-v1`` band split dir (meta/sequences/records).

    Mirrors the per-split layout :func:`accompanist.duet.write_band_dataset`
    emits so the M2 trainer reads it unchanged: ``meta.json`` carries the band
    tokenizer meta (``part_names`` included), ``sequences.jsonl`` the ids and
    ``records.jsonl`` the aligned sidecar.
    """
    split_dir.mkdir(parents=True, exist_ok=True)
    with (split_dir / "sequences.jsonl").open("w") as fh:
        for pair in pairs:
            fh.write(json.dumps([int(i) for i in pair.ids]) + "\n")
    meta = {
        "split": split,
        "format": DATASET_FORMAT,
        "tokenizer": _expected_band_meta(config),
        "num_sequences": len(pairs),
    }
    (split_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (split_dir / RECORDS_NAME).open("w") as fh:
        for pair in pairs:
            fh.write(
                json.dumps(
                    {
                        "source": pair.source,
                        "tune_id": pair.tune_id,
                        "synthetic": pair.synthetic,
                        "stage": pair.stage,
                        "key": pair.key,
                        "split_group": pair.split_group,
                    }
                )
                + "\n"
            )


def build_mixed_split(
    real_dir: Path,
    synth_dirs: Sequence[Path],
    out_dir: Path,
    config: TokenizerConfig,
    tokenizer: Tokenizer,
    *,
    ratio: float,
    seed: int = 0,
    min_len: int = 16,
    mix_splits: Sequence[str] = ("train", "validation"),
) -> dict:
    """Assemble the DEL5 lever-(b) replay/mixed fine-tune split under ``out_dir``.

    Interleaves ALL of the real pairs in ``real_dir`` with a seeded sample of the
    synthetic pairs in ``synth_dirs`` at ``ratio`` synthetic pairs per real pair,
    per split, preserving each source's pre-built tune-disjoint split (real
    ``train`` with synthetic ``train``, real ``validation`` with synthetic
    ``validation``), so no tune leaks across train/validation. The ``test`` split
    is the real ``real_dir`` test pairs unchanged — the mix is a training split,
    and the authoritative DEL5 re-score uses the preserved real test set, not
    this one.

    All inputs are read read-only and must share the band vocab/part set, or
    :func:`read_prebuilt_band_pairs` raises loudly. When the target synthetic
    count exceeds the unique pool the sample oversamples with replacement (the
    summary records ``synth_oversampled``); the training exposure to a source is
    its pair count in the pool, so ``ratio`` is a per-pair replay weight.
    """
    real = read_prebuilt_band_pairs(real_dir, config, tokenizer, min_len=min_len)
    synth_by_dir = [
        read_prebuilt_band_pairs(d, config, tokenizer, min_len=min_len)
        for d in synth_dirs
    ]
    rng = random.Random(seed)
    summary: dict = {
        "format": DATASET_FORMAT,
        "part_names": list(config.part_names),
        "real_dir": str(real_dir),
        "synth_dirs": [str(d) for d in synth_dirs],
        "ratio_synth_per_real": ratio,
        "seed": seed,
        "splits": {},
    }
    for split in mix_splits:
        real_pairs = list(real.get(split, []))
        synth_pool = [p for s in synth_by_dir for p in s.get(split, [])]
        n_synth = round(ratio * len(real_pairs))
        oversampled = False
        if not synth_pool or n_synth <= 0:
            sampled: list[BandPair] = []
        elif n_synth <= len(synth_pool):
            sampled = rng.sample(synth_pool, n_synth)
        else:
            sampled = list(synth_pool) + rng.choices(
                synth_pool, k=n_synth - len(synth_pool)
            )
            oversampled = True
        combined = real_pairs + sampled
        rng.shuffle(combined)
        _write_band_split_dir(out_dir / split, split, combined, config)
        real_groups = {p.split_group for p in real_pairs if p.split_group}
        synth_groups = {p.split_group for p in sampled if p.split_group}
        summary["splits"][split] = {
            "pairs": len(combined),
            "real_pairs": len(real_pairs),
            "synth_pairs": len(sampled),
            "synth_pool": len(synth_pool),
            "synth_oversampled": oversampled,
            "real_tokens": sum(len(p.ids) for p in real_pairs),
            "synth_tokens": sum(len(p.ids) for p in sampled),
            "real_by_source": _count_by_source(real_pairs),
            "synth_by_source": _count_by_source(sampled),
            "split_groups": len(real_groups | synth_groups),
        }
    if "test" in real:
        _write_band_split_dir(out_dir / "test", "test", real["test"], config)
        summary["splits"]["test"] = {
            "pairs": len(real["test"]),
            "real_pairs": len(real["test"]),
            "synth_pairs": 0,
            "note": "real test only (preserved for the next-cycle re-score)",
        }
    # Tune-disjointness: a named tune must not appear in both train and
    # validation. (Groove pairs carry no split_group and cannot leak a tune.)
    groups_by_split = {
        split: {
            p.split_group
            for src in ([real] + synth_by_dir)
            for p in src.get(split, [])
            if p.split_group
        }
        for split in mix_splits
    }
    if "train" in groups_by_split and "validation" in groups_by_split:
        leaked = groups_by_split["train"] & groups_by_split["validation"]
        if leaked:
            raise ValueError(
                f"tune(s) leak across train/validation in the mix: {sorted(leaked)}"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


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
        "--no-aebersold",
        action="store_true",
        help="do not fold the pre-built Aebersold tier-1 real set into stage (c)",
    )
    parser.add_argument(
        "--aebersold-dataset",
        default=None,
        help="pre-built Aebersold tier-1 idseq dataset dir (default: "
        "$DATA_DIR/aebersold/derived/dataset if present)",
    )
    parser.add_argument(
        "--holdout",
        default=None,
        help="FiloBass-verified holdout JSON (default: "
        "$DATA_DIR/aebersold/filobass_verified.json if present)",
    )
    # DEL5 lever (b): mixed/replay fine-tune split. --mix short-circuits the
    # stage build and instead recombines already-built $RUNS_DIR stage dirs.
    parser.add_argument(
        "--mix",
        action="store_true",
        help="build a mixed/replay fine-tune split from pre-built stage dirs "
        "(DEL5 lever (b)); ignores the stage-build flags",
    )
    parser.add_argument(
        "--mix-real",
        default=None,
        help="real-pair stage dir for --mix (default: $RUNS_DIR/m2_band_full/stage_c_aeb)",
    )
    parser.add_argument(
        "--mix-synth",
        nargs="+",
        default=None,
        help="synthetic-pair stage dir(s) to replay for --mix "
        "(default: $RUNS_DIR/m2_band_full/stage_b)",
    )
    parser.add_argument(
        "--mix-ratio",
        type=float,
        default=1.0,
        help="synthetic pairs per real pair in the mix (1.0 = 1:1 real:synthetic)",
    )
    return parser.parse_args(argv)


def _run_mix(args: argparse.Namespace) -> int:
    """Build the DEL5 lever-(b) mixed fine-tune split from pre-built stage dirs."""
    runs = os.environ.get("RUNS_DIR")
    default_base = Path(runs) / "m2_band_full" if runs else None
    real_dir = (
        Path(args.mix_real)
        if args.mix_real
        else (default_base / "stage_c_aeb" if default_base else None)
    )
    synth_dirs = (
        [Path(p) for p in args.mix_synth]
        if args.mix_synth
        else ([default_base / "stage_b"] if default_base else None)
    )
    if real_dir is None or synth_dirs is None:
        raise SystemExit("set RUNS_DIR or pass --mix-real and --mix-synth")
    if not args.out:
        if default_base is None:
            raise SystemExit("set RUNS_DIR or pass --out for the mix output")
        out = default_base / "stage_c_mix"
    else:
        out = Path(args.out)
    config = band_tokenizer_config(max_choruses=args.max_choruses)
    tokenizer = Tokenizer(config)
    summary = build_mixed_split(
        real_dir,
        synth_dirs,
        out,
        config,
        tokenizer,
        ratio=args.mix_ratio,
        seed=args.seed,
        min_len=args.min_len,
    )
    print(f"build_m2_dataset --mix: wrote {out}")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mix:
        return _run_mix(args)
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
            include_aebersold=not args.no_aebersold,
            aebersold_dataset=(
                Path(args.aebersold_dataset) if args.aebersold_dataset else None
            ),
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
    # Fold Aebersold tier-1 consistent with the issue47 tune-disjoint split the
    # tier-1 build recorded: union its recorded holdout groups so those
    # FiloBass-verified tunes (and any cross-source copy in the other stage (c)
    # sources) stay in the test split, reproducing the tier-1 train/val/test
    # assignment and keeping the folded set tune-disjoint across sources.
    aeb_stats = stage_stats.get("c", {}).get("aebersold")
    if isinstance(aeb_stats, dict) and aeb_stats.get("holdout_groups"):
        present = {p.split_group for p in pairs if p.split_group}
        holdout = holdout | (frozenset(aeb_stats["holdout_groups"]) & present)

    out = Path(args.out) if args.out else Path(_default_out())
    summary = write_band_dataset(out, pairs, config, seed=args.seed, holdout=holdout)
    summary["stages"] = stage_stats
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
