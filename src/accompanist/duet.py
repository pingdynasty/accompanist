"""Duet-pair encoding and dataset writing for M1 training.

A *duet pair* is one training example: a performer part and the accompaniment
(bass) part the model learns to play, encoded as a single multi-voice id
sequence on the shared tokenizer grid. The performer goes on
:data:`PERFORMER_VOICE` and the accompaniment on :data:`ACCOMPANIMENT_VOICE`; the
tokenizer emits voices in ascending index order within each grid tick, so the
performer's event precedes the accompaniment's at every tick. A causal model
therefore predicts the accompaniment from the performer context, matching how the
engine feeds live performer input at inference.

The module never renders audio, reads a database or launches a subprocess: it
works on notes already loaded by the source loaders (and, for synthetic pairs, a
bass already rendered by MMA). It writes the dataset in the trainer's
``accompanist-idseq-v1`` format, one directory per split, with a ``records.jsonl``
sidecar carrying each pair's source, tune and synthetic/real tag so the
evaluation can select the real-pair subset of a split on its own.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .charts import NOTE_NAMES
from .dataset import DATASET_FORMAT, tokenizer_config_to_dict, write_dataset
from .splits import (
    DEFAULT_PROPORTIONS,
    DEFAULT_SEED,
    SPLITS,
    SplitProportions,
    assign_split,
)
from .tokenizer import MultiPartScore, Note, Tokenizer, TokenizerConfig

__all__ = [
    "PERFORMER_VOICE",
    "ACCOMPANIMENT_VOICE",
    "SOURCE_WEIMAR",
    "SOURCE_FILOBASS",
    "SOURCE_MMA",
    "SOURCE_JAZZSAMBA",
    "SOURCE_GROOVE",
    "RECORDS_NAME",
    "BAND_PART_NAMES",
    "PERCUSSION_PARTS",
    "DEFAULT_BAND_VOICES",
    "DEFAULT_MAX_CHORUSES",
    "DuetPair",
    "BandPair",
    "key_offsets",
    "transpose_notes",
    "transpose_chord_label",
    "monophonic",
    "pair_ids",
    "make_pair",
    "transposed_pairs",
    "split_pairs",
    "write_duet_dataset",
    "read_records",
    "band_chord_labels",
    "band_tokenizer_config",
    "fit_polyphony",
    "clamp_pitches",
    "make_band_score",
    "make_band_pair",
    "transpose_score",
    "transposed_band_pairs",
    "split_band_pairs",
    "write_band_dataset",
]

# The performer leads each tick, the accompaniment follows: lower voice index is
# emitted first by the tokenizer, so the performer must take the lower index.
PERFORMER_VOICE = 0
ACCOMPANIMENT_VOICE = 1

SOURCE_WEIMAR = "weimar"
SOURCE_FILOBASS = "filobass"
SOURCE_MMA = "mma"
SOURCE_JAZZSAMBA = "jazzsamba"
SOURCE_GROOVE = "groove"

RECORDS_NAME = "records.jsonl"


@dataclass(frozen=True)
class DuetPair:
    """One duet pair ready to write: its ids and the fields the sidecar carries.

    ``ids`` is the multi-voice id sequence over the tokenizer vocabulary.
    ``source`` and ``tune_id`` drive the split (all pairs of a ``(source,
    tune_id)`` share a split). ``synthetic`` marks a Weimar+MMA pair; a real pair
    sets it ``False``. ``key`` labels the transposition, ``""`` when untransposed.
    """

    ids: list[int]
    source: str
    tune_id: str
    synthetic: bool
    key: str = ""


def key_offsets(num_keys: int = 12) -> list[int]:
    """Semitone offsets for ``num_keys`` transpositions, nearest to the original.

    Offsets are ``0, 1, 2, ... 6, -5, ... -1`` so the first is the original key
    and the rest stay within half an octave, limiting how far notes are folded
    back into the pitch range.
    """
    if not 1 <= num_keys <= 12:
        raise ValueError("num_keys must be between 1 and 12")
    return [k if k <= 6 else k - 12 for k in range(num_keys)]


def transpose_notes(
    notes: Sequence[Note], semitones: int, config: TokenizerConfig
) -> list[Note]:
    """Transpose notes by ``semitones``, folding by octaves to stay in range.

    A transposed pitch outside ``[min_pitch, max_pitch]`` is moved by whole
    octaves until it fits, which preserves its pitch class. The pitch range spans
    more than an octave, so a fit always exists.
    """
    lo, hi = config.min_pitch, config.max_pitch
    out: list[Note] = []
    for n in notes:
        pitch = n.pitch + semitones
        while pitch < lo:
            pitch += 12
        while pitch > hi:
            pitch -= 12
        out.append(Note(pitch, n.velocity, n.start, n.end, n.voice))
    return out


def monophonic(notes: Sequence[Note]) -> list[Note]:
    """Reduce notes to a single non-overlapping line on one voice.

    Notes are ordered by onset; a note sharing an onset with the one kept before
    it is dropped, and each note is clipped so it ends no later than the next
    begins. This keeps a part inside one tokenizer voice without silent overwrites.
    """
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    deduped: list[Note] = []
    for n in ordered:
        if deduped and n.start - deduped[-1].start < 1e-9:
            continue
        deduped.append(n)
    out: list[Note] = []
    for i, n in enumerate(deduped):
        end = n.end
        if i + 1 < len(deduped):
            end = min(end, deduped[i + 1].start)
        if end <= n.start:
            end = n.start + 1e-6
        out.append(Note(n.pitch, n.velocity, n.start, end, n.voice))
    return out


def _place(notes: Sequence[Note], voice: int) -> list[Note]:
    return [Note(n.pitch, n.velocity, n.start, n.end, voice) for n in notes]


def pair_ids(
    performer: Sequence[Note],
    accompaniment: Sequence[Note],
    tokenizer: Tokenizer,
    *,
    performer_voice: int = PERFORMER_VOICE,
    accompaniment_voice: int = ACCOMPANIMENT_VOICE,
) -> list[int]:
    """Encode a performer part and an accompaniment part as one id sequence.

    Each part is first reduced to a single monophonic voice, then placed on its
    tokenizer voice and encoded together. The tokenizer emits the lower voice
    index first within each tick, so ``performer_voice < accompaniment_voice``
    puts the performer ahead of the accompaniment at every tick.
    """
    if performer_voice >= accompaniment_voice:
        raise ValueError("performer_voice must be below accompaniment_voice")
    notes = _place(monophonic(performer), performer_voice) + _place(
        monophonic(accompaniment), accompaniment_voice
    )
    return tokenizer.vocab.encode_ids(tokenizer.encode(notes))


def make_pair(
    performer: Sequence[Note],
    accompaniment: Sequence[Note],
    tokenizer: Tokenizer,
    *,
    source: str,
    tune_id: str,
    synthetic: bool,
    key: str = "",
) -> DuetPair:
    """Build one :class:`DuetPair` from a performer part and an accompaniment."""
    ids = pair_ids(performer, accompaniment, tokenizer)
    return DuetPair(
        ids=ids, source=source, tune_id=tune_id, synthetic=synthetic, key=key
    )


def transposed_pairs(
    performer: Sequence[Note],
    accompaniment: Sequence[Note],
    tokenizer: Tokenizer,
    *,
    source: str,
    tune_id: str,
    synthetic: bool,
    offsets: Iterable[int],
    key_name,
) -> Iterator[DuetPair]:
    """Yield one duet pair per transposition offset.

    Both parts are transposed together by each offset so performer and
    accompaniment stay in the same key. ``key_name`` maps an offset to a key
    label for the pair.
    """
    config = tokenizer.config
    for offset in offsets:
        p = transpose_notes(performer, offset, config)
        a = transpose_notes(accompaniment, offset, config)
        yield make_pair(
            p,
            a,
            tokenizer,
            source=source,
            tune_id=tune_id,
            synthetic=synthetic,
            key=key_name(offset),
        )


def split_pairs(
    pairs: Iterable[DuetPair],
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
) -> dict[str, list[DuetPair]]:
    """Partition pairs into the three splits, grouping by ``(source, tune_id)``.

    Uses the DEL1 split-by-tune assignment, so every pair of a tune (including
    all its transpositions) lands in one split and no tune straddles splits.
    """
    out: dict[str, list[DuetPair]] = {name: [] for name in SPLITS}
    cache: dict[tuple[str, str], str] = {}
    for pair in pairs:
        key = (pair.source, pair.tune_id)
        split = cache.get(key)
        if split is None:
            split = assign_split(
                pair.source, pair.tune_id, seed=seed, proportions=proportions
            )
            cache[key] = split
        out[split].append(pair)
    return out


def _write_records(path: Path, pairs: Sequence[DuetPair]) -> None:
    with path.open("w") as fh:
        for pair in pairs:
            fh.write(
                json.dumps(
                    {
                        "source": pair.source,
                        "tune_id": pair.tune_id,
                        "synthetic": pair.synthetic,
                        "key": pair.key,
                    }
                )
                + "\n"
            )


def write_duet_dataset(
    out_dir: str | Path,
    pairs: Iterable[DuetPair],
    config: TokenizerConfig,
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
) -> dict:
    """Write the split duet dataset and return a summary.

    Layout under ``out_dir`` is one ``accompanist-idseq-v1`` directory per split
    (``train/``, ``validation/``, ``test/``), each holding the trainer's
    ``meta.json`` and ``sequences.jsonl`` plus a ``records.jsonl`` sidecar whose
    lines align with ``sequences.jsonl``. A top-level ``summary.json`` records the
    per-split and per-source/tag counts.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_split = split_pairs(pairs, seed=seed, proportions=proportions)

    summary: dict = {"format": DATASET_FORMAT, "splits": {}}
    for split in SPLITS:
        split_pairs_list = by_split[split]
        split_dir = out_dir / split
        synthetic = sum(1 for p in split_pairs_list if p.synthetic)
        real = len(split_pairs_list) - synthetic
        per_source: dict[str, int] = {}
        tunes: set[tuple[str, str]] = set()
        for p in split_pairs_list:
            per_source[p.source] = per_source.get(p.source, 0) + 1
            tunes.add((p.source, p.tune_id))
        write_dataset(
            split_dir,
            [p.ids for p in split_pairs_list],
            config,
            extra_meta={
                "split": split,
                "synthetic_pairs": synthetic,
                "real_pairs": real,
            },
        )
        _write_records(split_dir / RECORDS_NAME, split_pairs_list)
        summary["splits"][split] = {
            "pairs": len(split_pairs_list),
            "synthetic_pairs": synthetic,
            "real_pairs": real,
            "tunes": len(tunes),
            "tokens": sum(len(p.ids) for p in split_pairs_list),
            "by_source": dict(sorted(per_source.items())),
        }
    totals = {
        "pairs": sum(s["pairs"] for s in summary["splits"].values()),
        "synthetic_pairs": sum(
            s["synthetic_pairs"] for s in summary["splits"].values()
        ),
        "real_pairs": sum(s["real_pairs"] for s in summary["splits"].values()),
        "tokens": sum(s["tokens"] for s in summary["splits"].values()),
    }
    summary["totals"] = totals
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def read_records(split_dir: str | Path) -> list[dict]:
    """Read a split's ``records.jsonl`` sidecar, one dict per sequence in order."""
    path = Path(split_dir) / RECORDS_NAME
    records: list[dict] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Milestone 2: multi-part performer-coupled band pairs.
# ---------------------------------------------------------------------------
#
# A *band pair* is the M1 duet generalised to the M2 multi-part layout
# (:class:`accompanist.tokenizer.MultiPartScore`): a performer part plus the
# accompaniment band -- bass, comping piano, drums and an optional second
# melodic voice -- encoded as one id stream over the band tokenizer vocabulary,
# with per-beat ``CHORD`` and per-bar ``CHORUS`` carrying the chart and form.
# Part order is fixed by the tokenizer (performer first), so a causal model still
# predicts the accompaniment from the performer context. Like the duet builder,
# this module never renders audio, reads a database or launches a subprocess: it
# works on notes already loaded by the source loaders (and, for the synthetic
# stages, a band already rendered by MMA in the build script).

# The band parts, in the layout's fixed emit order; "melodic" is the optional
# G1 second melodic voice. Percussion parts carry no pitch class, so
# transposition leaves them untouched.
BAND_PART_NAMES: tuple[str, ...] = ("performer", "bass", "piano", "drums", "melodic")
PERCUSSION_PARTS: tuple[str, ...] = ("drums",)
DEFAULT_BAND_VOICES = 4
DEFAULT_MAX_CHORUSES = 16

# Every chord quality a ``CHORD`` label can carry: the standard-chart qualities
# and every base quality ``weimar_chords.map_chord`` emits, plus the bare root
# (""). ``band_chord_labels`` crosses these with the 12 roots so a mapped chord,
# in any key, is always in the vocabulary and stays in it after transposition.
_CHORD_QUALITIES: tuple[str, ...] = (
    "",
    "6",
    "7",
    "m",
    "m6",
    "m7",
    "m7b5",
    "maj7",
    "dim",
    "dim7",
    "aug",
    "sus4",
)


def band_chord_labels() -> tuple[str, ...]:
    """Every MMA chord label the band layout's ``CHORD`` tokens may carry."""
    return tuple(
        f"{root}{quality}" for root in NOTE_NAMES for quality in _CHORD_QUALITIES
    )


def band_tokenizer_config(
    *,
    num_voices: int = DEFAULT_BAND_VOICES,
    max_choruses: int = DEFAULT_MAX_CHORUSES,
    part_names: Sequence[str] = BAND_PART_NAMES,
    chord_labels: Sequence[str] | None = None,
) -> TokenizerConfig:
    """The tokenizer config for the M2 band layout (parts, chords, choruses).

    ``num_voices`` is the maximum voices in any one part (Decision 2: 4), not the
    sum over parts. ``chord_labels`` defaults to :func:`band_chord_labels` so any
    chart or Weimar chord, in any key, is representable; ``max_choruses`` bounds
    the ``CHORUS`` range (chorus indices beyond it are clamped by
    :func:`make_band_score`).
    """
    return TokenizerConfig(
        num_voices=num_voices,
        part_names=tuple(part_names),
        chord_labels=(
            tuple(chord_labels) if chord_labels is not None else band_chord_labels()
        ),
        max_choruses=max_choruses,
    )


def transpose_chord_label(label: str, semitones: int) -> str:
    """Transpose an MMA chord label's root by ``semitones``, keeping its quality.

    Roots are the flat spellings in :data:`accompanist.charts.NOTE_NAMES`; a
    label whose root is unrecognised is returned unchanged.
    """
    if not label:
        return label
    if len(label) >= 2 and label[:2] in NOTE_NAMES:
        root, quality = label[:2], label[2:]
    elif label[:1] in NOTE_NAMES:
        root, quality = label[:1], label[1:]
    else:
        return label
    pc = (NOTE_NAMES.index(root) + semitones) % 12
    return f"{NOTE_NAMES[pc]}{quality}"


def fit_polyphony(notes: Sequence[Note], num_voices: int) -> list[Note]:
    """Drop notes whose onset finds every voice still busy.

    Packs notes greedily by the tokenizer's own rule (onset, then pitch),
    assigning each to the first free voice and dropping it when none is free, so
    what remains fits ``num_voices`` and the tokenizer's voice assignment then
    succeeds. This caps a polyphonic part -- comping piano, or drums kept at the
    band's 4-voice budget rather than Groove's 8 -- without a separate reducer.
    """
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    voice_free_at = [float("-inf")] * max(num_voices, 1)
    kept: list[Note] = []
    for n in ordered:
        for v in range(len(voice_free_at)):
            if n.start >= voice_free_at[v] - 1e-9:
                voice_free_at[v] = n.end
                kept.append(n)
                break
    return kept


def clamp_pitches(notes: Sequence[Note], config: TokenizerConfig) -> list[Note]:
    """Clamp each note's pitch into the tokenizer range so encoding never fails."""
    out: list[Note] = []
    for n in notes:
        pitch = max(config.min_pitch, min(config.max_pitch, n.pitch))
        out.append(
            n if pitch == n.pitch else Note(pitch, n.velocity, n.start, n.end, n.voice)
        )
    return out


def _prepare_part(notes: Sequence[Note], config: TokenizerConfig) -> list[Note]:
    """Make a part's notes safe to encode: drop empties, clamp, fit polyphony."""
    cleaned = [
        Note(n.pitch, n.velocity, n.start, n.end, 0) for n in notes if n.end > n.start
    ]
    return fit_polyphony(clamp_pitches(cleaned, config), config.num_voices)


def _clamp_choruses(choruses: dict[int, int], max_choruses: int) -> dict[int, int]:
    if max_choruses <= 0:
        return {}
    return {
        int(bar): max(0, min(int(idx), max_choruses - 1))
        for bar, idx in choruses.items()
    }


@dataclass(frozen=True)
class BandPair:
    """One multi-part band pair ready to write: its ids and the sidecar fields.

    ``ids`` is the id sequence from :meth:`Tokenizer.encode_parts_ids`.
    ``stage`` is the DEL5 training stage (``"a"``/``"b"``/``"c"``); ``source``,
    ``tune_id`` and ``split_group`` drive the tune-disjoint split (a set
    ``split_group`` groups the same tune across sources, as in
    :mod:`accompanist.splits`). ``synthetic`` marks a synthetic pair; ``key``
    labels the transposition, ``""`` when untransposed.
    """

    ids: list[int]
    source: str
    tune_id: str
    synthetic: bool
    stage: str
    key: str = ""
    split_group: str = ""


def make_band_score(
    parts: dict[str, Sequence[Note]],
    config: TokenizerConfig,
    *,
    chords: dict[int, str] | None = None,
    choruses: dict[int, int] | None = None,
) -> MultiPartScore:
    """Assemble a :class:`MultiPartScore` from raw per-part notes.

    Each part's notes are reset to one stream, clamped into the pitch range and
    reduced to ``config.num_voices`` voices; an empty part is dropped (the layout
    treats an absent part as silent). ``chords`` maps an absolute beat to an MMA
    chord label and ``choruses`` an absolute bar to a chorus index (clamped into
    the ``CHORUS`` range). A part name outside ``config.part_names`` is rejected.
    """
    for name in parts:
        if name not in config.part_names:
            raise ValueError(f"unknown part {name!r}; not in part_names")
    prepared: dict[str, list[Note]] = {}
    for name in config.part_names:
        notes = parts.get(name)
        if not notes:
            continue
        cleaned = _prepare_part(list(notes), config)
        if cleaned:
            prepared[name] = cleaned
    return MultiPartScore(
        parts=prepared,
        chords={int(b): lbl for b, lbl in (chords or {}).items()},
        choruses=_clamp_choruses(choruses or {}, config.max_choruses),
    )


def make_band_pair(
    score: MultiPartScore,
    tokenizer: Tokenizer,
    *,
    source: str,
    tune_id: str,
    synthetic: bool,
    stage: str,
    key: str = "",
    split_group: str = "",
) -> BandPair:
    """Encode a :class:`MultiPartScore` into a :class:`BandPair`."""
    ids = tokenizer.encode_parts_ids(score)
    return BandPair(
        ids=ids,
        source=source,
        tune_id=tune_id,
        synthetic=synthetic,
        stage=stage,
        key=key,
        split_group=split_group,
    )


def transpose_score(
    score: MultiPartScore,
    semitones: int,
    config: TokenizerConfig,
    *,
    percussion_parts: Sequence[str] = PERCUSSION_PARTS,
) -> MultiPartScore:
    """Transpose a score by ``semitones``: pitched parts and chords move, drums stay.

    The pitched parts (everything not in ``percussion_parts``) and the chord
    labels transpose together so the band stays in one key; percussion parts keep
    their General-MIDI note numbers, since a drum hit has no pitch class.
    """
    parts: dict[str, list[Note]] = {}
    for name, notes in score.parts.items():
        if name in percussion_parts:
            parts[name] = list(notes)
        else:
            parts[name] = transpose_notes(notes, semitones, config)
    chords = {
        beat: transpose_chord_label(label, semitones)
        for beat, label in score.chords.items()
    }
    return MultiPartScore(parts=parts, chords=chords, choruses=dict(score.choruses))


def transposed_band_pairs(
    score: MultiPartScore,
    tokenizer: Tokenizer,
    *,
    source: str,
    tune_id: str,
    synthetic: bool,
    stage: str,
    offsets: Iterable[int],
    key_name,
    split_group: str = "",
) -> Iterator[BandPair]:
    """Yield one band pair per transposition offset (drums held fixed)."""
    for offset in offsets:
        transposed = transpose_score(score, offset, tokenizer.config)
        yield make_band_pair(
            transposed,
            tokenizer,
            source=source,
            tune_id=tune_id,
            synthetic=synthetic,
            stage=stage,
            key=key_name(offset),
            split_group=split_group,
        )


def split_band_pairs(
    pairs: Iterable[BandPair],
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
    holdout: frozenset[str] = frozenset(),
) -> dict[str, list[BandPair]]:
    """Partition band pairs into the three splits, grouping by tune.

    Uses the DEL1 split-by-tune assignment (:func:`accompanist.splits.assign_split`)
    keyed on each pair's ``(source, tune_id, split_group)``, so every pair of a
    tune -- all its transpositions, and the same tune across sources when
    ``split_group`` is set -- shares a split, and any group in ``holdout`` is
    forced to ``test``.
    """
    out: dict[str, list[BandPair]] = {name: [] for name in SPLITS}
    cache: dict[tuple[str, str, str], str] = {}
    for pair in pairs:
        key = (pair.source, pair.tune_id, pair.split_group)
        split = cache.get(key)
        if split is None:
            split = assign_split(
                pair.source,
                pair.tune_id,
                split_group=pair.split_group,
                seed=seed,
                proportions=proportions,
                holdout=holdout,
            )
            cache[key] = split
        out[split].append(pair)
    return out


def _band_tokenizer_meta(config: TokenizerConfig) -> dict:
    """A JSON view of the band tokenizer config, carrying ``part_names`` too.

    :func:`accompanist.dataset.tokenizer_config_to_dict` drops ``part_names``
    (an M1 field it never sets), so the band writer adds it; without it the
    trainer would rebuild a vocabulary missing the ``PART`` tokens and every id
    would be out of range.
    """
    meta = tokenizer_config_to_dict(config)
    meta["part_names"] = list(config.part_names)
    return meta


def _write_band_records(path: Path, pairs: Sequence[BandPair]) -> None:
    with path.open("w") as fh:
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


def _count_by(pairs: Sequence[BandPair], attr: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for pair in pairs:
        value = getattr(pair, attr)
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _split_summary(pairs: Sequence[BandPair]) -> dict:
    synthetic = sum(1 for p in pairs if p.synthetic)
    tunes = {(p.source, p.tune_id) for p in pairs}
    return {
        "pairs": len(pairs),
        "synthetic_pairs": synthetic,
        "real_pairs": len(pairs) - synthetic,
        "tunes": len(tunes),
        "tokens": sum(len(p.ids) for p in pairs),
        "by_source": _count_by(pairs, "source"),
        "by_stage": _count_by(pairs, "stage"),
    }


def write_band_dataset(
    out_dir: str | Path,
    pairs: Iterable[BandPair],
    config: TokenizerConfig,
    *,
    seed: int = DEFAULT_SEED,
    proportions: SplitProportions = DEFAULT_PROPORTIONS,
    holdout: frozenset[str] = frozenset(),
) -> dict:
    """Write the split band dataset and return a summary.

    Layout mirrors :func:`write_duet_dataset`: one ``accompanist-idseq-v1``
    directory per split, each with ``meta.json`` (carrying the full band
    tokenizer config, ``part_names`` included), ``sequences.jsonl`` and a
    ``records.jsonl`` sidecar aligned with it. A top-level ``summary.json``
    records per-split counts and a stage x source x split breakdown.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(pairs)
    by_split = split_band_pairs(
        pairs, seed=seed, proportions=proportions, holdout=holdout
    )
    tokenizer_meta = _band_tokenizer_meta(config)

    summary: dict = {
        "format": DATASET_FORMAT,
        "part_names": list(config.part_names),
        "splits": {},
    }
    stage_source_split: dict[str, dict[str, dict[str, int]]] = {}
    for split in SPLITS:
        items = by_split[split]
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        with (split_dir / "sequences.jsonl").open("w") as fh:
            for pair in items:
                fh.write(json.dumps([int(i) for i in pair.ids]) + "\n")
        meta = {
            "split": split,
            "format": DATASET_FORMAT,
            "tokenizer": tokenizer_meta,
            "num_sequences": len(items),
        }
        (split_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        _write_band_records(split_dir / RECORDS_NAME, items)
        summary["splits"][split] = _split_summary(items)
        for pair in items:
            stage_source_split.setdefault(pair.stage, {}).setdefault(
                pair.source, {name: 0 for name in SPLITS}
            )[split] += 1

    summary["totals"] = {
        "pairs": sum(s["pairs"] for s in summary["splits"].values()),
        "synthetic_pairs": sum(
            s["synthetic_pairs"] for s in summary["splits"].values()
        ),
        "real_pairs": sum(s["real_pairs"] for s in summary["splits"].values()),
        "tokens": sum(s["tokens"] for s in summary["splits"].values()),
    }
    summary["by_stage_source_split"] = stage_source_split
    summary["holdout_groups"] = sorted(holdout)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
