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

from .dataset import DATASET_FORMAT, write_dataset
from .splits import (
    DEFAULT_PROPORTIONS,
    DEFAULT_SEED,
    SPLITS,
    SplitProportions,
    assign_split,
)
from .tokenizer import Note, Tokenizer, TokenizerConfig

__all__ = [
    "PERFORMER_VOICE",
    "ACCOMPANIMENT_VOICE",
    "SOURCE_WEIMAR",
    "SOURCE_FILOBASS",
    "RECORDS_NAME",
    "DuetPair",
    "key_offsets",
    "transpose_notes",
    "monophonic",
    "pair_ids",
    "make_pair",
    "transposed_pairs",
    "split_pairs",
    "write_duet_dataset",
    "read_records",
]

# The performer leads each tick, the accompaniment follows: lower voice index is
# emitted first by the tokenizer, so the performer must take the lower index.
PERFORMER_VOICE = 0
ACCOMPANIMENT_VOICE = 1

SOURCE_WEIMAR = "weimar"
SOURCE_FILOBASS = "filobass"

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
