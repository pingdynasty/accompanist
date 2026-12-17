"""Bass reference statistics from the duet-pair dataset accompaniment (DEL6).

The M1 accompaniment is a bass part, so DEL4's in-key criterion needs a bass
reference rather than the melodic Weimar one. This builds that reference from the
bass side of the duet-pair dataset, reusing the shared tokenizer grid and the
existing model-free metric aggregation in
:func:`accompanist.eval.reference.source_statistics`; it defines no new metric.

Each duet pair encodes the performer and the accompaniment on two tokenizer
voices (see :mod:`accompanist.duet`). :func:`accompaniment_tokens` pulls the
accompaniment voice out of a pair's id sequence so the metrics score the bass
alone. A pair's ``records.jsonl`` entry carries a *transposition label*, not an
absolute key, so a bass line's key is recovered from the Weimar chart it was
rendered from: an untransposed pair keeps the tune's own key. Every model-free
metric depends only on pitch classes and timing, so it is invariant under
transposition; the untransposed pairs therefore already represent every distinct
bass line and the transposed copies are redundant.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from accompanist.dataset import read_dataset
from accompanist.duet import ACCOMPANIMENT_VOICE, read_records
from accompanist.tokenizer import Token, TokenizerConfig, TokenType, Vocabulary

from .reference import source_statistics
from .theory import Key

__all__ = [
    "UNTRANSPOSED_LABEL",
    "accompaniment_tokens",
    "unambiguous_keys",
    "duet_bass_statistics",
]

# build_duet_pairs labels the untransposed (offset 0) pair with the first note
# name; every other label is a transposition of the same line.
UNTRANSPOSED_LABEL = "C"


def accompaniment_tokens(
    ids: Sequence[int], vocab: Vocabulary, voice: int = ACCOMPANIMENT_VOICE
) -> list[Token]:
    """Return the token stream of one voice from a multi-voice pair id sequence.

    The ids are decoded to tokens and filtered to ``voice``: the ``BAR`` and
    ``POSITION`` scaffolding is kept so grid positions survive, and only the
    ``VOICE`` groups for ``voice`` (its rest, hold or ``NOTE`` payload) are
    retained. The result walks into onsets with
    :func:`accompanist.eval.sequences.iter_onsets` exactly as the full stream
    would for that voice alone.
    """
    tokens = vocab.decode_ids(list(ids))
    out: list[Token] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.type in (TokenType.BAR, TokenType.POSITION):
            out.append(tok)
            i += 1
        elif tok.type is TokenType.VOICE:
            j = i + 1
            group = [tok]
            if j < n and tokens[j].type is TokenType.NOTE:
                group.extend(tokens[j : j + 4])
                j += 4
            elif j < n and tokens[j].type in (TokenType.REST, TokenType.HOLD):
                group.append(tokens[j])
                j += 1
            if tok.value == voice:
                out.extend(group)
            i = j
        else:
            i += 1
    return out


def unambiguous_keys(
    raw_keys_by_title: Mapping[str, set[str]],
    parse: Callable[[str], Key | None],
) -> dict[str, Key]:
    """Map a tune title to its key, keeping only titles with one knowable key.

    ``raw_keys_by_title`` gives every raw key string seen for a title across the
    source. A title is kept only when all its solos share a single raw key that
    ``parse`` turns into a :class:`Key`; a title spanning two keys cannot be tied
    to a particular bass line from the dataset metadata alone and is dropped, so
    no bass line is scored against a guessed key.
    """
    keys: dict[str, Key] = {}
    for title, raws in raw_keys_by_title.items():
        if len(raws) != 1:
            continue
        key = parse(next(iter(raws)))
        if key is not None:
            keys[title] = key
    return keys


def duet_bass_statistics(
    dataset_dirs: Sequence[str | Path],
    tune_keys: Mapping[str, Key],
    *,
    name: str,
    kind: str = "bass",
    untransposed_label: str = UNTRANSPOSED_LABEL,
    accompaniment_voice: int = ACCOMPANIMENT_VOICE,
) -> tuple[dict, dict]:
    """Aggregate model-free statistics over the duet accompaniment bass lines.

    Reads each dataset directory (``accompanist-idseq-v1`` with a
    ``records.jsonl`` sidecar), keeps the untransposed pairs whose tune has a
    known key in ``tune_keys``, scores each one's accompaniment voice against that
    key with :func:`source_statistics`, and returns ``(stats, selection)``.
    ``stats`` carries the usual ``name``/``kind`` and per-metric summaries;
    ``selection`` reports how many bass lines were scored and how many
    untransposed pairs were skipped for want of a known key.
    """
    bass_sequences: list[list[Token]] = []
    keys: list[Key] = []
    config: TokenizerConfig | None = None
    untransposed = 0
    skipped_unknown_key = 0

    for dataset_dir in dataset_dirs:
        dataset = read_dataset(dataset_dir)
        records = read_records(dataset_dir)
        if len(records) != len(dataset.sequences):
            raise ValueError(
                f"{dataset_dir}: {len(records)} records for "
                f"{len(dataset.sequences)} sequences"
            )
        if config is None:
            config = dataset.config
        vocab = Vocabulary(dataset.config)
        for ids, record in zip(dataset.sequences, records, strict=True):
            if record.get("key") != untransposed_label:
                continue
            untransposed += 1
            key = tune_keys.get(record.get("tune_id", ""))
            if key is None:
                skipped_unknown_key += 1
                continue
            bass_sequences.append(
                accompaniment_tokens(ids, vocab, accompaniment_voice)
            )
            keys.append(key)

    if config is None:
        raise ValueError("no dataset directories given")
    if not bass_sequences:
        raise ValueError(
            "no bass lines with a known key found; cannot build a bass reference"
        )

    stats = source_statistics(bass_sequences, config, keys=keys)
    stats["name"] = name
    stats["kind"] = kind
    selection = {
        "untransposed_pairs": untransposed,
        "bass_lines_scored": len(bass_sequences),
        "skipped_unknown_key": skipped_unknown_key,
    }
    return stats, selection
