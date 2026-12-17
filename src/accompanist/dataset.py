"""On-disk tokenized-id-sequence dataset the M1 trainer reads (the training contract).

The trainer consumes a *dataset directory* in a single explicit format, named
:data:`DATASET_FORMAT`. A later task's duet-pair dataset must write this same
format so the trainer can read it unchanged.

Layout (``<dataset>/``)::

    meta.json       the format marker, the tokenizer config, and sequence count
    sequences.jsonl one JSON array of integer token ids per line

``meta.json`` is::

    {
      "format": "accompanist-idseq-v1",
      "tokenizer": { ...TokenizerConfig fields... },
      "num_sequences": <int>
    }

The ``tokenizer`` block fixes the grid and vocabulary the ids were produced with,
so the trainer sizes the model's vocabulary from it (via
:class:`accompanist.tokenizer.Vocabulary`) rather than guessing. Each line of
``sequences.jsonl`` is one training example: a list of ids from
``Tokenizer.encode_ids`` / ``Vocabulary.encode_ids``, e.g. ``[3, 4, 7, 7, ...]``.
Ids must be in ``range(vocab_size)`` for that tokenizer config. Sequences may have
different lengths; the trainer windows them to its training sequence length.

Only ``meta.json`` and ``sequences.jsonl`` are read; extra keys in ``meta.json``
(for example a source tag or a train/validation/test split label) are ignored
here and may be used by other tools.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .tokenizer import TokenizerConfig

__all__ = [
    "DATASET_FORMAT",
    "IdSequenceDataset",
    "write_dataset",
    "read_dataset",
    "tokenizer_config_to_dict",
    "tokenizer_config_from_dict",
]

DATASET_FORMAT = "accompanist-idseq-v1"

_META_NAME = "meta.json"
_SEQUENCES_NAME = "sequences.jsonl"


def tokenizer_config_to_dict(config: TokenizerConfig) -> dict:
    """A JSON-serialisable view of a tokenizer config (tuples become lists)."""
    return {
        "steps_per_beat": config.steps_per_beat,
        "beats_per_bar": config.beats_per_bar,
        "num_voices": config.num_voices,
        "min_pitch": config.min_pitch,
        "max_pitch": config.max_pitch,
        "velocity_bins": config.velocity_bins,
        "microtiming_bins": config.microtiming_bins,
        "chord_labels": list(config.chord_labels),
        "max_choruses": config.max_choruses,
        "ticks_per_beat": config.ticks_per_beat,
    }


def tokenizer_config_from_dict(data: dict) -> TokenizerConfig:
    """Rebuild a tokenizer config from its JSON view (lists become tuples)."""
    fields = dict(data)
    if "chord_labels" in fields:
        fields["chord_labels"] = tuple(fields["chord_labels"])
    return TokenizerConfig(**fields)


@dataclass
class IdSequenceDataset:
    """A loaded id-sequence dataset: the sequences and their tokenizer config."""

    sequences: list[list[int]]
    config: TokenizerConfig

    def __len__(self) -> int:
        return len(self.sequences)

    @property
    def total_tokens(self) -> int:
        return sum(len(s) for s in self.sequences)


def write_dataset(
    path: str | Path,
    sequences: Iterable[Sequence[int]],
    config: TokenizerConfig,
    *,
    extra_meta: dict | None = None,
) -> Path:
    """Write ``sequences`` and ``config`` as a dataset directory. Returns the path.

    ``extra_meta`` adds keys to ``meta.json`` (for example a source tag); the
    reserved ``format``, ``tokenizer`` and ``num_sequences`` keys are always set
    here and take precedence.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path / _SEQUENCES_NAME, "w") as fh:
        for seq in sequences:
            fh.write(json.dumps([int(i) for i in seq]))
            fh.write("\n")
            count += 1
    meta: dict = dict(extra_meta or {})
    meta.update(
        format=DATASET_FORMAT,
        tokenizer=tokenizer_config_to_dict(config),
        num_sequences=count,
    )
    (path / _META_NAME).write_text(json.dumps(meta, indent=2) + "\n")
    return path


def read_dataset(path: str | Path) -> IdSequenceDataset:
    """Read a dataset directory written by :func:`write_dataset`."""
    path = Path(path)
    meta_path = path / _META_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"no dataset metadata at {meta_path}")
    meta = json.loads(meta_path.read_text())
    fmt = meta.get("format")
    if fmt != DATASET_FORMAT:
        raise ValueError(
            f"unsupported dataset format {fmt!r}; expected {DATASET_FORMAT!r}"
        )
    config = tokenizer_config_from_dict(meta.get("tokenizer", {}))
    sequences: list[list[int]] = []
    with open(path / _SEQUENCES_NAME) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            sequences.append([int(i) for i in json.loads(line)])
    return IdSequenceDataset(sequences=sequences, config=config)
