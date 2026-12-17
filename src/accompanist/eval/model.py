"""Accompanist model interface, a stub model, and checkpoint loading.

The evaluation suite asks a checkpoint to accompany each scripted performance and
measures the result. No trained model architecture exists yet, so the only
checkpoint format understood here is a tiny declarative stub (``format:
accompanist-stub-v1``) that plays an in-key walking bass with a swing feel. It
exists to exercise the metric code end to end. :func:`load_checkpoint`
dispatches on the ``format`` field, so a real (for example PyTorch) checkpoint
format slots in beside the stub without changing callers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from accompanist.tokenizer import Note, TokenizerConfig

from .theory import Key, chord_pitch_classes

__all__ = [
    "Accompanist",
    "StubAccompanist",
    "Checkpoint",
    "load_checkpoint",
    "save_stub_checkpoint",
    "STUB_FORMAT",
]

STUB_FORMAT = "accompanist-stub-v1"


class Accompanist(Protocol):
    """Produces an accompaniment part for a performer part.

    Both sides are note lists in beats. A real model will implement the same
    call, so the runner does not care whether it holds a stub or a network.
    """

    def accompany(self, performer: list[Note], config: TokenizerConfig) -> list[Note]:
        ...


@dataclass
class StubAccompanist:
    """A deterministic in-key walking bass with a fixed swing feel.

    It ignores the performer's pitches and plays chord tones of the key on each
    beat with a swung off-beat, so the model-free metrics have in-key, chord-tone
    and swinging material to measure. ``swing_offset`` is the delay of the
    off-beat eighth in beats.
    """

    key: Key
    swing_offset: float = 0.08
    bass_low: int = 36
    default_bars: int = 2

    def _bass_pitch(self, pc: int) -> int:
        pitch = pc % 12 + self.bass_low
        while pitch < self.bass_low:
            pitch += 12
        return pitch

    def accompany(self, performer: list[Note], config: TokenizerConfig) -> list[Note]:
        beats_per_bar = config.beats_per_bar
        if performer:
            span = max(n.end for n in performer)
            n_beats = max(beats_per_bar, int(math.ceil(span)))
        else:
            n_beats = self.default_bars * beats_per_bar
        # Round up to whole bars.
        if n_beats % beats_per_bar:
            n_beats += beats_per_bar - (n_beats % beats_per_bar)

        chord_pcs = sorted(chord_pitch_classes(_tonic_chord_label(self.key)))
        # Walk through root, fifth, third, fifth across the bar.
        if len(chord_pcs) >= 3:
            walk = [chord_pcs[0], chord_pcs[2], chord_pcs[1], chord_pcs[2]]
        else:
            walk = chord_pcs

        notes: list[Note] = []
        for b in range(n_beats):
            pc = walk[b % len(walk)]
            notes.append(Note(self._bass_pitch(pc), 80, float(b), b + 0.5))
            off_pc = walk[(b + 1) % len(walk)]
            start = b + 0.5 + self.swing_offset
            notes.append(Note(self._bass_pitch(off_pc), 70, start, b + 1.0))
        return notes


def _tonic_chord_label(key: Key) -> str:
    from .theory import NOTE_NAMES

    name = NOTE_NAMES[key.tonic]
    return name if key.mode == "major" else name + "m"


@dataclass
class Checkpoint:
    """A loaded checkpoint: the model plus the context the metrics need."""

    model: Accompanist
    config: TokenizerConfig
    key: Key | None = None
    chord_label: str | None = None
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def name(self) -> str:
        if self.path is not None:
            return self.path.name
        return self.meta.get("name", "checkpoint")


def _config_from_meta(meta: dict) -> TokenizerConfig:
    fields = meta.get("tokenizer", {})
    # chord_labels may arrive as a list; TokenizerConfig expects a tuple.
    if "chord_labels" in fields:
        fields = {**fields, "chord_labels": tuple(fields["chord_labels"])}
    return TokenizerConfig(**fields)


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Load a checkpoint directory, dispatching on its declared format."""
    path = Path(path)
    meta_path = path / "meta.json" if path.is_dir() else path
    if not meta_path.exists():
        raise FileNotFoundError(f"no checkpoint metadata at {meta_path}")
    meta = json.loads(meta_path.read_text())
    fmt = meta.get("format")
    if fmt != STUB_FORMAT:
        raise NotImplementedError(
            f"unsupported checkpoint format {fmt!r}; this build understands only "
            f"{STUB_FORMAT!r}. A trained-model format is added with the training runner."
        )
    config = _config_from_meta(meta)
    key = Key(**meta["key"]) if meta.get("key") else None
    chord_label = meta.get("chord")
    swing = meta.get("swing_offset", 0.08)
    if key is None:
        raise ValueError("stub checkpoint must declare a key")
    model = StubAccompanist(key=key, swing_offset=swing)
    return Checkpoint(
        model=model,
        config=config,
        key=key,
        chord_label=chord_label,
        meta=meta,
        path=path if path.is_dir() else path.parent,
    )


def save_stub_checkpoint(
    path: str | Path,
    key: Key,
    config: TokenizerConfig | None = None,
    chord: str | None = None,
    swing_offset: float = 0.08,
) -> Path:
    """Write a stub checkpoint directory. Used to build the test fixture."""
    config = config or TokenizerConfig()
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": STUB_FORMAT,
        "tokenizer": {
            "steps_per_beat": config.steps_per_beat,
            "beats_per_bar": config.beats_per_bar,
            "num_voices": config.num_voices,
        },
        "key": {"tonic": key.tonic, "mode": key.mode},
        "swing_offset": swing_offset,
    }
    if chord is not None:
        meta["chord"] = chord
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path
