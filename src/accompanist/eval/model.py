"""Accompanist model interface, a stub model, and checkpoint loading.

The evaluation suite asks a checkpoint to accompany each scripted performance and
measures the result. Two checkpoint formats are understood. A tiny declarative
stub (``format: accompanist-stub-v1``) plays an in-key walking bass with a swing
feel and exists to exercise the metric code without a trained model. A trained
model (``format: accompanist-model-v1``, a torch archive written by the training
runner) loads the small causal network and decodes an accompaniment part from it.
:func:`load_checkpoint` dispatches on the format: a directory carries a JSON
``meta.json`` (the stub), and a single file is the trained torch checkpoint, so a
new format slots in without changing callers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from accompanist.tokenizer import (
    Note,
    Token,
    Tokenizer,
    TokenizerConfig,
    TokenType,
    Vocabulary,
)

from .theory import Key, chord_pitch_classes

__all__ = [
    "Accompanist",
    "StubAccompanist",
    "TrainedAccompanist",
    "Checkpoint",
    "load_checkpoint",
    "save_stub_checkpoint",
    "STUB_FORMAT",
    "MODEL_FORMAT",
]

STUB_FORMAT = "accompanist-stub-v1"
# Must match accompanist.training.trainer.TRAINED_FORMAT: the trainer writes this
# format and the loader below reads it.
MODEL_FORMAT = "accompanist-model-v1"

# Dict key (not a token type) for the ids of the three events a voice slot may
# take; the only structural choice the model makes during decoding.
_EVENT_KEY = "event"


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


class TrainedAccompanist:
    """Decodes an accompaniment part from the trained causal model.

    The model is a next-token language model over the tokenizer stream. The M1
    model was trained on duet pairs that interleave the performer and the
    accompaniment on the shared grid: the performer takes the lower voice index
    (:data:`~accompanist.duet.PERFORMER_VOICE`) and so is emitted first within
    every tick, the accompaniment follows on
    :data:`~accompanist.duet.ACCOMPANIMENT_VOICE`, and the causal model predicts
    the accompaniment from the performer context. This adapter reproduces that
    stream exactly. At each tick it emits the real performer's event on the
    performer voice, asks the model for the accompaniment event on the
    accompaniment voice (restricting its logits to the ids valid for the slot),
    and rests every other voice, matching how the duet pairs were tokenised. The
    decoded accompaniment therefore depends on the performer content.

    The adapter asks the model only for the accompaniment's *content* decisions
    (whether its slot is a rest, a hold or a note, and a note's pitch, velocity
    bin and microtiming); the positional scaffold (``BAR``, ``POSITION``,
    ``VOICE``) and the performer and resting voices are filled in
    deterministically, so the generated stream is always well formed and decodes
    to grid-valid notes. :meth:`accompany` returns only the accompaniment part.

    Decoding is greedy (and so deterministic) by default; set ``greedy=False`` with
    a ``seed`` to sample at ``temperature``. The span follows the performer's
    length in whole bars (like the stub), bounded by ``max_bars`` so evaluation
    stays fast.

    ``context_window`` is how many trailing tokens the model is shown when
    choosing the next token. The model uses learned absolute positions and was
    trained on windows of ``seq_len`` tokens re-based to position 0, so it only
    learned positions ``0 .. seq_len``; feeding it a longer prefix pushes later
    tokens onto untrained positions and the choices become noise. It therefore
    defaults to the training ``seq_len`` and never exceeds ``max_seq_len``.
    """

    def __init__(
        self,
        net,
        config: TokenizerConfig,
        *,
        max_seq_len: int,
        context_window: int | None = None,
        greedy: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
        default_bars: int = 2,
        max_bars: int = 16,
    ) -> None:
        self.net = net
        self.config = config
        self.max_seq_len = max_seq_len
        window = max_seq_len if context_window is None else int(context_window)
        self.context_window = max(1, min(window, max_seq_len))
        self.greedy = greedy
        self.temperature = temperature
        self.seed = seed
        self.default_bars = default_bars
        self.max_bars = max_bars
        self._vocab = Vocabulary(config)
        self._type_ids = _type_to_ids(self._vocab)

    def _num_bars(self, performer: list[Note], config: TokenizerConfig) -> int:
        beats_per_bar = config.beats_per_bar
        if performer:
            span = max(n.end for n in performer)
            n_beats = max(beats_per_bar, int(math.ceil(span)))
        else:
            n_beats = self.default_bars * beats_per_bar
        bars = math.ceil(n_beats / beats_per_bar)
        return max(1, min(self.max_bars, bars))

    def accompany(self, performer: list[Note], config: TokenizerConfig) -> list[Note]:
        import torch

        from accompanist.duet import ACCOMPANIMENT_VOICE, PERFORMER_VOICE

        num_bars = self._num_bars(performer, config)
        spbar = config.steps_per_bar
        num_voices = config.num_voices
        performer_events = self._performer_events(performer, config)
        rest_block = (Token(TokenType.REST),)

        tokens: list[Token] = [Token(TokenType.BOS)]
        prefix: list[int] = [self._vocab.id_of(Token(TokenType.BOS))]

        def emit(tok: Token) -> None:
            tokens.append(tok)
            prefix.append(self._vocab.id_of(tok))

        def choose(ttype) -> Token:
            allowed = self._type_ids[ttype]
            chosen_id = self._pick(prefix, allowed)
            tok = self._vocab.token_of(chosen_id)
            tokens.append(tok)
            prefix.append(chosen_id)
            return tok

        generator = None
        if not self.greedy:
            generator = torch.Generator().manual_seed(self.seed)
        self._generator = generator

        self.net.eval()
        with torch.no_grad():
            for bar in range(num_bars):
                emit(Token(TokenType.BAR))
                for position in range(spbar):
                    emit(Token(TokenType.POSITION, position))
                    step = bar * spbar + position
                    for voice in range(num_voices):
                        emit(Token(TokenType.VOICE, voice))
                        if voice == PERFORMER_VOICE:
                            for tok in performer_events.get(step, rest_block):
                                emit(tok)
                        elif voice == ACCOMPANIMENT_VOICE:
                            event = choose(_EVENT_KEY)
                            if event.type is TokenType.NOTE:
                                choose(TokenType.PITCH)
                                choose(TokenType.VELOCITY)
                                choose(TokenType.MICRO)
                        else:
                            emit(Token(TokenType.REST))

        decoded = Tokenizer(config).decode(tokens)
        return [
            Note(n.pitch, n.velocity, n.start, n.end)
            for n in decoded
            if n.voice == ACCOMPANIMENT_VOICE
        ]

    def _performer_events(
        self, performer: list[Note], config: TokenizerConfig
    ) -> dict[int, tuple[Token, ...]]:
        """Map each grid step to the performer's event tokens on the performer voice.

        The performer is reduced to a single monophonic line and placed on the
        performer voice exactly as :func:`accompanist.duet.pair_ids` does for
        training, then tokenised; the per-tick event block for the performer voice
        is extracted so :meth:`accompany` can interleave it into the stream the
        model reads. Steps with no entry are a rest.
        """
        from accompanist.duet import PERFORMER_VOICE, monophonic

        placed = [
            Note(n.pitch, n.velocity, n.start, n.end, PERFORMER_VOICE)
            for n in monophonic(performer)
        ]
        if not placed:
            return {}
        stream = Tokenizer(config).encode(placed)
        spbar = config.steps_per_bar
        events: dict[int, tuple[Token, ...]] = {}
        bar_index = -1
        position = 0
        i = 0
        n = len(stream)
        while i < n:
            tok = stream[i]
            t = tok.type
            if t is TokenType.BAR:
                bar_index += 1
                i += 1
            elif t is TokenType.POSITION:
                position = tok.value
                i += 1
            elif t is TokenType.VOICE:
                j = i + 1
                if j < n and stream[j].type is TokenType.NOTE:
                    block = tuple(stream[j : j + 4])
                    j += 4
                elif j < n and stream[j].type in (TokenType.REST, TokenType.HOLD):
                    block = (stream[j],)
                    j += 1
                else:
                    block = ()
                if tok.value == PERFORMER_VOICE:
                    step = max(bar_index, 0) * spbar + position
                    events[step] = block
                i = j
            else:
                i += 1
        return events

    def _pick(self, prefix: list[int], allowed: list[int]) -> int:
        import torch

        window = prefix[-self.context_window :]
        ids = torch.tensor([window], dtype=torch.long)
        logits = self.net(ids)[0, -1, :]
        allowed_tensor = torch.tensor(allowed, dtype=torch.long)
        sub = logits.index_select(0, allowed_tensor)
        if self.greedy:
            return allowed[int(torch.argmax(sub))]
        probs = torch.softmax(sub / max(self.temperature, 1e-6), dim=-1)
        idx = int(torch.multinomial(probs, 1, generator=self._generator))
        return allowed[idx]


def _type_to_ids(vocab: Vocabulary) -> dict:
    """Map each token type to the ids carrying it, plus the event-choice set.

    The ``_EVENT_KEY`` entry holds the ids of the three events a voice slot may
    take (rest, hold, note onset), the only structural decision left to the model.
    """
    mapping: dict = {}
    for i in range(len(vocab)):
        tok = vocab.token_of(i)
        mapping.setdefault(tok.type, []).append(i)
    mapping[_EVENT_KEY] = [
        vocab.id_of(Token(TokenType.REST)),
        vocab.id_of(Token(TokenType.HOLD)),
        vocab.id_of(Token(TokenType.NOTE)),
    ]
    return mapping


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


def load_checkpoint(path: str | Path, *, context_window: int | None = None) -> Checkpoint:
    """Load a checkpoint, dispatching on its format.

    A directory holds a JSON ``meta.json`` (the declarative stub). A single file
    is a trained-model torch archive (:data:`MODEL_FORMAT`) written by the
    training runner; the runner's ``checkpoints/step_<n>.ckpt`` files are exactly
    this, so ``make eval`` can point at one directly.

    ``context_window`` overrides how many trailing tokens a trained model is shown
    when decoding (see :class:`TrainedAccompanist`); it is needed for checkpoints
    that predate the ``train_seq_len`` record. It is ignored for the stub.
    """
    path = Path(path)
    if path.is_dir():
        meta_path = path / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"no checkpoint metadata at {meta_path}")
        return _load_json_checkpoint(json.loads(meta_path.read_text()), path)
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    try:
        meta = json.loads(path.read_text())
    except (UnicodeDecodeError, ValueError):
        return _load_trained_checkpoint(path, context_window=context_window)
    return _load_json_checkpoint(meta, path.parent, meta_path=path)


def _load_json_checkpoint(
    meta: dict, base_dir: Path, meta_path: Path | None = None
) -> Checkpoint:
    fmt = meta.get("format")
    if fmt != STUB_FORMAT:
        raise NotImplementedError(
            f"unsupported checkpoint format {fmt!r}; a directory checkpoint must be "
            f"{STUB_FORMAT!r}. A trained model is a torch file in {MODEL_FORMAT!r}."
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
        path=base_dir,
    )


def _load_trained_checkpoint(
    path: Path, *, context_window: int | None = None
) -> Checkpoint:
    """Load a trained-model torch checkpoint written by the M1 trainer."""
    import torch

    from accompanist.dataset import tokenizer_config_from_dict
    from accompanist.model import CausalModel, ModelConfig

    data = torch.load(str(path), map_location="cpu", weights_only=False)
    fmt = data.get("format")
    if fmt != MODEL_FORMAT:
        raise NotImplementedError(
            f"unsupported checkpoint format {fmt!r}; this file is not a trained "
            f"model in {MODEL_FORMAT!r}."
        )
    config = tokenizer_config_from_dict(data["tokenizer"])
    model_config = ModelConfig(**data["model"])
    net = CausalModel(model_config)
    net.load_state_dict(data["state_dict"])
    net.eval()
    key = Key(**data["key"]) if data.get("key") else None
    if context_window is None:
        recorded = data.get("train_seq_len")
        context_window = int(recorded) if recorded else None
    model = TrainedAccompanist(
        net,
        config,
        max_seq_len=model_config.max_seq_len,
        context_window=context_window,
    )
    meta = {k: v for k, v in data.items() if k not in ("state_dict", "optimizer")}
    meta.pop("torch_rng", None)
    meta.pop("python_rng", None)
    return Checkpoint(
        model=model,
        config=config,
        key=key,
        chord_label=data.get("chord"),
        meta=meta,
        path=path.parent,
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
