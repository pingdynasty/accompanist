"""The training-step interface, a trainer registry, and a CPU dummy trainer.

The runner is model-agnostic: it drives any object implementing :class:`Trainer`,
checkpointing and resuming it without knowing what it holds. A model registers a
factory under a name that configs reference through ``model = "..."``:
:class:`M1Trainer` under ``"m1"`` (the single-stream model) and
:class:`M2Trainer` under ``"m2"`` (the multi-part band model, M1 over the band
layout with rotary positions). The :class:`DummyTrainer` under ``"dummy"``
minimises a quadratic with plain gradient descent, deterministic and fast on CPU
with no torch, GPU, MPS, MIDI or network, so the whole launch / checkpoint /
resume loop can be exercised end to end without a model.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .config import TrainConfig

__all__ = [
    "Trainer",
    "register",
    "build_trainer",
    "DummyTrainer",
    "M1Trainer",
    "M2Trainer",
    "TRAINED_FORMAT",
]

# The on-disk format of a trained-model checkpoint, shared with the evaluation
# checkpoint loader so ``make eval`` can read what the trainer saves.
TRAINED_FORMAT = "accompanist-model-v1"


class Trainer(Protocol):
    """One training run's state and the operations the runner needs.

    ``step_index`` is how many steps have run; ``total_steps`` is the target.
    ``train_step`` advances one step and returns its loss. ``save`` and ``load``
    persist and restore the whole state to one file so a run resumes exactly.
    """

    step_index: int
    total_steps: int

    def train_step(self) -> float: ...

    def save(self, path: Path) -> None: ...

    def load(self, path: Path) -> None: ...


Factory = Callable[[TrainConfig], Trainer]
_REGISTRY: dict[str, Factory] = {}


def register(name: str) -> Callable[[Factory], Factory]:
    """Register a trainer factory under a config name."""

    def decorate(factory: Factory) -> Factory:
        _REGISTRY[name] = factory
        return factory

    return decorate


def build_trainer(config: TrainConfig) -> Trainer:
    try:
        factory = _REGISTRY[config.model]
    except KeyError:
        raise ValueError(
            f"unknown model {config.model!r}; registered trainers: {sorted(_REGISTRY)}"
        ) from None
    return factory(config)


@register("dummy")
class DummyTrainer:
    """A toy trainer that minimises ``(x - target)**2`` by gradient descent.

    Deterministic from the config seed and effectively instant per step. Two
    ``extra`` knobs exist for tests only: ``step_seconds`` sleeps each step so a
    test can drive the wall-clock cap, and ``fail_at_step`` raises at a given step
    to exercise the failed-run path.
    """

    def __init__(self, config: TrainConfig) -> None:
        self.total_steps = int(config.steps)
        self.step_index = 0
        self._lr = 0.1
        self._target = 3.0
        self._x = float((int(config.seed) % 97) - 48)
        self._loss = (self._x - self._target) ** 2
        self._step_seconds = float(config.extra.get("step_seconds", 0.0))
        fail_at = config.extra.get("fail_at_step")
        self._fail_at_step = int(fail_at) if fail_at is not None else None

    def train_step(self) -> float:
        if self._fail_at_step is not None and self.step_index >= self._fail_at_step:
            raise RuntimeError(f"dummy trainer failing at step {self.step_index} as configured")
        grad = 2.0 * (self._x - self._target)
        self._x -= self._lr * grad
        self._loss = (self._x - self._target) ** 2
        self.step_index += 1
        if self._step_seconds:
            time.sleep(self._step_seconds)
        return self._loss

    def save(self, path: Path) -> None:
        payload = {"step": self.step_index, "x": self._x, "loss": self._loss}
        path.write_text(json.dumps(payload) + "\n")

    def load(self, path: Path) -> None:
        data = json.loads(Path(path).read_text())
        self.step_index = int(data["step"])
        self._x = float(data["x"])
        self._loss = float(data["loss"])


def _resolve_device(requested: str | None) -> str:
    """Pick the training device, defaulting to CPU.

    ``requested`` comes from the config (``device``) or the environment
    (``ACCOMPANIST_DEVICE``); anything falsy means CPU. MPS is used only when it
    was asked for and is actually available, so tests and gates (which never ask)
    always run on CPU; an unavailable request falls back to CPU with a note.
    """
    import torch

    choice = (requested or os.environ.get("ACCOMPANIST_DEVICE") or "cpu").lower()
    if choice == "cpu":
        return "cpu"
    if choice == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        print("m1 trainer: MPS requested but unavailable; falling back to CPU")
        return "cpu"
    if choice == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        print("m1 trainer: CUDA requested but unavailable; falling back to CPU")
        return "cpu"
    raise ValueError(f"unknown device {choice!r}; use 'cpu', 'mps' or 'cuda'")


@register("m1")
class M1Trainer:
    """Trains the small causal model on a tokenized-id-sequence dataset.

    The dataset is a directory in :data:`accompanist.dataset.DATASET_FORMAT`; its
    path comes from ``TrainConfig.extra["dataset"]`` and is expanded for
    environment variables and ``~`` (so a config may write
    ``dataset = "$RUNS_DIR/m1_dataset"``). The dataset's own tokenizer config
    fixes the vocabulary, which sizes the model, so the grid and vocabulary are
    never redefined here.

    Recognised ``extra`` keys (all optional except ``dataset``):

    - ``dataset`` (str, required): path to the dataset directory.
    - ``val_dataset`` (str): path to a held-out validation dataset directory
      (a sibling split from the same build). When set and the runner is given a
      ``val_every_steps`` cadence, the run logs periodic validation loss; unset
      (gates, tests, the from-scratch stages) it adds no work.
    - ``device`` (str): ``"cpu"`` (default), ``"mps"`` or ``"cuda"``; also read
      from ``$ACCOMPANIST_DEVICE``. Tests and gates leave it unset and run on CPU.
    - ``seq_len`` (int): training window length in tokens (default 128).
    - ``batch_size`` (int): sequences per step (default 16).
    - ``lr`` (float): AdamW learning rate (default 3e-4).
    - ``weight_decay`` (float): AdamW weight decay (default 0.01).
    - ``grad_clip`` (float): max gradient norm, 0 to disable (default 1.0).
    - ``d_model``, ``n_layers``, ``n_heads``, ``d_ff``, ``max_seq_len``,
      ``dropout``, ``position``: model dimensions and position encoding (see
      :class:`accompanist.model.ModelConfig`).
    - ``eval_key_tonic`` (int) / ``eval_key_mode`` (str): the key written into the
      saved checkpoint's meta so ``make eval`` can build scripted performances
      (default C major).

    The checkpoint :meth:`save` writes is a single torch archive in
    :data:`TRAINED_FORMAT`, holding the model dimensions, the dataset's tokenizer
    config, the eval key, the training window length (``train_seq_len``, so an
    evaluator can score the model over the same window of learned absolute
    positions it trained on), the model weights, the optimizer state and the RNG
    state. The same file is both the runner's resumable checkpoint and the
    artifact ``accompanist.eval.load_checkpoint`` reads.
    """

    def __init__(self, config: TrainConfig) -> None:
        import torch

        from accompanist.dataset import read_dataset
        from accompanist.model import ModelConfig, build_model, num_parameters
        from accompanist.tokenizer import Token, TokenType, Vocabulary

        extra = config.extra
        dataset_path = extra.get("dataset")
        if not dataset_path:
            raise ValueError("m1 trainer requires extra key 'dataset' (a dataset directory)")
        dataset_path = os.path.expanduser(os.path.expandvars(str(dataset_path)))
        dataset = read_dataset(dataset_path)
        if not dataset.sequences:
            raise ValueError(f"dataset {dataset_path} has no sequences")

        self._seed = int(config.seed)
        self.total_steps = int(config.steps)
        self.step_index = 0
        self._seq_len = int(extra.get("seq_len", 128))
        self._batch_size = int(extra.get("batch_size", 16))
        self._grad_clip = float(extra.get("grad_clip", 1.0))

        self._tokenizer_config = dataset.config
        self._tokenizer_meta = self._build_tokenizer_meta(dataset.config)
        vocab = Vocabulary(dataset.config)
        vocab_size = len(vocab)
        self._pad_id = vocab.id_of(Token(TokenType.PAD))
        self._sequences = dataset.sequences

        # Optional held-out validation split for periodic validation-loss logging
        # (the runner calls validate() when a config sets val_every_steps). The
        # split is a sibling dataset directory from the same build, so its
        # vocabulary matches; gates and tests set no val_dataset, so validate()
        # stays dormant there.
        self._val_sequences: list = []
        val_path = extra.get("val_dataset")
        if val_path:
            val_path = os.path.expanduser(os.path.expandvars(str(val_path)))
            self._val_sequences = list(read_dataset(val_path).sequences)

        self._device = _resolve_device(extra.get("device"))

        model_config = ModelConfig(
            vocab_size=vocab_size,
            d_model=int(extra.get("d_model", 256)),
            n_layers=int(extra.get("n_layers", 4)),
            n_heads=int(extra.get("n_heads", 4)),
            d_ff=int(extra.get("d_ff", 1024)),
            max_seq_len=int(extra.get("max_seq_len", 512)),
            dropout=float(extra.get("dropout", 0.0)),
            position=str(extra.get("position", "learned")),
        )
        self._model_config = model_config
        if model_config.position == "learned" and self._seq_len + 1 > model_config.max_seq_len:
            raise ValueError(
                f"seq_len={self._seq_len} plus one exceeds max_seq_len="
                f"{model_config.max_seq_len}"
            )
        self._model = build_model(model_config, seed=self._seed).to(self._device)
        self._param_count = num_parameters(self._model)
        self._optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=float(extra.get("lr", 3e-4)),
            weight_decay=float(extra.get("weight_decay", 0.01)),
        )
        self._loss = float("nan")
        self._rng = random.Random(self._seed)
        torch.manual_seed(self._seed)

        self._eval_key = {
            "tonic": int(extra.get("eval_key_tonic", 0)),
            "mode": str(extra.get("eval_key_mode", "major")),
        }

    def _build_tokenizer_meta(self, config) -> dict:
        """The tokenizer config as saved in the checkpoint, for the eval loader.

        M1's single-stream vocabulary has no ``part_names``, so the plain
        :func:`accompanist.dataset.tokenizer_config_to_dict` view is exact. The M2
        trainer overrides this to carry ``part_names`` as well.
        """
        from accompanist.dataset import tokenizer_config_to_dict

        return tokenizer_config_to_dict(config)

    @property
    def param_count(self) -> int:
        return self._param_count

    def _sample_batch(self):
        import torch

        window = self._seq_len + 1
        rows: list[list[int]] = []
        for _ in range(self._batch_size):
            seq = self._sequences[self._rng.randrange(len(self._sequences))]
            if len(seq) >= window:
                start = self._rng.randint(0, len(seq) - window)
                rows.append(list(seq[start : start + window]))
            else:
                rows.append(list(seq) + [self._pad_id] * (window - len(seq)))
        return torch.tensor(rows, dtype=torch.long, device=self._device)

    def train_step(self) -> float:
        import torch

        self._model.train()
        ids = self._sample_batch()
        logits = self._model(ids)
        logits = logits[:, :-1, :].reshape(-1, self._model_config.vocab_size)
        targets = ids[:, 1:].reshape(-1)
        loss = torch.nn.functional.cross_entropy(
            logits, targets, ignore_index=self._pad_id
        )
        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self._grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), self._grad_clip)
        self._optimizer.step()
        self.step_index += 1
        self._loss = float(loss.detach().cpu())
        return self._loss

    def validate(self) -> float | None:
        """Mean next-token cross-entropy over the held-out validation split.

        Returns ``None`` when no ``val_dataset`` was configured, so the runner
        skips logging. Deterministic and grad-free: it tiles each validation
        sequence into consecutive ``seq_len``-stride windows, averages the loss
        over the non-pad targets, and restores the model's training mode. The
        split is small (a handful of real pairs), so one call is cheap; it never
        runs in a gate (gates set no ``val_dataset``).
        """
        import torch

        if not self._val_sequences:
            return None

        window = self._seq_len + 1
        was_training = self._model.training
        self._model.eval()
        total_loss = 0.0
        total_count = 0

        def consume(rows: list[list[int]]) -> None:
            nonlocal total_loss, total_count
            if not rows:
                return
            ids = torch.tensor(rows, dtype=torch.long, device=self._device)
            logits = self._model(ids)
            logits = logits[:, :-1, :].reshape(-1, self._model_config.vocab_size)
            targets = ids[:, 1:].reshape(-1)
            loss = torch.nn.functional.cross_entropy(
                logits, targets, ignore_index=self._pad_id, reduction="sum"
            )
            total_loss += float(loss.detach().cpu())
            total_count += int((targets != self._pad_id).sum().cpu())

        try:
            with torch.no_grad():
                batch: list[list[int]] = []
                for seq in self._val_sequences:
                    if len(seq) < 2:
                        continue
                    for start in range(0, len(seq) - 1, self._seq_len):
                        chunk = list(seq[start : start + window])
                        if len(chunk) < window:
                            chunk = chunk + [self._pad_id] * (window - len(chunk))
                        batch.append(chunk)
                        if len(batch) >= self._batch_size:
                            consume(batch)
                            batch = []
                consume(batch)
        finally:
            if was_training:
                self._model.train()

        if total_count == 0:
            return None
        return total_loss / total_count

    def save(self, path: Path) -> None:
        import torch

        payload = {
            "format": TRAINED_FORMAT,
            "model": self._model_config.as_dict(),
            "tokenizer": self._tokenizer_meta,
            "key": self._eval_key,
            "step": self.step_index,
            "total_steps": self.total_steps,
            "seed": self._seed,
            "train_seq_len": self._seq_len,
            "loss": self._loss,
            "state_dict": self._model.state_dict(),
            "optimizer": self._optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "python_rng": self._rng.getstate(),
        }
        torch.save(payload, str(path))

    def load(self, path: Path) -> None:
        import torch

        data = torch.load(str(path), map_location=self._device, weights_only=False)
        self._model.load_state_dict(data["state_dict"])
        self._optimizer.load_state_dict(data["optimizer"])
        self.step_index = int(data["step"])
        self._loss = float(data.get("loss", float("nan")))
        torch_rng = data.get("torch_rng")
        if torch_rng is not None:
            torch.set_rng_state(torch_rng.to("cpu", dtype=torch.uint8))
        python_rng = data.get("python_rng")
        if python_rng is not None:
            self._rng.setstate(_as_rng_state(python_rng))


def _as_rng_state(state) -> tuple:
    """Coerce a loaded ``random`` state back to the tuple ``setstate`` expects.

    ``torch.save``/``load`` round-trips the inner tuple of ints as a list, which
    ``random.Random.setstate`` rejects, so rebuild the exact nested shape.
    """
    version, internal, gauss = state
    return (int(version), tuple(int(i) for i in internal), gauss)


@register("m2")
class M2Trainer(M1Trainer):
    """Trains the shared multi-part band model on the M2 token-id stream.

    The M2 model is the same causal transformer as M1 trained the same way, over
    the multi-part band layout that :func:`accompanist.duet.write_band_dataset`
    emits (:data:`accompanist.dataset.DATASET_FORMAT`). That dataset's tokenizer
    config carries the ``PART`` tokens, the populated ``CHORD``/``CHORUS`` ranges
    and the ``part_names``, so it sizes the model's vocabulary exactly as the M1
    trainer does -- no grid or vocabulary is redefined here. M2 differs from M1
    in two ways only, which is why it subclasses rather than copies:

    - **Rotary positions and a longer window.** The design (DEL5) uses
      ``position = "rotary"`` with ``seq_len = 1024`` so the window is bounded by
      context and memory, not by a learned absolute-position table (the DEL4
      failure mode). These are applied as defaults here and set explicitly in
      ``configs/m2.toml``; under rotary ``max_seq_len`` is only a cache/validation
      bound, so ``seq_len`` may equal it (the learned-position ``seq_len + 1 <=
      max_seq_len`` guard in :class:`M1Trainer` applies to ``"learned"`` only).
    - **The saved tokenizer config keeps ``part_names``.** The M1 checkpoint view
      drops them (an M1 field it never sets); without them the eval checkpoint
      loader would rebuild a vocabulary missing the ``PART`` tokens and every id
      would be out of range. :meth:`_build_tokenizer_meta` adds them back.

    All other knobs, checkpointing, resume and the :data:`TRAINED_FORMAT`
    artifact are inherited unchanged, so a saved M2 checkpoint loads through
    :func:`accompanist.eval.load_checkpoint` the same way an M1 one does.
    """

    _M2_DEFAULTS = {
        "position": "rotary",
        "seq_len": 1024,
        "max_seq_len": 1024,
        "batch_size": 16,
    }

    def __init__(self, config: TrainConfig) -> None:
        extra = dict(config.extra)
        for key, value in self._M2_DEFAULTS.items():
            extra.setdefault(key, value)
        super().__init__(replace(config, extra=extra))
        if not self._tokenizer_config.part_names:
            raise ValueError(
                "m2 trainer requires a multi-part band dataset whose tokenizer "
                "config declares part_names (as write_band_dataset emits); got a "
                "single-stream dataset with none"
            )

    def _build_tokenizer_meta(self, config) -> dict:
        meta = super()._build_tokenizer_meta(config)
        meta["part_names"] = list(config.part_names)
        return meta
