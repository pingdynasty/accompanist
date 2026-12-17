"""The training-step interface, a trainer registry, and a CPU dummy trainer.

The runner is model-agnostic: it drives any object implementing :class:`Trainer`,
checkpointing and resuming it without knowing what it holds. A model registers a
factory under a name that configs reference through ``model = "..."``. The real
model registers its own trainer in a later task; the only trainer here is a tiny
dummy that minimises a quadratic with plain gradient descent, deterministic and
fast on CPU with no torch, GPU, MPS, MIDI or network, so the whole launch /
checkpoint / resume loop can be exercised end to end.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from .config import TrainConfig

__all__ = ["Trainer", "register", "build_trainer", "DummyTrainer"]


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
