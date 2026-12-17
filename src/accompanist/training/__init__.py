"""Training runner for the accompanist model.

A training run is launched detached (``make train``) and waited on (``make
train-wait``) so it outlives a single agent tool call and the Worker session that
started it, stopping at a wall-clock cap with a resumable checkpoint under
``$RUNS_DIR/<run-id>/``. A GPU lock keeps one run going at a time. The runner is
model-agnostic: it drives any registered :class:`Trainer`, and the only trainer
here is a tiny CPU dummy. The real model and its configs come in a later task.
"""

from __future__ import annotations

from .config import TrainConfig
from .runner import RunPaths, read_status, run_training
from .trainer import (
    TRAINED_FORMAT,
    DummyTrainer,
    M1Trainer,
    Trainer,
    build_trainer,
    register,
)

__all__ = [
    "TrainConfig",
    "RunPaths",
    "run_training",
    "read_status",
    "Trainer",
    "DummyTrainer",
    "M1Trainer",
    "TRAINED_FORMAT",
    "build_trainer",
    "register",
]
