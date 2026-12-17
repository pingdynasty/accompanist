"""The training loop: run directory layout, checkpoints, the cap, and resume.

This runs inside the detached worker process. It is model-agnostic (it drives a
:class:`~accompanist.training.trainer.Trainer`) and takes no part in launching or
locking, so it can also be called directly in tests with an injected clock.

Run directory (``$RUNS_DIR/<run-id>/``):

- ``status.json``  the run's state, rewritten as it progresses
- ``pid``          the detached process's pid (written by the launcher)
- ``train.log``    the process's stdout and stderr (written by the launcher)
- ``metrics.json`` the loss per step, carried across resumes
- ``checkpoints/`` ``step_<n>.ckpt`` files; the highest ``n`` is the latest

The run checkpoints every :data:`CHECKPOINT_MINUTES` minutes, stops and
checkpoints when it reaches ``max_minutes`` (a clean, resumable finish), and
checkpoints once more when it completes all steps. ``--resume`` loads the latest
checkpoint and continues from there.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .config import TrainConfig
from .trainer import build_trainer

__all__ = [
    "CHECKPOINT_MINUTES",
    "RunPaths",
    "run_training",
    "read_status",
    "latest_checkpoint",
    "COMPLETE",
    "CAPPED",
    "FAILED",
]

CHECKPOINT_MINUTES = 10.0

COMPLETE = "complete"
CAPPED = "capped"
FAILED = "failed"

_CKPT_RE = re.compile(r"step_(\d+)\.ckpt$")


@dataclass
class RunPaths:
    """The files and directories of one run, derived from its root."""

    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    @property
    def status(self) -> Path:
        return self.root / "status.json"

    @property
    def pid(self) -> Path:
        return self.root / "pid"

    @property
    def log(self) -> Path:
        return self.root / "train.log"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics.json"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"


def latest_checkpoint(paths: RunPaths) -> Path | None:
    """The checkpoint with the highest step number, or None if there are none."""
    ckpt_dir = paths.checkpoints
    if not ckpt_dir.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for entry in ckpt_dir.iterdir():
        match = _CKPT_RE.search(entry.name)
        if not match:
            continue
        step = int(match.group(1))
        if best is None or step > best[0]:
            best = (step, entry)
    return best[1] if best else None


def read_status(paths: RunPaths) -> dict | None:
    try:
        return json.loads(paths.status.read_text())
    except FileNotFoundError:
        return None


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_metrics(paths: RunPaths, metrics: list[dict]) -> None:
    final = metrics[-1]["loss"] if metrics else None
    payload = {"steps": len(metrics), "final_loss": final, "history": metrics}
    paths.metrics.write_text(json.dumps(payload) + "\n")


def _load_metrics(paths: RunPaths) -> list[dict]:
    try:
        data = json.loads(paths.metrics.read_text())
    except FileNotFoundError:
        return []
    history = data.get("history")
    return list(history) if isinstance(history, list) else []


def _checkpoint(paths: RunPaths, trainer, metrics: list[dict]) -> Path:
    paths.checkpoints.mkdir(parents=True, exist_ok=True)
    target = paths.checkpoints / f"step_{trainer.step_index:06d}.ckpt"
    trainer.save(target)
    _write_metrics(paths, metrics)
    return target


def _write_status(paths: RunPaths, status: dict) -> None:
    status["updated_at"] = _now_iso()
    paths.status.write_text(json.dumps(status, indent=2) + "\n")


def run_training(
    paths: RunPaths,
    config: TrainConfig,
    *,
    run_id: str,
    max_minutes: float | None = None,
    resume: bool = False,
    monotonic: Callable[[], float] = time.monotonic,
    pid: int | None = None,
) -> str:
    """Run (or resume) training in ``paths.root``. Returns COMPLETE, CAPPED or FAILED.

    ``monotonic`` is injectable so a test can drive the wall-clock cap without
    real waiting. ``max_minutes`` of None means no cap.
    """
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.checkpoints.mkdir(parents=True, exist_ok=True)

    trainer = build_trainer(config)
    metrics: list[dict] = []
    if resume:
        ckpt = latest_checkpoint(paths)
        if ckpt is not None:
            trainer.load(ckpt)
            metrics = _load_metrics(paths)

    start_step = trainer.step_index
    status = {
        "run_id": run_id,
        "status": "running",
        "step": trainer.step_index,
        "total_steps": trainer.total_steps,
        "resumed_from_step": start_step,
        "capped": False,
        "complete": False,
        "reason": None,
        "error": None,
        "latest_checkpoint": None,
        "pid": pid if pid is not None else os.getpid(),
        "started_at": _now_iso(),
    }
    _write_status(paths, status)

    start = monotonic()
    deadline = None if max_minutes is None else start + max_minutes * 60.0
    checkpoint_interval = CHECKPOINT_MINUTES * 60.0
    last_checkpoint_at = start

    def finish(reason: str, *, complete: bool) -> str:
        ckpt = _checkpoint(paths, trainer, metrics)
        status.update(
            status="finished",
            step=trainer.step_index,
            reason=reason,
            capped=reason == "cap",
            complete=complete,
            latest_checkpoint=str(ckpt.relative_to(paths.root)),
        )
        _write_status(paths, status)
        return CAPPED if reason == "cap" else COMPLETE

    try:
        while trainer.step_index < trainer.total_steps:
            if deadline is not None and monotonic() >= deadline:
                return finish("cap", complete=False)
            loss = trainer.train_step()
            metrics.append({"step": trainer.step_index, "loss": loss})
            if monotonic() - last_checkpoint_at >= checkpoint_interval:
                _checkpoint(paths, trainer, metrics)
                status.update(
                    step=trainer.step_index,
                    latest_checkpoint=f"checkpoints/step_{trainer.step_index:06d}.ckpt",
                )
                _write_status(paths, status)
                last_checkpoint_at = monotonic()
        return finish("complete", complete=True)
    except Exception as exc:  # noqa: BLE001 - record any failure for the waiter
        status.update(status="failed", step=trainer.step_index, error=str(exc))
        _write_metrics(paths, metrics)
        _write_status(paths, status)
        return FAILED
