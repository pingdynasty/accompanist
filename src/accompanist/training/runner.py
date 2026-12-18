"""The training loop: run directory layout, checkpoints, the cap, and resume.

This runs inside the detached worker process. It is model-agnostic (it drives a
:class:`~accompanist.training.trainer.Trainer`) and takes no part in launching or
locking, so it can also be called directly in tests with an injected clock.

Run directory (``$RUNS_DIR/<run-id>/``):

- ``status.json``  the run's state, rewritten as it progresses
- ``pid``          the detached process's pid (written by the launcher)
- ``train.log``    the process's stdout and stderr (written by the launcher)
- ``metrics.json`` the loss per step and any periodic validation loss, carried across resumes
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
import resource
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


_MEMORY_FIELDS = ("mps_current_bytes", "mps_driver_bytes", "max_rss_bytes")


def _capture_memory() -> dict:
    """Memory use at this moment: MPS allocation and the process max RSS, in bytes.

    Degrades to nulls when torch or MPS is unavailable, so the CPU-only gate path
    records the same shape without a GPU. torch is imported lazily here, never at
    module top, so the module loads without it.
    """
    sample = {field: None for field in _MEMORY_FIELDS}
    try:
        # ru_maxrss is bytes on macOS (kilobytes on Linux); the training host is
        # macOS, where this is the resident-set peak in bytes.
        sample["max_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: BLE001 - memory stats are best-effort
        pass
    try:
        import torch

        mps = getattr(torch, "mps", None)
        if mps is not None:
            if hasattr(mps, "current_allocated_memory"):
                sample["mps_current_bytes"] = int(mps.current_allocated_memory())
            if hasattr(mps, "driver_allocated_memory"):
                sample["mps_driver_bytes"] = int(mps.driver_allocated_memory())
    except Exception:  # noqa: BLE001 - torch or MPS absent, or MPS not initialised
        pass
    return sample


def _record_memory(status: dict) -> None:
    """Write the current memory sample into ``status`` and update the running peak."""
    sample = _capture_memory()
    status["memory"] = sample
    peak = dict(status.get("memory_peak") or {})
    for field in _MEMORY_FIELDS:
        value = sample[field]
        if value is None:
            peak.setdefault(field, None)
            continue
        prev = peak.get(field)
        peak[field] = value if prev is None else max(prev, value)
    status["memory_peak"] = peak


def _write_metrics(
    paths: RunPaths, metrics: list[dict], val_metrics: list[dict] | None = None
) -> None:
    final = metrics[-1]["loss"] if metrics else None
    payload = {
        "steps": len(metrics),
        "final_loss": final,
        "history": metrics,
        "val_history": list(val_metrics or []),
    }
    paths.metrics.write_text(json.dumps(payload) + "\n")


def _load_metrics(paths: RunPaths) -> tuple[list[dict], list[dict]]:
    try:
        data = json.loads(paths.metrics.read_text())
    except FileNotFoundError:
        return [], []
    history = data.get("history")
    val_history = data.get("val_history")
    return (
        list(history) if isinstance(history, list) else [],
        list(val_history) if isinstance(val_history, list) else [],
    )


def _checkpoint(paths: RunPaths, trainer, metrics: list[dict], val_metrics: list[dict]) -> Path:
    paths.checkpoints.mkdir(parents=True, exist_ok=True)
    target = paths.checkpoints / f"step_{trainer.step_index:06d}.ckpt"
    trainer.save(target)
    _write_metrics(paths, metrics, val_metrics)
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
    val_metrics: list[dict] = []
    if resume:
        ckpt = latest_checkpoint(paths)
        if ckpt is not None:
            trainer.load(ckpt)
            metrics, val_metrics = _load_metrics(paths)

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
        "memory": None,
        "memory_peak": None,
    }
    _write_status(paths, status)

    start = monotonic()
    deadline = None if max_minutes is None else start + max_minutes * 60.0
    checkpoint_interval = CHECKPOINT_MINUTES * 60.0
    last_checkpoint_at = start

    # Optional periodic validation-loss logging: a trainer that exposes
    # validate() (M1/M2) and a config that sets a positive val_every_steps cadence
    # get a held-out validation loss recorded alongside the train loss. Absent
    # either (the dummy trainer, gates, the from-scratch stages), this is inert.
    val_every = int(config.extra.get("val_every_steps", 0) or 0)
    can_validate = val_every > 0 and callable(getattr(trainer, "validate", None))
    # Optional step-based checkpointing, for short runs where the 10-minute cadence
    # would write only the final checkpoint: None (the default) keeps time-only.
    ckpt_every_steps = config.checkpoint_every_steps
    ckpt_every_steps = int(ckpt_every_steps) if ckpt_every_steps else 0

    def record_validation() -> None:
        if val_metrics and val_metrics[-1]["step"] == trainer.step_index:
            return
        value = trainer.validate()
        if value is None:
            return
        val_metrics.append({"step": trainer.step_index, "val_loss": value})
        status["val_loss"] = value

    def finish(reason: str, *, complete: bool) -> str:
        if can_validate:
            record_validation()
        ckpt = _checkpoint(paths, trainer, metrics, val_metrics)
        _record_memory(status)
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

    # Baseline validation at the resumed checkpoint, before any fine-tune step, so
    # the logged trend starts from where the previous stage left the model.
    if can_validate:
        record_validation()

    try:
        while trainer.step_index < trainer.total_steps:
            if deadline is not None and monotonic() >= deadline:
                return finish("cap", complete=False)
            loss = trainer.train_step()
            metrics.append({"step": trainer.step_index, "loss": loss})
            if can_validate and trainer.step_index % val_every == 0:
                record_validation()
            due_by_time = monotonic() - last_checkpoint_at >= checkpoint_interval
            due_by_step = ckpt_every_steps and trainer.step_index % ckpt_every_steps == 0
            if due_by_time or due_by_step:
                _checkpoint(paths, trainer, metrics, val_metrics)
                _record_memory(status)
                status.update(
                    step=trainer.step_index,
                    latest_checkpoint=f"checkpoints/step_{trainer.step_index:06d}.ckpt",
                )
                _write_status(paths, status)
                last_checkpoint_at = monotonic()
        return finish("complete", complete=True)
    except Exception as exc:  # noqa: BLE001 - record any failure for the waiter
        status.update(status="failed", step=trainer.step_index, error=str(exc))
        _write_metrics(paths, metrics, val_metrics)
        _write_status(paths, status)
        return FAILED
