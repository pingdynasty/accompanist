"""Launch a detached training run and wait on it.

``make train`` calls :func:`launch`: it takes the GPU lock, starts the training
worker in its own session and process group (so neither the launching tool call's
time limit nor the Worker's exit stops it), records the pid, and returns at once.
``make train-wait`` calls :func:`wait`: it polls the run's ``status.json`` and
exits 0 when the run finished, 1 when it failed, 3 while it is still running.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from . import gpulock
from .runner import RunPaths, read_status

__all__ = ["runs_root", "run_dir", "launch", "wait", "default_wait_seconds"]

_SRC_DIR = Path(__file__).resolve().parents[2]


def runs_root() -> Path:
    runs = os.environ.get("RUNS_DIR")
    if not runs:
        raise SystemExit("RUNS_DIR is not set; set it before launching a training run")
    return Path(runs)


def run_dir(run_id: str) -> Path:
    return runs_root() / run_id


def default_wait_seconds() -> int:
    return int(os.environ.get("TRAIN_WAIT") or "480")


def _write_initial_status(paths: RunPaths, run_id: str, pid: int, resume: bool) -> None:
    status = {
        "run_id": run_id,
        "status": "starting",
        "step": 0,
        "total_steps": None,
        "resumed": resume,
        "pid": pid,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.status.write_text(json.dumps(status, indent=2) + "\n")


def launch(
    *,
    config: str,
    run_id: str,
    max_minutes: float | None,
    resume: bool,
) -> int:
    """Start a detached training run. Returns 0 on launch, 1 if the GPU is busy."""
    if not config:
        raise SystemExit("train: --config is required")
    if not run_id:
        raise SystemExit("train: --run-id is required")

    config_path = Path(config).resolve()
    if not config_path.exists():
        raise SystemExit(f"train: config not found: {config_path}")

    lock = gpulock.lock_path(runs_root())
    if not gpulock.acquire(lock, os.getpid()):
        held = gpulock.read_lock(lock)
        print(
            f"train: GPU lock held by live pid {held}; another training run is in "
            "progress. Refusing to start a second run.",
            file=sys.stderr,
        )
        return 1

    paths = RunPaths(run_dir(run_id))
    try:
        paths.checkpoints.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "accompanist.training.worker",
            "--run-dir",
            str(paths.root),
            "--config",
            str(config_path),
            "--run-id",
            run_id,
        ]
        if max_minutes is not None:
            cmd += ["--max-minutes", str(max_minutes)]
        if resume:
            cmd.append("--resume")

        env = dict(os.environ)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(_SRC_DIR) + (os.pathsep + existing if existing else "")

        log = open(paths.log, "ab")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )
        finally:
            log.close()
    except BaseException:
        gpulock.release(lock, os.getpid())
        raise

    gpulock.update(lock, proc.pid)
    paths.pid.write_text(f"{proc.pid}\n")
    _write_initial_status(paths, run_id, proc.pid, resume)
    print(f"train: launched run {run_id} (pid {proc.pid}); output at {paths.log}")
    return 0


def wait(
    run_id: str,
    *,
    timeout: float | None = None,
    poll: float = 0.5,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Wait up to ``timeout`` seconds. Return 0 finished, 1 failed, 3 still running."""
    if timeout is None:
        timeout = default_wait_seconds()
    paths = RunPaths(run_dir(run_id))
    if not paths.root.exists():
        raise SystemExit(f"train-wait: no run directory for {run_id!r} at {paths.root}")

    deadline = monotonic() + timeout
    while True:
        status = read_status(paths)
        state = status.get("status") if status else None
        if state == "finished":
            return 0
        if state == "failed":
            return 1
        remaining = deadline - monotonic()
        if remaining <= 0:
            return 3
        sleep(min(poll, remaining))
