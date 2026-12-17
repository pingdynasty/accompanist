"""Tests for launching and waiting: exit codes, refusal, detached start + resume.

The exit-code tests write ``status.json`` directly, so they never start a
process. The one integration test launches the real detached worker with a dummy
config that finishes in well under a second, then resumes it.
"""

import json
import os
import signal
import time

import pytest

from accompanist.training import gpulock
from accompanist.training.launch import launch, run_dir, wait
from accompanist.training.runner import RunPaths, latest_checkpoint, read_status


def _status(paths: RunPaths, state: str) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.status.write_text(json.dumps({"run_id": paths.root.name, "status": state}) + "\n")


def test_wait_exit_zero_when_finished(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    paths = RunPaths(run_dir("r"))
    _status(paths, "finished")
    assert wait("r", timeout=0.1) == 0


def test_wait_exit_one_when_failed(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    paths = RunPaths(run_dir("r"))
    _status(paths, "failed")
    assert wait("r", timeout=0.1) == 1


def test_wait_exit_three_while_running(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    paths = RunPaths(run_dir("r"))
    _status(paths, "running")
    start = time.monotonic()
    assert wait("r", timeout=0.2, poll=0.05) == 3
    assert time.monotonic() - start >= 0.2


def test_wait_unknown_run_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    with pytest.raises(SystemExit):
        wait("nope", timeout=0.1)


def test_launch_refused_while_gpu_locked(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    config = tmp_path / "dummy.toml"
    config.write_text('model = "dummy"\nsteps = 1\n')
    # The current (live) process holds the lock and, as far as launch's identity
    # check can tell, is running the training worker, so a launch must be refused.
    monkeypatch.setattr(
        gpulock,
        "_default_command_line",
        lambda pid: f"python -m {gpulock.WORKER_FINGERPRINT}",
    )
    gpulock.acquire(gpulock.lock_path(tmp_path), os.getpid())
    try:
        assert launch(config=str(config), run_id="busy", max_minutes=None, resume=False) == 1
        assert not run_dir("busy").exists()
    finally:
        gpulock.release(gpulock.lock_path(tmp_path), os.getpid())


def test_detached_start_then_resume(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    config = tmp_path / "dummy.toml"
    config.write_text('model = "dummy"\nsteps = 3\nseed = 1\nstep_seconds = 0.01\n')

    pids: list[int] = []

    def _launch(run_id, resume):
        rc = launch(config=str(config), run_id=run_id, max_minutes=None, resume=resume)
        assert rc == 0
        pid_text = RunPaths(run_dir(run_id)).pid.read_text().strip()
        pids.append(int(pid_text))
        return wait(run_id, timeout=30, poll=0.05)

    try:
        # Detached start: the worker runs in its own session and finishes cleanly.
        assert _launch("run", resume=False) == 0
        paths = RunPaths(run_dir("run"))
        status = read_status(paths)
        assert status["status"] == "finished"
        assert status["complete"] is True
        assert status["resumed_from_step"] == 0
        assert latest_checkpoint(paths).name == "step_000003.ckpt"
        # The GPU lock is released once the run ends.
        assert gpulock.holder(gpulock.lock_path(tmp_path)) is None

        # Resume with a higher target: it continues from the saved checkpoint.
        config.write_text('model = "dummy"\nsteps = 6\nseed = 1\nstep_seconds = 0.01\n')
        assert _launch("run", resume=True) == 0
        status = read_status(paths)
        assert status["status"] == "finished"
        assert status["resumed_from_step"] == 3
        assert status["step"] == 6
        assert latest_checkpoint(paths).name == "step_000006.ckpt"
    finally:
        for pid in pids:
            _terminate(pid)


def _terminate(pid: int) -> None:
    """Stop a process we started, by its own pid, if it is somehow still alive."""
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    for _ in range(20):
        if not gpulock.process_alive(pid):
            return
        time.sleep(0.05)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
