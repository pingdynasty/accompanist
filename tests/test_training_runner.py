"""Tests for the in-process training loop: status transitions, cap, resume.

These drive the runner directly with an injected clock, so they are instant and
need no detached process.
"""

import sys

from accompanist.training import TrainConfig, read_status, run_training
from accompanist.training.launch import run_dir, wait
from accompanist.training.runner import CAPPED, COMPLETE, FAILED, RunPaths, latest_checkpoint

_MEMORY_FIELDS = ("mps_current_bytes", "mps_driver_bytes", "max_rss_bytes")


def _config(**over) -> TrainConfig:
    base = {"model": "dummy", "steps": 5, "seed": 0}
    base.update(over)
    return TrainConfig.from_dict(base)


def test_complete_run_status_and_checkpoint(tmp_path):
    paths = RunPaths(tmp_path / "run")
    outcome = run_training(paths, _config(steps=5), run_id="run", max_minutes=None)

    assert outcome == COMPLETE
    status = read_status(paths)
    assert status["status"] == "finished"
    assert status["complete"] is True
    assert status["capped"] is False
    assert status["step"] == 5
    assert status["total_steps"] == 5
    ckpt = latest_checkpoint(paths)
    assert ckpt is not None and ckpt.name == "step_000005.ckpt"

    metrics = paths.metrics
    assert metrics.exists()


def test_failed_run_records_error(tmp_path):
    paths = RunPaths(tmp_path / "run")
    outcome = run_training(
        paths, _config(steps=5, fail_at_step=2), run_id="run", max_minutes=None
    )

    assert outcome == FAILED
    status = read_status(paths)
    assert status["status"] == "failed"
    assert status["error"]
    assert status["step"] == 2


def test_cap_stops_and_checkpoints(tmp_path):
    paths = RunPaths(tmp_path / "run")
    # A clock that jumps 30 s per read, so a 0.1-minute (6 s) cap trips after the
    # first step without any real waiting.
    ticks = iter([0.0, 30.0, 60.0, 90.0, 120.0, 150.0])
    clock = lambda: next(ticks)  # noqa: E731

    outcome = run_training(
        paths,
        _config(steps=100),
        run_id="run",
        max_minutes=0.1,
        monotonic=clock,
    )

    assert outcome == CAPPED
    status = read_status(paths)
    assert status["status"] == "finished"
    assert status["capped"] is True
    assert status["complete"] is False
    assert status["step"] < 100
    assert latest_checkpoint(paths) is not None


def test_resume_continues_from_checkpoint(tmp_path):
    paths = RunPaths(tmp_path / "run")
    first = run_training(paths, _config(steps=3), run_id="run", max_minutes=None)
    assert first == COMPLETE
    assert latest_checkpoint(paths).name == "step_000003.ckpt"

    # Resume with a higher step target: it must pick up at step 3, not restart.
    outcome = run_training(paths, _config(steps=6), run_id="run", max_minutes=None, resume=True)
    assert outcome == COMPLETE
    status = read_status(paths)
    assert status["resumed_from_step"] == 3
    assert status["step"] == 6
    assert latest_checkpoint(paths).name == "step_000006.ckpt"


def test_fresh_run_does_not_resume(tmp_path):
    paths = RunPaths(tmp_path / "run")
    run_training(paths, _config(steps=3), run_id="run", max_minutes=None)
    # Without resume, a new run starts from scratch even if a checkpoint exists.
    run_training(paths, _config(steps=3), run_id="run", max_minutes=None)
    assert read_status(paths)["resumed_from_step"] == 0


def _assert_memory_shape(block) -> None:
    assert isinstance(block, dict)
    assert set(block) == set(_MEMORY_FIELDS)
    # resource.getrusage always works on the training host (macOS/Linux).
    assert isinstance(block["max_rss_bytes"], int)
    for field in ("mps_current_bytes", "mps_driver_bytes"):
        assert block[field] is None or isinstance(block[field], int)


def test_memory_recorded_at_final_checkpoint(tmp_path):
    paths = RunPaths(tmp_path / "run")
    run_training(paths, _config(steps=3), run_id="run", max_minutes=None)
    status = read_status(paths)
    _assert_memory_shape(status["memory"])
    _assert_memory_shape(status["memory_peak"])


def test_memory_recorded_at_periodic_checkpoint(tmp_path):
    paths = RunPaths(tmp_path / "run")
    # A clock that jumps past the 10-minute interval on the first step, so a
    # periodic checkpoint is written mid-run (not only at finish).
    ticks = iter([0.0, 700.0, 700.0, 700.0, 700.0, 700.0])
    clock = lambda: next(ticks)  # noqa: E731
    run_training(paths, _config(steps=2), run_id="run", max_minutes=None, monotonic=clock)

    # The periodic checkpoint at step 1 exists alongside the final one at step 2.
    assert (paths.checkpoints / "step_000001.ckpt").exists()
    status = read_status(paths)
    _assert_memory_shape(status["memory"])
    _assert_memory_shape(status["memory_peak"])


def test_memory_falls_back_to_nulls_without_torch(tmp_path, monkeypatch):
    # Make `import torch` fail inside the capture helper (the default gate path has
    # no usable MPS); the MPS fields become null while max RSS is still recorded.
    monkeypatch.setitem(sys.modules, "torch", None)
    paths = RunPaths(tmp_path / "run")
    run_training(paths, _config(steps=2), run_id="run", max_minutes=None)
    memory = read_status(paths)["memory"]
    assert memory["mps_current_bytes"] is None
    assert memory["mps_driver_bytes"] is None
    assert isinstance(memory["max_rss_bytes"], int)


def test_failed_run_makes_wait_return_one(tmp_path, monkeypatch):
    # A trainer that raises mid-run drives the run to "failed" with the error, so
    # the waiter that make train-wait calls returns 1 (the Worker reports failure).
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    paths = RunPaths(run_dir("run"))
    outcome = run_training(
        paths, _config(steps=5, fail_at_step=2), run_id="run", max_minutes=None
    )
    assert outcome == FAILED
    assert read_status(paths)["status"] == "failed"
    assert wait("run", timeout=0.1) == 1
