"""Tests for the in-process training loop: status transitions, cap, resume.

These drive the runner directly with an injected clock, so they are instant and
need no detached process.
"""

from accompanist.training import TrainConfig, read_status, run_training
from accompanist.training.runner import CAPPED, COMPLETE, FAILED, RunPaths, latest_checkpoint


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
