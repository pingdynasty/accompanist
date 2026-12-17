"""Tests for the M1 trainer: it learns, checkpoints round-trip, and resumes.

The trainer runs on the committed tiny fixture dataset, on CPU, with tiny model
dims and a short window, so every test finishes in well under a second.
"""

from pathlib import Path

import pytest
import torch

from accompanist.training import TrainConfig, read_status, run_training
from accompanist.training.runner import COMPLETE, RunPaths, latest_checkpoint
from accompanist.training.trainer import M1Trainer

FIXTURE = Path(__file__).parent / "fixtures" / "m1_dataset"


def _config(**over) -> TrainConfig:
    base = {
        "model": "m1",
        "steps": 20,
        "seed": 0,
        "dataset": str(FIXTURE),
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 2,
        "d_ff": 64,
        "max_seq_len": 64,
        "seq_len": 48,
        "batch_size": 8,
        "lr": 3e-3,
    }
    base.update(over)
    return TrainConfig.from_dict(base)


def test_train_step_reduces_loss():
    trainer = M1Trainer(_config())
    first = trainer.train_step()
    for _ in range(60):
        last = trainer.train_step()
    assert last < first
    assert trainer.step_index == 61


def test_defaults_to_cpu():
    trainer = M1Trainer(_config())
    assert trainer._device == "cpu"


def test_missing_dataset_key_is_rejected():
    cfg = _config()
    cfg.extra.pop("dataset")
    with pytest.raises(ValueError, match="dataset"):
        M1Trainer(cfg)


def test_save_load_roundtrip(tmp_path):
    trainer = M1Trainer(_config())
    for _ in range(20):
        trainer.train_step()
    ckpt = tmp_path / "step.ckpt"
    trainer.save(ckpt)

    restored = M1Trainer(_config())
    restored.load(ckpt)
    assert restored.step_index == trainer.step_index

    # Identical weights give identical logits on a fixed input.
    ids = torch.zeros((1, 16), dtype=torch.long)
    trainer._model.eval()
    restored._model.eval()
    with torch.no_grad():
        assert torch.allclose(trainer._model(ids), restored._model(ids))


def test_resume_through_runner_continues(tmp_path):
    paths = RunPaths(tmp_path / "run")
    first = run_training(paths, _config(steps=5), run_id="run", max_minutes=None)
    assert first == COMPLETE
    assert latest_checkpoint(paths).name == "step_000005.ckpt"

    outcome = run_training(
        paths, _config(steps=10), run_id="run", max_minutes=None, resume=True
    )
    assert outcome == COMPLETE
    status = read_status(paths)
    assert status["resumed_from_step"] == 5
    assert status["step"] == 10
    assert latest_checkpoint(paths).name == "step_000010.ckpt"


def test_saved_checkpoint_declares_trained_format(tmp_path):
    trainer = M1Trainer(_config())
    trainer.train_step()
    ckpt = tmp_path / "step.ckpt"
    trainer.save(ckpt)
    data = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    assert data["format"] == "accompanist-model-v1"
    assert "tokenizer" in data and "state_dict" in data
    # The training window is recorded so an evaluator scores the model over the
    # same window of learned absolute positions it trained on (seq_len 48 here).
    assert data["train_seq_len"] == 48
