"""Tests for the M2 band trainer: it learns the multi-part stream, checkpoints
round-trip and resume, keeps ``part_names`` in the saved checkpoint, and that
checkpoint loads through the evaluation loader.

The trainer runs on the committed tiny band fixture, on CPU, with tiny model
dims and a short window, so every test finishes in well under a second.
"""

from pathlib import Path

import pytest
import torch

from accompanist.eval import load_checkpoint
from accompanist.tokenizer import Vocabulary
from accompanist.training import TrainConfig, read_status, run_training
from accompanist.training.runner import COMPLETE, RunPaths, latest_checkpoint
from accompanist.training.trainer import M2Trainer

FIXTURES = Path(__file__).parent / "fixtures"
BAND_FIXTURE = FIXTURES / "m2_trainer" / "train"
M1_FIXTURE = FIXTURES / "m1_dataset"


def _config(**over) -> TrainConfig:
    base = {
        "model": "m2",
        "steps": 20,
        "seed": 0,
        "dataset": str(BAND_FIXTURE),
        "position": "rotary",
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
    trainer = M2Trainer(_config())
    first = trainer.train_step()
    for _ in range(60):
        last = trainer.train_step()
    assert last < first
    assert trainer.step_index == 61


def test_defaults_to_cpu_and_rotary():
    trainer = M2Trainer(_config())
    assert trainer._device == "cpu"
    assert trainer._model_config.position == "rotary"


def test_m2_defaults_applied_when_omitted():
    # With only the dataset and tiny width given, M2 supplies rotary positions,
    # the design seq_len/max_seq_len (1024) and batch_size 16.
    cfg = TrainConfig.from_dict(
        {"model": "m2", "steps": 1, "dataset": str(BAND_FIXTURE), "d_model": 16, "n_heads": 2}
    )
    trainer = M2Trainer(cfg)
    assert trainer._model_config.position == "rotary"
    assert trainer._seq_len == 1024
    assert trainer._model_config.max_seq_len == 1024
    assert trainer._batch_size == 16


def test_single_stream_dataset_is_rejected():
    # The M1 fixture has no part_names; the band trainer must refuse it rather
    # than silently train on a vocabulary without the PART tokens.
    with pytest.raises(ValueError, match="part_names"):
        M2Trainer(_config(dataset=str(M1_FIXTURE)))


def test_save_load_roundtrip(tmp_path):
    trainer = M2Trainer(_config())
    for _ in range(20):
        trainer.train_step()
    ckpt = tmp_path / "step.ckpt"
    trainer.save(ckpt)

    restored = M2Trainer(_config())
    restored.load(ckpt)
    assert restored.step_index == trainer.step_index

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


def test_saved_checkpoint_keeps_part_names_and_window(tmp_path):
    trainer = M2Trainer(_config())
    trainer.train_step()
    ckpt = tmp_path / "step.ckpt"
    trainer.save(ckpt)
    data = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    assert data["format"] == "accompanist-model-v1"
    assert data["model"]["position"] == "rotary"
    # The band part names must survive so the eval loader rebuilds the full
    # vocabulary (with the PART tokens), not a single-stream one.
    assert data["tokenizer"]["part_names"] == [
        "performer",
        "bass",
        "piano",
        "drums",
        "melodic",
    ]
    assert data["train_seq_len"] == 48


def test_checkpoint_loads_through_eval_loader(tmp_path):
    trainer = M2Trainer(_config())
    trainer.train_step()
    ckpt = tmp_path / "step.ckpt"
    trainer.save(ckpt)

    loaded = load_checkpoint(ckpt)
    # The loaded tokenizer config carries the band part names and sizes a
    # vocabulary matching the trained model's embedding exactly.
    assert tuple(loaded.config.part_names) == (
        "performer",
        "bass",
        "piano",
        "drums",
        "melodic",
    )
    assert len(Vocabulary(loaded.config)) == trainer._model_config.vocab_size
