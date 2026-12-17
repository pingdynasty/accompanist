"""A trained checkpoint loads through eval.load_checkpoint and accompanies.

Trains a tiny model on the fixture dataset just enough that greedy decoding emits
notes, saves it, then drives the evaluation loader and the generation adapter.
CPU-only and under a second.
"""

from pathlib import Path

from accompanist.eval import TrainedAccompanist, evaluate_checkpoint, load_checkpoint
from accompanist.eval.theory import Key
from accompanist.tokenizer import Tokenizer
from accompanist.training import TrainConfig
from accompanist.training.trainer import M1Trainer

FIXTURE = Path(__file__).parent / "fixtures" / "m1_dataset"


def _trained_checkpoint(path: Path, steps: int = 180) -> Path:
    cfg = TrainConfig.from_dict(
        {
            "model": "m1",
            "steps": steps,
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
            "eval_key_tonic": 0,
            "eval_key_mode": "major",
        }
    )
    trainer = M1Trainer(cfg)
    for _ in range(steps):
        trainer.train_step()
    ckpt = path / "trained.ckpt"
    trainer.save(ckpt)
    return ckpt


def test_trained_checkpoint_loads_and_accompanies(tmp_path):
    ckpt = _trained_checkpoint(tmp_path)
    loaded = load_checkpoint(ckpt)
    assert isinstance(loaded.model, TrainedAccompanist)
    assert loaded.key == Key(0, "major")

    notes = loaded.model.accompany([], loaded.config)
    assert notes, "a trained model should decode at least one note"
    config = loaded.config
    for n in notes:
        assert config.min_pitch <= n.pitch <= config.max_pitch
        assert n.end > n.start
        assert 0 <= n.voice < config.num_voices
    # Grid-valid: the notes re-encode without error.
    Tokenizer(config).encode(notes)


def test_trained_decode_is_deterministic(tmp_path):
    ckpt = _trained_checkpoint(tmp_path)
    a = load_checkpoint(ckpt).model.accompany([], load_checkpoint(ckpt).config)
    b = load_checkpoint(ckpt).model.accompany([], load_checkpoint(ckpt).config)
    assert a == b


def test_make_eval_can_evaluate_a_trained_checkpoint(tmp_path):
    ckpt = _trained_checkpoint(tmp_path)
    out = tmp_path / "eval"
    result = evaluate_checkpoint(ckpt, out_dir=out, history_path=out / "history.jsonl")
    assert result.report_path.exists()
    assert "in_key_rate" in result.report_path.read_text()
