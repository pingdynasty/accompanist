"""The exported M1 ONNX model reproduces PyTorch's output tokens (DEL8).

Builds a tiny M1 model (learned-absolute positions) by overfitting a small
synthetic duet, exports it to ONNX, and checks the DEL8 done-when: the exported
model, run through onnxruntime by the inference adapter, gives the SAME output
tokens as the PyTorch model on the scripted test stimuli, over the faithful DEL4
256 training window, on the greedy path. CPU-only, offline, no ``$DATA_DIR``, no
GPU, deterministic, and fast (one tiny training in a module fixture).
"""

from __future__ import annotations

import pytest
import torch

from accompanist.dataset import write_dataset
from accompanist.duet import pair_ids
from accompanist.eval import TrainedAccompanist
from accompanist.eval.scripted import scripted_performances
from accompanist.eval.theory import Key
from accompanist.model import ModelConfig, build_model
from accompanist.onnx_export import (
    DEFAULT_OPSET,
    ONNX_M1_FORMAT,
    ExportError,
    export_checkpoint,
    export_net,
    load_m1_checkpoint,
    max_logit_diff,
)
from accompanist.onnx_infer import (
    OnnxCausalModel,
    OnnxCheckpoint,
    load_onnx_accompanist,
)
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig, Vocabulary

_KEY = Key(0, "major")
# A two-bar duet the tiny model overfits: the performer plays a note on each beat
# and the bass plays a root under it, so greedy decoding emits an accompaniment.
_PERFORMER = [Note(60 + (b % 4), 90, float(b), b + 0.5) for b in range(8)]
_BASS = [Note(40 + (b % 3), 80, float(b), b + 0.9) for b in range(8)]


def _train_tiny_checkpoint(path, steps: int = 300):
    from accompanist.training import TrainConfig
    from accompanist.training.trainer import M1Trainer

    config = TokenizerConfig()
    ids = pair_ids(_PERFORMER, _BASS, Tokenizer(config))
    dataset = write_dataset(path / "duet", [ids] * 4, config)
    cfg = TrainConfig.from_dict(
        {
            "model": "m1",
            "steps": steps,
            "seed": 0,
            "dataset": str(dataset),
            "d_model": 32,
            "n_layers": 1,
            "n_heads": 2,
            "d_ff": 64,
            "max_seq_len": 320,
            "seq_len": 256,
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


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """Train a tiny M1 model once, export it, and hand tests both sides."""
    base = tmp_path_factory.mktemp("onnx_export")
    ckpt = _train_tiny_checkpoint(base)
    net, model_config, payload = load_m1_checkpoint(ckpt)
    onnx_path = base / "m1.onnx"
    result = export_net(
        net,
        model_config,
        onnx_path,
        tokenizer_meta=payload["tokenizer"],
        train_seq_len=payload.get("train_seq_len"),
        key=payload.get("key"),
        chord=payload.get("chord"),
        source=ckpt.name,
    )
    config = TokenizerConfig()
    return {
        "ckpt": ckpt,
        "net": net,
        "model_config": model_config,
        "payload": payload,
        "result": result,
        "config": config,
    }


def test_export_writes_onnx_and_sidecar(exported):
    result = exported["result"]
    assert result.onnx_path.exists()
    assert result.meta_path.exists()
    meta = result.meta
    assert meta["format"] == ONNX_M1_FORMAT
    assert meta["opset"] == DEFAULT_OPSET
    assert meta["train_seq_len"] == 256
    assert meta["model"]["position"] == "learned"
    assert meta["key"] == {"tonic": 0, "mode": "major"}


def test_onnx_logits_match_pytorch_over_windows(exported):
    net = exported["net"]
    onnx_net = OnnxCausalModel(exported["result"].onnx_path)
    vocab = exported["model_config"].vocab_size
    torch.manual_seed(0)
    # Windows spanning a single token up to the full faithful 256 window.
    for seq in (1, 5, 16, 128, 256):
        ids = torch.randint(0, vocab, (1, seq), dtype=torch.long)
        with torch.no_grad():
            ref = net(ids)
        got = onnx_net(ids)
        assert got.shape == ref.shape == (1, seq, vocab)
        assert torch.allclose(ref, got, atol=1e-3)
        # The decode only ever reads the last position's argmax over a subset.
        assert int(ref[0, -1].argmax()) == int(got[0, -1].argmax())


def test_onnx_decode_matches_pytorch_output_tokens(exported):
    # The DEL8 done-when: the exported model gives the same output tokens as
    # PyTorch on the test stimuli, over the faithful 256 window, greedy path.
    config = exported["config"]
    model_config = exported["model_config"]
    train_seq_len = exported["payload"]["train_seq_len"]

    pt_adapter = TrainedAccompanist(
        exported["net"],
        config,
        max_seq_len=model_config.max_seq_len,
        context_window=train_seq_len,
    )
    onnx_adapter = load_onnx_accompanist(exported["result"].onnx_path).model
    assert onnx_adapter.context_window == train_seq_len == 256

    performances = scripted_performances(_KEY)
    assert performances
    any_notes = False
    for perf in performances:
        pt_notes = pt_adapter.accompany(list(perf.notes), config)
        onnx_notes = onnx_adapter.accompany(list(perf.notes), config)
        assert pt_notes == onnx_notes, f"output tokens differ on stimulus {perf.name!r}"
        any_notes = any_notes or bool(pt_notes)
        # Grid-valid: the decoded part re-encodes without error.
        Tokenizer(config).encode(onnx_notes)
    assert any_notes, "the trained duet model should decode notes on some stimulus"


def test_load_onnx_accompanist_shapes_like_a_checkpoint(exported):
    loaded = load_onnx_accompanist(exported["result"].onnx_path)
    assert isinstance(loaded, OnnxCheckpoint)
    assert isinstance(loaded.model, TrainedAccompanist)
    assert loaded.key == _KEY
    assert loaded.config == exported["config"]
    assert loaded.name == "m1.onnx"


def test_onnx_decode_is_deterministic(exported):
    onnx_adapter = load_onnx_accompanist(exported["result"].onnx_path).model
    config = exported["config"]
    a = onnx_adapter.accompany(list(_PERFORMER), config)
    b = onnx_adapter.accompany(list(_PERFORMER), config)
    assert a == b


def test_context_window_override(exported):
    loaded = load_onnx_accompanist(exported["result"].onnx_path, context_window=64)
    assert loaded.model.context_window == 64


def test_max_logit_diff_is_small(exported):
    onnx_net = OnnxCausalModel(exported["result"].onnx_path)
    ids = torch.zeros((1, 64), dtype=torch.long)
    assert max_logit_diff(exported["net"], onnx_net, ids) < 1e-3


def test_export_checkpoint_from_file(exported, tmp_path):
    out = tmp_path / "from_ckpt.onnx"
    result = export_checkpoint(exported["ckpt"], out)
    assert result.onnx_path.exists()
    assert result.meta_path.exists()
    # The exported-from-file model matches PyTorch too.
    onnx_net = OnnxCausalModel(result.onnx_path)
    ids = torch.zeros((1, 32), dtype=torch.long)
    assert max_logit_diff(exported["net"], onnx_net, ids) < 1e-3


def test_rotary_m2_model_is_rejected(tmp_path):
    # The M2 export (rotary positions + cached sliding window) is out of scope and
    # must fail loudly rather than export an unfaithful graph.
    vocab = len(Vocabulary(TokenizerConfig()))
    cfg = ModelConfig(
        vocab_size=vocab, d_model=32, n_layers=1, n_heads=2, d_ff=64, position="rotary"
    )
    net = build_model(cfg, seed=0)
    with pytest.raises(ExportError, match="rotary|M2|learned"):
        export_net(net, cfg, tmp_path / "rotary.onnx", tokenizer_meta={})


def test_unsupported_sidecar_format_is_rejected(exported, tmp_path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(exported["result"].onnx_path.read_bytes())
    import json

    (tmp_path / "bad.onnx.meta.json").write_text(json.dumps({"format": "nope"}))
    with pytest.raises(ValueError, match="format"):
        load_onnx_accompanist(bad)
