"""The exported ONNX models reproduce PyTorch's output tokens (DEL8).

For **M1** (learned-absolute positions): a tiny model is built by overfitting a
small synthetic duet, exported to ONNX, and checked against the DEL8 done-when --
the exported model, run through onnxruntime by the inference adapter, gives the
SAME output tokens as the PyTorch model on the scripted test stimuli, over the
faithful DEL4 256 training window, on the greedy path.

For **M2** (rotary positions, multi-part band): a tiny band model is exported
through the autoregressive-with-past cached graph, and the grammar-constrained
band decode is checked token-identical between the PyTorch and ONNX nets across
ALL accompaniment parts, under the fixed de-degenerated sampling decode seed the
M2 scoring uses (and in greedy mode, and with a performer part). The cached
forward is also checked equivalent beyond ``max_seq_len``, where RoPE has no
learned position table.

All CPU-only, offline, no ``$DATA_DIR``, no GPU, deterministic, and fast (tiny
models built in module fixtures).
"""

from __future__ import annotations

import pytest
import torch

from accompanist.dataset import write_dataset
from accompanist.duet import pair_ids
from accompanist.eval import TrainedAccompanist
from accompanist.eval.band import TrainedBand, load_band_checkpoint
from accompanist.eval.m2 import standard_chart_expectations
from accompanist.eval.scripted import scripted_performances
from accompanist.eval.theory import Key
from accompanist.model import ModelConfig, build_model
from accompanist.onnx_export import (
    DEFAULT_OPSET,
    ONNX_M1_FORMAT,
    ONNX_M2_FORMAT,
    ExportError,
    export_checkpoint,
    export_net,
    load_m1_checkpoint,
    load_m2_checkpoint,
    max_logit_diff,
)
from accompanist.onnx_infer import (
    OnnxBandCheckpoint,
    OnnxCachedCausalModel,
    OnnxCausalModel,
    OnnxCheckpoint,
    load_onnx_accompanist,
    load_onnx_band,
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


def test_m1_loader_rejects_rotary(tmp_path):
    # load_m1_checkpoint is M1-only: a rotary checkpoint must fail loudly there,
    # so an M1-only caller never silently exports the wrong path. The rotary model
    # itself is now exportable through the M2 path (below).
    from accompanist.eval.model import MODEL_FORMAT

    vocab = len(Vocabulary(TokenizerConfig()))
    cfg = ModelConfig(
        vocab_size=vocab, d_model=32, n_layers=1, n_heads=2, d_ff=64, position="rotary"
    )
    net = build_model(cfg, seed=0)
    path = tmp_path / "rotary.ckpt"
    torch.save(
        {
            "format": MODEL_FORMAT,
            "tokenizer": {},
            "model": cfg.as_dict(),
            "state_dict": net.state_dict(),
        },
        path,
    )
    with pytest.raises(ExportError, match="rotary|M1|M2"):
        load_m1_checkpoint(path)


def test_unsupported_sidecar_format_is_rejected(exported, tmp_path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(exported["result"].onnx_path.read_bytes())
    import json

    (tmp_path / "bad.onnx.meta.json").write_text(json.dumps({"format": "nope"}))
    with pytest.raises(ValueError, match="format"):
        load_onnx_accompanist(bad)


# -- M2 (rotary band, cached sliding-window export) ----------------------------

_M2_PART_NAMES = ("performer", "bass", "piano", "drums", "melodic")
_M2_CHORD_LABELS = ("C7", "F7", "G7", "Dm7", "Cmaj7", "Cm7", "Fm7")
_M2_TRAIN_SEQ_LEN = 128


def _m2_config() -> TokenizerConfig:
    return TokenizerConfig(
        steps_per_beat=4,
        beats_per_bar=4,
        num_voices=4,
        chord_labels=_M2_CHORD_LABELS,
        max_choruses=4,
        part_names=_M2_PART_NAMES,
    )


def _m2_tokenizer_dict(config: TokenizerConfig) -> dict:
    return {
        "steps_per_beat": config.steps_per_beat,
        "beats_per_bar": config.beats_per_bar,
        "num_voices": config.num_voices,
        "min_pitch": config.min_pitch,
        "max_pitch": config.max_pitch,
        "velocity_bins": config.velocity_bins,
        "microtiming_bins": config.microtiming_bins,
        "chord_labels": list(config.chord_labels),
        "max_choruses": config.max_choruses,
        "part_names": list(config.part_names),
        "ticks_per_beat": config.ticks_per_beat,
    }


def _write_tiny_band(path, config: TokenizerConfig):
    """Build a tiny rotary multi-part transformer saved in the trained format.

    A fixed-seed untrained net is enough for an equivalence check: both backends
    read the SAME weights, so a token-identical decode proves the export is
    faithful, not that the model plays well (that is the trainer's job).
    """
    key = Key(0, "major")
    vocab_size = len(Vocabulary(config))
    model_config = ModelConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_seq_len=_M2_TRAIN_SEQ_LEN,
        position="rotary",
    )
    net = build_model(model_config, seed=0)
    data = {
        "format": "accompanist-model-v1",
        "tokenizer": _m2_tokenizer_dict(config),
        "model": model_config.as_dict(),
        "state_dict": net.state_dict(),
        "key": {"tonic": key.tonic, "mode": key.mode},
        "train_seq_len": _M2_TRAIN_SEQ_LEN,
    }
    torch.save(data, path)
    return path


@pytest.fixture(scope="module")
def m2_exported(tmp_path_factory):
    """Build a tiny rotary band, export it to ONNX, and hand tests both sides."""
    base = tmp_path_factory.mktemp("onnx_m2")
    config = _m2_config()
    ckpt = _write_tiny_band(base / "band.ckpt", config)
    net, model_config, payload = load_m2_checkpoint(ckpt)
    onnx_path = base / "band.onnx"
    result = export_net(
        net,
        model_config,
        onnx_path,
        tokenizer_meta=payload["tokenizer"],
        train_seq_len=payload.get("train_seq_len"),
        key=payload.get("key"),
        source=ckpt.name,
    )
    return {
        "ckpt": ckpt,
        "net": net,
        "model_config": model_config,
        "result": result,
        "config": config,
    }


def _score_signature(score) -> dict:
    return {
        part: [(n.pitch, round(n.start, 6), round(n.end, 6), n.velocity) for n in notes]
        for part, notes in sorted(score.parts.items())
    }


def test_m2_export_writes_onnx_and_sidecar(m2_exported):
    result = m2_exported["result"]
    assert result.onnx_path.exists()
    assert result.meta_path.exists()
    meta = result.meta
    assert meta["format"] == ONNX_M2_FORMAT
    assert meta["opset"] == DEFAULT_OPSET
    assert meta["model"]["position"] == "rotary"
    assert meta["train_seq_len"] == _M2_TRAIN_SEQ_LEN
    assert meta["n_layers"] == m2_exported["model_config"].n_layers
    assert meta["n_heads"] == m2_exported["model_config"].n_heads
    assert meta["head_dim"] == m2_exported["model_config"].head_dim
    # Autoregressive-with-past I/O names, one key/value pair per layer.
    assert len(meta["past_names"]) == 2 * meta["n_layers"]
    assert len(meta["present_names"]) == 2 * meta["n_layers"]


@pytest.mark.parametrize("chart_name", ["ii_V_I", "blues_major"])
def test_m2_band_decode_matches_pytorch_all_parts(m2_exported, chart_name):
    # The DEL8 done-when for M2: the exported band gives the same output tokens as
    # PyTorch across ALL parts, under the fixed de-degenerated sampling decode seed
    # the M2 scoring uses.
    config = m2_exported["config"]
    pt_band = load_band_checkpoint(m2_exported["ckpt"]).model
    onnx_band = load_onnx_band(m2_exported["result"].onnx_path).model
    assert isinstance(onnx_band, TrainedBand)
    assert not pt_band.greedy and not onnx_band.greedy  # sampling is the default
    for band in (pt_band, onnx_band):
        band.max_bars = 3
        band.seed = 7
    chart = standard_chart_expectations([chart_name], [0], choruses=1)[0]
    pt_score = pt_band.accompany_chart(chart, config, None)
    onnx_score = onnx_band.accompany_chart(chart, config, None)
    assert _score_signature(pt_score) == _score_signature(onnx_score)
    # All four accompaniment parts are exercised, none left silent.
    assert set(pt_score.parts) == {"bass", "piano", "drums", "melodic"}
    for notes in pt_score.parts.values():
        assert notes


def test_m2_band_decode_matches_pytorch_greedy(m2_exported):
    config = m2_exported["config"]
    pt_band = load_band_checkpoint(m2_exported["ckpt"]).model
    onnx_band = load_onnx_band(m2_exported["result"].onnx_path).model
    for band in (pt_band, onnx_band):
        band.greedy = True
        band.max_bars = 3
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    pt_score = pt_band.accompany_chart(chart, config, None)
    onnx_score = onnx_band.accompany_chart(chart, config, None)
    assert _score_signature(pt_score) == _score_signature(onnx_score)


def test_m2_band_decode_matches_pytorch_with_performer(m2_exported):
    # The performer is forced into the stream before the band, so the decode
    # conditions on it; equivalence must still hold.
    config = m2_exported["config"]
    pt_band = load_band_checkpoint(m2_exported["ckpt"]).model
    onnx_band = load_onnx_band(m2_exported["result"].onnx_path).model
    for band in (pt_band, onnx_band):
        band.max_bars = 3
        band.seed = 11
    performer = [Note(72, 90, float(b), b + 0.4) for b in range(4)]
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    pt_score = pt_band.accompany_chart(chart, config, performer)
    onnx_score = onnx_band.accompany_chart(chart, config, performer)
    assert _score_signature(pt_score) == _score_signature(onnx_score)


def test_m2_cached_forward_matches_pytorch_logits(m2_exported):
    # The exported cached step reproduces forward_cached's logits token by token,
    # including under the sliding-window truncation (a short window forces it).
    net = m2_exported["net"]
    onnx_net = OnnxCachedCausalModel(m2_exported["result"].onnx_path)
    vocab = m2_exported["model_config"].vocab_size
    torch.manual_seed(0)
    ids = torch.randint(0, vocab, (1, 40), dtype=torch.long)
    for window in (8, _M2_TRAIN_SEQ_LEN):
        pt_cache = net.new_cache(window=window)
        onnx_cache = onnx_net.new_cache(window=window)
        net.eval()
        with torch.no_grad():
            for t in range(ids.shape[1]):
                step = ids[:, t : t + 1]
                pt_logits, pt_cache = net.forward_cached(step, pt_cache)
                onnx_logits, onnx_cache = onnx_net.forward_cached(step, onnx_cache)
                assert onnx_logits.shape == pt_logits.shape == (1, 1, vocab)
                assert torch.allclose(pt_logits, onnx_logits, atol=1e-3)
                assert int(pt_logits[0, -1].argmax()) == int(onnx_logits[0, -1].argmax())


def test_m2_cached_forward_beyond_max_seq_len(m2_exported):
    # RoPE has no learned position table, so the cached path stays faithful past
    # max_seq_len; the export allows a window/offset above it.
    net = m2_exported["net"]
    onnx_net = OnnxCachedCausalModel(m2_exported["result"].onnx_path)
    vocab = m2_exported["model_config"].vocab_size
    beyond = _M2_TRAIN_SEQ_LEN + 24
    window = _M2_TRAIN_SEQ_LEN * 2
    torch.manual_seed(1)
    ids = torch.randint(0, vocab, (1, beyond), dtype=torch.long)
    pt_cache = net.new_cache(window=window)
    onnx_cache = onnx_net.new_cache(window=window)
    net.eval()
    with torch.no_grad():
        for t in range(beyond):
            step = ids[:, t : t + 1]
            pt_logits, pt_cache = net.forward_cached(step, pt_cache)
            onnx_logits, onnx_cache = onnx_net.forward_cached(step, onnx_cache)
            assert torch.allclose(pt_logits, onnx_logits, atol=1e-3)
    assert onnx_cache.offset == beyond > m2_exported["model_config"].max_seq_len


def test_m2_band_decode_is_deterministic(m2_exported):
    config = m2_exported["config"]
    onnx_band = load_onnx_band(m2_exported["result"].onnx_path).model
    onnx_band.max_bars = 3
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    first = onnx_band.accompany_chart(chart, config, None)
    second = onnx_band.accompany_chart(chart, config, None)
    assert _score_signature(first) == _score_signature(second)


def test_load_onnx_band_shapes_like_a_checkpoint(m2_exported):
    loaded = load_onnx_band(m2_exported["result"].onnx_path)
    assert isinstance(loaded, OnnxBandCheckpoint)
    assert isinstance(loaded.model, TrainedBand)
    assert loaded.key == Key(0, "major")
    assert tuple(loaded.config.part_names) == _M2_PART_NAMES
    assert loaded.model.context_window == _M2_TRAIN_SEQ_LEN
    assert loaded.name == "band.onnx"


def test_load_onnx_band_context_window_override(m2_exported):
    loaded = load_onnx_band(m2_exported["result"].onnx_path, context_window=64)
    assert loaded.model.context_window == 64


def test_m2_export_checkpoint_from_file(m2_exported, tmp_path):
    # export_checkpoint auto-detects the rotary position and routes to the M2 path.
    config = m2_exported["config"]
    out = tmp_path / "from_ckpt.onnx"
    result = export_checkpoint(m2_exported["ckpt"], out)
    assert result.onnx_path.exists()
    assert result.meta.get("format") == ONNX_M2_FORMAT
    onnx_band = load_onnx_band(result.onnx_path).model
    pt_band = load_band_checkpoint(m2_exported["ckpt"]).model
    for band in (pt_band, onnx_band):
        band.max_bars = 2
        band.seed = 3
    chart = standard_chart_expectations(["ii_V_I"], [0], choruses=1)[0]
    pt_score = pt_band.accompany_chart(chart, config, None)
    onnx_score = onnx_band.accompany_chart(chart, config, None)
    assert _score_signature(pt_score) == _score_signature(onnx_score)


def test_load_onnx_band_rejects_m1_sidecar(exported):
    # The M1 export is not a band; load_onnx_band must reject its sidecar format.
    with pytest.raises(ValueError, match="format"):
        load_onnx_band(exported["result"].onnx_path)


def test_load_onnx_accompanist_rejects_m2_sidecar(m2_exported):
    # The M1 loader must reject the M2 sidecar format too.
    with pytest.raises(ValueError, match="format"):
        load_onnx_accompanist(m2_exported["result"].onnx_path)


def test_m2_export_without_part_names_not_a_band(tmp_path):
    # A rotary single-part model exports fine, but load_onnx_band rejects it: it is
    # not a band (no part_names), so there is no multi-part decode to drive.
    config = TokenizerConfig()  # no part_names
    vocab = len(Vocabulary(config))
    cfg = ModelConfig(
        vocab_size=vocab, d_model=16, n_layers=1, n_heads=2, d_ff=32, position="rotary"
    )
    net = build_model(cfg, seed=0)
    out = tmp_path / "rotary_single.onnx"
    result = export_net(
        net,
        cfg,
        out,
        tokenizer_meta={
            "steps_per_beat": config.steps_per_beat,
            "beats_per_bar": config.beats_per_bar,
            "num_voices": config.num_voices,
        },
        train_seq_len=None,
    )
    assert result.meta["format"] == ONNX_M2_FORMAT
    with pytest.raises(ValueError, match="part_names|band"):
        load_onnx_band(out)
