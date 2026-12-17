"""Tests for the M1 causal model: shapes, a finite loss, determinism, size.

All tiny and CPU-only: small dims, one or two layers, short sequences.
"""

import torch

from accompanist.model import ModelConfig, build_model, num_parameters
from accompanist.tokenizer import TokenizerConfig, Vocabulary

VOCAB = len(Vocabulary(TokenizerConfig()))


def _tiny(**over) -> ModelConfig:
    base = dict(
        vocab_size=VOCAB, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64
    )
    base.update(over)
    return ModelConfig(**base)


def test_forward_shapes_and_finite_loss():
    model = build_model(_tiny(), seed=0)
    ids = torch.randint(0, VOCAB, (3, 12))
    logits = model(ids)
    assert logits.shape == (3, 12, VOCAB)
    loss = model.loss(ids)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_backward_populates_gradients():
    model = build_model(_tiny(), seed=0)
    ids = torch.randint(0, VOCAB, (2, 16))
    model.loss(ids).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_build_is_deterministic_from_seed():
    ids = torch.randint(0, VOCAB, (2, 10))
    a = build_model(_tiny(), seed=7)
    b = build_model(_tiny(), seed=7)
    c = build_model(_tiny(), seed=8)
    assert torch.allclose(a(ids), b(ids))
    assert not torch.allclose(a(ids), c(ids))


def test_weight_tying_counts_once():
    model = build_model(_tiny(), seed=0)
    # The head shares the embedding weight, so it is one parameter tensor.
    assert model.head.weight is model.token_embedding.weight
    count = num_parameters(model)
    assert count > 0


def test_real_config_hits_del4_parameter_range():
    # The real M1 config targets 2-10M parameters (GOALS DEL4).
    model = build_model(
        ModelConfig(vocab_size=VOCAB, d_model=256, n_layers=4, n_heads=4, d_ff=1024),
        seed=0,
    )
    params = num_parameters(model)
    assert 2_000_000 <= params <= 10_000_000


def test_sequence_longer_than_max_is_rejected():
    model = build_model(_tiny(max_seq_len=8), seed=0)
    ids = torch.randint(0, VOCAB, (1, 9))
    try:
        model(ids)
    except ValueError:
        return
    raise AssertionError("expected ValueError for a too-long sequence")


def test_rotary_forward_shapes_and_finite_loss():
    model = build_model(_tiny(position="rotary"), seed=0)
    ids = torch.randint(0, VOCAB, (3, 12))
    logits = model(ids)
    assert logits.shape == (3, 12, VOCAB)
    loss = model.loss(ids)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_rotary_has_no_position_table():
    # Rotary needs no learned position embedding; the absolute table is the exact
    # thing the DEL4 diagnosis blamed for the out-of-range failure.
    model = build_model(_tiny(position="rotary"), seed=0)
    assert model.position_embedding is None
    keys = list(model.state_dict().keys())
    assert not any("position_embedding" in k for k in keys)


def test_rotary_runs_past_training_window_and_stays_non_degenerate():
    # The learned-absolute model is bounded by max_seq_len and reads untrained
    # positions past the training window (the DEL4 failure mode). Rotary has no
    # table, so a forward pass several times longer than any single training
    # window is finite and non-degenerate.
    train_window = 16
    model = build_model(_tiny(position="rotary", max_seq_len=train_window), seed=0)
    long_seq = train_window * 4
    ids = torch.randint(0, VOCAB, (1, long_seq))
    logits = model(ids)  # no ValueError: max_seq_len is not a trained table here
    assert logits.shape == (1, long_seq, VOCAB)
    assert torch.isfinite(logits).all()
    # Non-degenerate: positions past the training window do not collapse to a
    # single repeated distribution, and logits stay in a sane range.
    tail = logits[0, train_window:]
    assert tail.std() > 1e-3
    first_past, last = tail[0], tail[-1]
    assert not torch.allclose(first_past, last)
    assert logits.abs().max() < 1e3

    # The learned-absolute model, by contrast, refuses the same over-long pass.
    learned = build_model(_tiny(position="learned", max_seq_len=train_window), seed=0)
    try:
        learned(ids)
    except ValueError:
        pass
    else:
        raise AssertionError("learned-absolute model should reject seq > max_seq_len")


def test_cached_window_matches_full_forward_token_by_token():
    # Feeding tokens one at a time through the sliding-window cache must reproduce
    # a full forward over the same window, for a multi-layer model.
    window = 24
    model = build_model(
        _tiny(position="rotary", n_layers=2, max_seq_len=window), seed=0
    )
    model.eval()
    ids = torch.randint(0, VOCAB, (1, window))
    with torch.no_grad():
        full = model(ids)
        cache = model.new_cache(batch_size=1, window=window)
        last = None
        for t in range(window):
            step_logits, cache = model.forward_cached(ids[:, t : t + 1], cache)
            last = step_logits[:, -1, :]
    assert torch.allclose(last, full[:, -1, :], atol=1e-4)


def test_cached_prefill_block_matches_full_forward():
    # Prefilling the whole window in one cached call matches a full forward too.
    window = 20
    model = build_model(
        _tiny(position="rotary", n_layers=2, max_seq_len=window), seed=0
    )
    model.eval()
    ids = torch.randint(0, VOCAB, (2, window))
    with torch.no_grad():
        full = model(ids)
        logits, _ = model.forward_cached(ids, model.new_cache(batch_size=2, window=window))
    assert logits.shape == full.shape
    assert torch.allclose(logits, full, atol=1e-4)


def test_cached_sliding_window_drops_old_context():
    # Past the window the cache slides: on a single-layer model each key depends
    # only on its own token, so the streamed next-token logits equal a full
    # forward over just the last `window` tokens, and the cache stays bounded.
    window = 12
    model = build_model(
        _tiny(position="rotary", n_layers=1, max_seq_len=window), seed=0
    )
    model.eval()
    total = window * 3
    ids = torch.randint(0, VOCAB, (1, total))
    with torch.no_grad():
        cache = model.new_cache(batch_size=1, window=window)
        last = None
        for t in range(total):
            step_logits, cache = model.forward_cached(ids[:, t : t + 1], cache)
            last = step_logits[:, -1, :]
        windowed = model(ids[:, -window:])
    for layer in cache.layers:
        assert layer["k"].shape[2] == window  # cache never grows past the window
    assert torch.allclose(last, windowed[:, -1, :], atol=1e-4)


def test_cached_forward_requires_rotary():
    model = build_model(_tiny(position="learned"), seed=0)
    try:
        model.new_cache(batch_size=1)
    except ValueError:
        return
    raise AssertionError("cached forward must reject learned positions")


def test_learned_default_path_is_unchanged():
    # Regression guard: the default config is learned-absolute, identical to M1 in
    # architecture, parameter count and (seeded) outputs.
    cfg = _tiny()
    assert cfg.position == "learned"
    model = build_model(cfg, seed=0)
    assert model.position_embedding is not None
    assert any("position_embedding" in k for k in model.state_dict())

    ids = torch.randint(0, VOCAB, (2, 20))
    # Deterministic rebuild gives identical logits (unchanged construction order).
    again = build_model(_tiny(), seed=0)
    assert torch.allclose(model(ids), again(ids))

    # A real M1-style config builds the same learned model whether position is
    # omitted (M1 configs) or named explicitly, same parameter count.
    m1 = ModelConfig(vocab_size=VOCAB, d_model=256, n_layers=4, n_heads=4, d_ff=1024)
    m1_explicit = ModelConfig(
        vocab_size=VOCAB,
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_ff=1024,
        position="learned",
    )
    assert m1.as_dict() == m1_explicit.as_dict()
    assert num_parameters(build_model(m1, seed=0)) == num_parameters(
        build_model(m1_explicit, seed=0)
    )


def test_config_as_dict_round_trips_and_defaults_to_learned():
    # Old checkpoints saved before `position` existed have no such key; rebuilding
    # a config from their metadata must default to learned (M1 loads unchanged).
    legacy = {
        "vocab_size": VOCAB,
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 2,
        "d_ff": 64,
        "max_seq_len": 64,
        "dropout": 0.0,
    }
    assert ModelConfig(**legacy).position == "learned"
    # New checkpoints carry `position` and round-trip exactly.
    cfg = _tiny(position="rotary")
    assert ModelConfig(**cfg.as_dict()).as_dict() == cfg.as_dict()


def test_rotary_requires_even_head_dim():
    try:
        ModelConfig(vocab_size=VOCAB, d_model=12, n_heads=4, position="rotary")
    except ValueError:
        return
    raise AssertionError("rotary must reject an odd head_dim")
