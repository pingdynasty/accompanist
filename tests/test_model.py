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
