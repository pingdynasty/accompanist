"""Offline, deterministic tests for the DEL4 M1 NLL evaluation harness.

A tiny M1 model is trained on CPU on the committed duet fixture just enough to
produce a valid trained-format checkpoint, then the harness scores it. The
scoring window (``context_window``, the training ``seq_len``) is smaller than the
fixture sequences, so the long-sequence windowing path is exercised. No
``$RUNS_DIR``, MMA, subprocess or network; CPU only.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from accompanist.dataset import read_dataset
from accompanist.m1_nll import M1NLLScorer, accompaniment_token_indices
from accompanist.nll_baselines import accompaniment_tokens
from accompanist.tokenizer import Tokenizer, TokenizerConfig
from accompanist.training import TrainConfig
from accompanist.training.trainer import M1Trainer

FIXTURE = Path(__file__).parent / "fixtures" / "nll_duet"
MAX_SEQ_LEN = 64


def _trained_checkpoint(path: Path, steps: int = 5) -> Path:
    cfg = TrainConfig.from_dict(
        {
            "model": "m1",
            "steps": steps,
            "seed": 0,
            "dataset": str(FIXTURE / "train"),
            "device": "cpu",
            "d_model": 32,
            "n_layers": 1,
            "n_heads": 2,
            "d_ff": 64,
            "max_seq_len": MAX_SEQ_LEN,
            "seq_len": 48,
            "batch_size": 8,
            "lr": 3e-3,
        }
    )
    trainer = M1Trainer(cfg)
    for _ in range(steps):
        trainer.train_step()
    ckpt = path / "trained.ckpt"
    trainer.save(ckpt)
    return ckpt


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    return _trained_checkpoint(tmp_path_factory.mktemp("m1_nll"))


@pytest.fixture(scope="module")
def scorer(checkpoint) -> M1NLLScorer:
    return M1NLLScorer.from_checkpoint(checkpoint)


@pytest.fixture
def splits():
    return {
        split: read_dataset(FIXTURE / split).sequences
        for split in ("train", "validation", "test")
    }


def _accompaniment_position(scorer: M1NLLScorer, ids, *, below=None) -> int:
    for pos in scorer.accompaniment_indices(ids):
        if below is None or pos < below:
            return pos
    raise AssertionError("fixture sequence has no suitable accompaniment token")


# -- token set matches the baselines ----------------------------------------


def test_fixture_sequences_are_longer_than_the_model_context(splits):
    # Windowing is only meaningful if at least one sequence exceeds the context.
    assert max(len(ids) for ids in splits["train"]) > MAX_SEQ_LEN


def test_scored_positions_match_the_baseline_token_set(scorer, splits):
    vocab = scorer.vocab
    for split in ("train", "validation", "test"):
        for ids in splits[split]:
            indices = accompaniment_token_indices(ids, vocab)
            baseline, _ = accompaniment_tokens(ids, vocab)
            assert len(indices) == len(baseline)
            assert [ids[i] for i in indices] == [bt.token_id for bt in baseline]


def test_split_token_count_equals_baseline_count(scorer, splits):
    vocab = scorer.vocab
    expected = sum(
        len(accompaniment_tokens(ids, vocab)[0]) for ids in splits["validation"]
    )
    assert scorer.nll(splits["validation"]).num_tokens == expected


# -- finite NLL, proper distribution, hand recomputation --------------------


def test_split_nll_is_finite_and_positive_over_windowed_sequences(scorer, splits):
    for split in ("validation", "test"):
        result = scorer.nll(splits[split])
        assert result.num_tokens > 0
        assert math.isfinite(result.nll_per_token)
        assert result.nll_per_token > 0.0


def test_distribution_is_a_proper_log_softmax_over_the_full_vocabulary(scorer, splits):
    ids = splits["test"][0]
    pos = _accompaniment_position(scorer, ids, below=MAX_SEQ_LEN)
    logp = scorer.target_logprobs_at(ids, pos)
    assert len(logp) == len(scorer.vocab)
    assert math.isclose(sum(math.exp(v) for v in logp), 1.0, rel_tol=1e-9)


def test_token_nll_equals_direct_log_softmax_recomputation(scorer, splits):
    import torch

    ids = splits["test"][0]
    pos = _accompaniment_position(scorer, ids, below=MAX_SEQ_LEN)

    begin = max(0, pos - scorer.context_window)
    window = torch.tensor([[int(t) for t in ids[begin:pos]]], dtype=torch.long)
    with torch.no_grad():
        logits = scorer.net(window)[0, -1, :]
        expected = -float(torch.log_softmax(logits.double(), dim=-1)[int(ids[pos])])

    assert math.isfinite(expected)
    assert math.isclose(scorer.token_nll_at(ids, pos), expected, rel_tol=1e-9)


def test_token_nlls_align_with_the_accompaniment_indices(scorer, splits):
    ids = splits["validation"][0]
    indices = scorer.accompaniment_indices(ids)
    values = scorer.token_nlls(ids)
    assert len(values) == len(indices)
    assert all(math.isfinite(v) for v in values)
    # Each listed NLL is the per-position NLL at the matching flat index.
    sample = min(range(len(indices)), key=lambda j: indices[j])
    assert math.isclose(
        values[sample], scorer.token_nll_at(ids, indices[sample]), rel_tol=1e-9
    )


def test_batched_token_nlls_match_the_per_position_reference(scorer, splits):
    # The batched path must reproduce the one-window-per-position reference
    # (token_nll_at) for every scored token, including the long-sequence windows.
    for split in ("validation", "test"):
        for ids in splits[split]:
            indices = scorer.accompaniment_indices(ids)
            assert any(pos > scorer.context_window for pos in indices)
            batched = scorer.token_nlls(ids)
            reference = [scorer.token_nll_at(ids, pos) for pos in indices]
            assert len(batched) == len(reference)
            for got, want in zip(batched, reference, strict=True):
                assert math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-6)


# -- causality --------------------------------------------------------------


def test_scoring_a_position_does_not_depend_on_later_tokens(scorer, splits):
    ids = list(splits["test"][0])
    pos = _accompaniment_position(scorer, ids, below=MAX_SEQ_LEN)
    full = scorer.token_nll_at(ids, pos)
    # Dropping everything after the scored token must not change its NLL.
    truncated = scorer.token_nll_at(ids[: pos + 1], pos)
    assert math.isclose(full, truncated, rel_tol=1e-12)
    # Replacing the later tokens with different ones must not change it either.
    altered = ids[: pos + 1] + [int(ids[pos])] * (len(ids) - pos - 1)
    assert math.isclose(full, scorer.token_nll_at(altered, pos), rel_tol=1e-12)


def test_tokenizer_config_round_trips_into_the_scorer(scorer):
    # The scorer carries the checkpoint's tokenizer config so a script can check
    # dataset compatibility; it equals the fixture's default config.
    assert scorer.config is not None
    expected = Tokenizer(TokenizerConfig()).vocab
    assert len(scorer.vocab) == len(expected)


def test_context_window_defaults_to_recorded_training_seq_len(scorer):
    # The fixture trains seq_len 48 inside max_seq_len 64; the scorer must score
    # over the training window, not the model's full context, so the predicted
    # token never lands on an absolute position the model never trained on.
    assert scorer.max_seq_len == MAX_SEQ_LEN
    assert scorer.context_window == 48


def test_explicit_context_window_override_is_respected_and_bounded(checkpoint):
    scorer = M1NLLScorer.from_checkpoint(checkpoint, context_window=32)
    assert scorer.context_window == 32
    with pytest.raises(ValueError):
        M1NLLScorer.from_checkpoint(checkpoint, context_window=MAX_SEQ_LEN + 1)
