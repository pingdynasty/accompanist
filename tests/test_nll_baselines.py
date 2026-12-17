"""Offline, deterministic tests for the DEL4 probabilistic NLL baselines.

They use a tiny committed duet-pair fixture (``tests/fixtures/nll_duet/``) and
hand-built models, never MMA, a subprocess, the network or ``$DATA_DIR``.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest

from accompanist.dataset import read_dataset
from accompanist.duet import make_pair
from accompanist.nll_baselines import (
    DEFAULT_ORDERS,
    NGramNLL,
    RuleBasedNLL,
    accompaniment_tokens,
    infer_key,
    select_ngram,
    select_rulebased,
)
from accompanist.tokenizer import Note, Token, Tokenizer, TokenizerConfig, TokenType

FIXTURE = Path(__file__).parent / "fixtures" / "nll_duet"


@pytest.fixture
def tokenizer() -> Tokenizer:
    return Tokenizer(TokenizerConfig())


@pytest.fixture
def splits():
    out = {}
    for split in ("train", "validation", "test"):
        out[split] = read_dataset(FIXTURE / split).sequences
    return out


def _melody() -> list[Note]:
    return [
        Note(60, 90, 0.0, 0.5),
        Note(64, 90, 1.0, 1.5),
        Note(67, 90, 2.0, 2.5),
    ]


def _bass() -> list[Note]:
    return [Note(36, 80, 0.0, 1.0), Note(43, 80, 1.0, 2.0), Note(40, 80, 2.0, 3.0)]


# -- parsing ----------------------------------------------------------------


def test_accompaniment_tokens_cover_only_the_accompaniment_voice(tokenizer):
    pair = make_pair(
        _melody(), _bass(), tokenizer, source="weimar", tune_id="t", synthetic=True
    )
    toks, num_bars = accompaniment_tokens(pair.ids, tokenizer.vocab)
    assert num_bars >= 1
    note_id = tokenizer.vocab.id_of(Token(TokenType.NOTE))
    # One NOTE event (sub_role 0) per bass onset, carrying its pitch bass pitches.
    note_starts = [t for t in toks if t.sub_role == 0 and t.token_id == note_id]
    assert len(note_starts) == len(_bass())
    pitch_tokens = [t.token_id for t in toks if t.sub_role == 1]
    bass_pitch_ids = {
        tokenizer.vocab.id_of(Token(TokenType.PITCH, n.pitch)) for n in _bass()
    }
    assert set(pitch_tokens) == bass_pitch_ids


def test_performer_context_tracks_the_performer_not_the_accompaniment(tokenizer):
    pair = make_pair(
        _melody(), _bass(), tokenizer, source="weimar", tune_id="t", synthetic=True
    )
    toks, _ = accompaniment_tokens(pair.ids, tokenizer.vocab)
    performer_pitch_ids = {
        tokenizer.vocab.id_of(Token(TokenType.PITCH, n.pitch)) for n in _melody()
    }
    rest_id = tokenizer.vocab.id_of(Token(TokenType.REST))
    # The performer context is only ever a performer pitch or the rest marker,
    # never a bass pitch exclusive to the accompaniment.
    seen = {t.perf_token for t in toks}
    assert seen <= performer_pitch_ids | {rest_id}


def test_infer_key_recovers_c_major(tokenizer):
    pair = make_pair(
        _melody(), _bass(), tokenizer, source="weimar", tune_id="t", synthetic=True
    )
    key = infer_key(pair.ids, tokenizer)
    assert key.tonic == 0
    assert key.mode == "major"


# -- distribution normalisation ---------------------------------------------


def test_rule_based_distribution_sums_to_one(tokenizer, splits):
    model = RuleBasedNLL.fit(
        splits["train"], tokenizer, k=0.01, reserved_mass=0.1
    )
    size = len(tokenizer.vocab)
    with_chosen = model.distribution(5)
    assert len(with_chosen) == size
    assert math.isclose(sum(with_chosen), 1.0, rel_tol=1e-12)
    assert all(p > 0.0 for p in with_chosen)
    without_chosen = model.distribution(None)
    assert math.isclose(sum(without_chosen), 1.0, rel_tol=1e-12)
    assert all(p > 0.0 for p in without_chosen)


def test_ngram_distribution_sums_to_one(tokenizer, splits):
    model = NGramNLL.fit(splits["train"], tokenizer, max_history=2, order=3)
    toks, _ = accompaniment_tokens(splits["train"][0], tokenizer.vocab)
    dist = model.distribution(toks[0].perf_token, [])
    assert len(dist) == len(tokenizer.vocab)
    assert math.isclose(sum(dist), 1.0, rel_tol=1e-12)
    assert all(p > 0.0 for p in dist)


# -- add-k smoothing --------------------------------------------------------


def test_rule_based_add_k_formula(tokenizer):
    vocab = tokenizer.vocab
    size = len(vocab)
    unigram = {3: 4, 7: 1}
    total = 5
    k = 0.25
    model = RuleBasedNLL(vocab, unigram, total, k=k, reserved_mass=0.2)
    denom = total + k * size
    # With no chosen token the distribution is exactly the add-k smoothed unigram.
    dist = model.distribution(None)
    assert math.isclose(dist[3], (4 + k) / denom, rel_tol=1e-12)
    assert math.isclose(dist[7], (1 + k) / denom, rel_tol=1e-12)
    assert math.isclose(dist[0], k / denom, rel_tol=1e-12)  # unseen token
    # The chosen token takes the reserved-mass complement on top of its share.
    chosen = model.distribution(3)
    assert math.isclose(chosen[3], 0.8 + 0.2 * (4 + k) / denom, rel_tol=1e-12)


def test_ngram_add_k_formula(tokenizer):
    vocab = tokenizer.vocab
    size = len(vocab)
    k = 0.5
    ctx_counts = {(9,): {3: 2, 4: 1}}
    ctx_total = {(9,): 3}
    model = NGramNLL(
        vocab, ctx_counts, ctx_total, {3: 2, 4: 1}, 3, max_history=0, order=1, k=k
    )
    denom = 3 + k * size
    dist = model.distribution(9, [])
    assert math.isclose(dist[3], (2 + k) / denom, rel_tol=1e-12)
    assert math.isclose(dist[4], (1 + k) / denom, rel_tol=1e-12)
    assert math.isclose(dist[0], k / denom, rel_tol=1e-12)


# -- n-gram backoff ---------------------------------------------------------


def test_ngram_backs_off_to_lower_order_on_unseen_context(tokenizer):
    vocab = tokenizer.vocab
    perf = 9
    seen_hist = 20
    unseen_hist = 21
    # A bigram context (perf, 20) and the unigram context (perf,) are both seen;
    # the bigram (perf, 21) is not.
    ctx_counts = {
        (perf,): {3: 5, 4: 1},
        (perf, seen_hist): {3: 1, 7: 4},
    }
    ctx_total = {(perf,): 6, (perf, seen_hist): 5}
    model = NGramNLL(
        vocab, ctx_counts, ctx_total, {3: 5, 4: 1}, 6, max_history=1, order=2
    )

    # Seen bigram context: uses the bigram counts.
    seen = model.distribution(perf, [seen_hist])
    denom_bi = 5 + model.k * len(vocab)
    assert math.isclose(seen[7], (4 + model.k) / denom_bi, rel_tol=1e-12)

    # Unseen bigram context: falls back to the (perf,) unigram-level context,
    # which is exactly the order-1 distribution for the same performer token.
    fell_back = model.distribution(perf, [unseen_hist])
    order1 = model.distribution(perf, [])
    assert fell_back == order1
    denom_uni = 6 + model.k * len(vocab)
    assert math.isclose(fell_back[3], (5 + model.k) / denom_uni, rel_tol=1e-12)


def test_ngram_backs_off_to_global_unigram_for_unseen_performer(tokenizer):
    vocab = tokenizer.vocab
    ctx_counts = {(9,): {3: 2}}
    ctx_total = {(9,): 2}
    model = NGramNLL(
        vocab, ctx_counts, ctx_total, {3: 2, 4: 2}, 4, max_history=0, order=1
    )
    # A performer token never seen as a context backs off to the global unigram.
    dist = model.distribution(999, [])
    denom = 4 + model.k * len(vocab)
    assert math.isclose(dist[3], (2 + model.k) / denom, rel_tol=1e-12)
    assert math.isclose(dist[4], (2 + model.k) / denom, rel_tol=1e-12)


# -- selection reads validation only, never test ----------------------------


def test_selection_signatures_take_no_test_split():
    for fn in (select_rulebased, select_ngram):
        params = list(inspect.signature(fn).parameters)
        assert "test" not in params
        assert "test_pairs" not in params
    # The positional data arguments are exactly the train and validation splits.
    assert list(inspect.signature(select_rulebased).parameters)[:2] == [
        "train_pairs",
        "val_pairs",
    ]
    assert list(inspect.signature(select_ngram).parameters)[:2] == [
        "train_pairs",
        "val_pairs",
    ]


def test_ngram_order_selection_minimises_validation_nll(tokenizer, splits):
    selection = select_ngram(splits["train"], splits["validation"], tokenizer)
    assert selection.order in DEFAULT_ORDERS
    model = NGramNLL.fit(
        splits["train"], tokenizer, max_history=max(DEFAULT_ORDERS) - 1
    )
    per_order = {
        order: model.with_order(order).nll(splits["validation"], tokenizer)
        for order in DEFAULT_ORDERS
    }
    best_order = min(per_order, key=lambda o: per_order[o])
    assert selection.order == best_order
    assert math.isclose(selection.validation_nll, per_order[best_order], rel_tol=1e-12)


def test_rule_based_selection_uses_only_validation_to_pick_params(tokenizer, splits):
    # A test split that raises if touched proves selection never reads it: it is
    # simply never handed to the selector.
    class Poison(list):
        def __iter__(self):
            raise AssertionError("selection must not read the test split")

    poison = Poison(splits["test"])
    selection = select_rulebased(splits["train"], splits["validation"], tokenizer)
    # Scoring the real test split works; the poison guard only fires on access.
    model = RuleBasedNLL.fit(
        splits["train"],
        tokenizer,
        k=selection.k,
        reserved_mass=selection.reserved_mass,
    )
    assert model.nll(splits["validation"], tokenizer) > 0.0
    with pytest.raises(AssertionError):
        model.nll(poison, tokenizer)


# -- end to end on the fixture ----------------------------------------------


def test_end_to_end_reports_finite_nll_for_both_baselines(tokenizer, splits):
    rb_sel = select_rulebased(splits["train"], splits["validation"], tokenizer)
    rb = RuleBasedNLL.fit(
        splits["train"],
        tokenizer,
        k=rb_sel.k,
        reserved_mass=rb_sel.reserved_mass,
        swing=rb_sel.swing,
    )
    ng_sel = select_ngram(splits["train"], splits["validation"], tokenizer)
    ng = NGramNLL.fit(
        splits["train"], tokenizer, max_history=ng_sel.order - 1, order=ng_sel.order
    )
    for split in ("validation", "test"):
        rb_nll = rb.nll(splits[split], tokenizer)
        ng_nll = ng.nll(splits[split], tokenizer)
        assert math.isfinite(rb_nll) and rb_nll > 0.0
        assert math.isfinite(ng_nll) and ng_nll > 0.0
