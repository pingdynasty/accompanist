"""Probabilistic NLL baselines over the accompaniment voice of a duet pair.

A trained M1 model is a next-token language model; its quality is reported as
negative log-likelihood (NLL) per token on the accompaniment it predicts. A
rule-based accompanist and a plain n-gram give no probabilities on their own, so
this module turns each into a proper probability model over the tokenizer
vocabulary and scores it on exactly the tokens the model is scored on: the
accompaniment voice of each duet pair, conditioned on the performer.

What is scored
--------------
A duet pair is one multi-voice id sequence with the performer on
:data:`~accompanist.duet.PERFORMER_VOICE` and the accompaniment on
:data:`~accompanist.duet.ACCOMPANIMENT_VOICE`, the performer preceding the
accompaniment at every grid tick. :func:`accompaniment_tokens` walks a sequence
and returns, for each accompaniment-voice token, its id, the tick it sits on, its
role inside the voice event (the event kind, then a note's pitch, velocity and
microtiming) and the performer's current token at that tick. Only these
accompaniment tokens are scored; the structural scaffold (``BAR``, ``POSITION``,
``VOICE``) and the performer voice are not.

Each baseline exposes, at every scored position, a distribution over the whole
vocabulary that sums to one, and NLL per token is the mean of ``-log p`` (natural
log, so the units match the model's cross-entropy) over the scored tokens.

The two baselines
-----------------
:class:`RuleBasedNLL` wraps the rule-based accompanist. For each tick it computes
the accompaniment token the rule-based accompanist would play and gives that
*chosen* token most of the probability mass; the reserved mass is spread over the
vocabulary by an add-k smoothed unigram estimated from the training split. The
reserved mass and k are selected on the validation split.

:class:`NGramNLL` is an n-gram over the accompaniment token stream conditioned on
the performer's current token, with Katz-style backoff to a shorter accompaniment
history (and finally to a performer-free unigram) whenever the fuller context was
never seen in training. The order is selected on the validation split.

Selection never reads the test split: :func:`select_rulebased` and
:func:`select_ngram` take only the training and validation splits.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from .baseline import Key, RuleBasedAccompanist
from .duet import ACCOMPANIMENT_VOICE, PERFORMER_VOICE
from .engine.responder import ResponderContext
from .tokenizer import Note, Token, Tokenizer, TokenType, Vocabulary

__all__ = [
    "AccompToken",
    "accompaniment_tokens",
    "infer_key",
    "RuleBasedNLL",
    "NGramNLL",
    "DEFAULT_K_GRID",
    "DEFAULT_MASS_GRID",
    "DEFAULT_ORDERS",
    "DEFAULT_NGRAM_K",
    "select_rulebased",
    "select_ngram",
]


@dataclass(frozen=True)
class AccompToken:
    """One accompaniment-voice token to score, with the context it is scored in.

    ``sub_role`` indexes the token within its voice event: ``0`` is the event
    kind (rest, hold or note), and for a note onset ``1``/``2``/``3`` are the
    pitch, velocity and microtiming. ``perf_token`` is the performer's current
    token id at ``tick`` (the sounding pitch token, or the rest marker when the
    performer is silent), the single performer token the baselines condition on.
    """

    token_id: int
    tick: int
    sub_role: int
    perf_token: int


def accompaniment_tokens(
    ids: Sequence[int],
    vocab: Vocabulary,
    *,
    performer_voice: int = PERFORMER_VOICE,
    accompaniment_voice: int = ACCOMPANIMENT_VOICE,
) -> tuple[list[AccompToken], int]:
    """Return the accompaniment-voice tokens of a duet sequence and its bar count.

    The sequence is walked once, mirroring the tokenizer's own grid bookkeeping.
    The performer voice is emitted before the accompaniment voice at each tick, so
    the performer's current token is known by the time the accompaniment tokens of
    the same tick are read.
    """
    rest_id = vocab.id_of(Token(TokenType.REST))
    spbar = vocab.config.steps_per_bar
    out: list[AccompToken] = []
    bar = -1
    position = 0
    num_bars = 0
    perf_ctx = rest_id
    perf_active_pitch_id: int | None = None
    i = 0
    n = len(ids)
    while i < n:
        tok = vocab.token_of(ids[i])
        tt = tok.type
        if tt is TokenType.BAR:
            bar += 1
            num_bars = bar + 1
            i += 1
        elif tt is TokenType.POSITION:
            position = tok.value
            i += 1
        elif tt is TokenType.VOICE:
            voice = tok.value
            i += 1
            if i >= n:
                break
            ev = vocab.token_of(ids[i])
            event_len = 4 if ev.type is TokenType.NOTE else 1
            tick = max(bar, 0) * spbar + position
            if voice == performer_voice:
                if ev.type is TokenType.NOTE:
                    perf_active_pitch_id = ids[i + 1]
                    perf_ctx = perf_active_pitch_id
                elif ev.type is TokenType.REST:
                    perf_active_pitch_id = None
                    perf_ctx = rest_id
                elif ev.type is TokenType.HOLD:
                    perf_ctx = (
                        perf_active_pitch_id
                        if perf_active_pitch_id is not None
                        else rest_id
                    )
            elif voice == accompaniment_voice:
                for j in range(event_len):
                    out.append(AccompToken(ids[i + j], tick, j, perf_ctx))
            i += event_len
        else:
            i += 1
    return out, num_bars


def infer_key(ids: Sequence[int], tokenizer: Tokenizer) -> Key:
    """Estimate a major or minor key for a pair by duration-weighted scale fit.

    The rule-based accompanist is told a key before it plays. For scoring we give
    it the key whose scale best covers the pair's notes, weighted by duration, so
    the chosen key is deterministic for a given pair. Ties break towards the lower
    tonic and major before minor.
    """
    notes = tokenizer.decode_ids(list(ids))
    weight = [0.0] * 12
    for note in notes:
        weight[note.pitch % 12] += max(note.end - note.start, 0.0)
    best_score = -1.0
    best_key = Key(0, "major")
    for mode in ("major", "minor"):
        for tonic in range(12):
            pcs = Key(tonic, mode).pitch_classes()
            score = sum(w for pc, w in enumerate(weight) if pc in pcs)
            if score > best_score + 1e-12:
                best_score = score
                best_key = Key(tonic, mode)
    return best_key


def _rulebased_chosen(
    tokenizer: Tokenizer, num_bars: int, key: Key, swing: float
) -> dict[int, dict[int, int]]:
    """Token the rule-based accompanist would play at each tick, by sub-role.

    The rule-based accompanist is run tick by tick, its output notes are encoded
    on the accompaniment voice, and the resulting voice events are indexed by
    ``tick -> {sub_role: token_id}`` so a scored token can look up what the
    rule-based accompanist chose at the same position.
    """
    config = tokenizer.config
    step = config.step_in_beats
    num_ticks = num_bars * config.steps_per_bar
    acc = RuleBasedAccompanist(key=key, swing=swing)
    acc.reset()
    notes: list[Note] = []
    for tick in range(num_ticks):
        context = ResponderContext(tick=tick, config=config)
        for out in acc.respond(context):
            duration = max(1, out.duration_ticks)
            notes.append(
                Note(
                    out.pitch,
                    out.velocity,
                    tick * step,
                    (tick + duration) * step,
                    ACCOMPANIMENT_VOICE,
                )
            )
    chosen: dict[int, dict[int, int]] = {}
    if not notes:
        return chosen
    enc_ids = tokenizer.vocab.encode_ids(tokenizer.encode(notes))
    rb_tokens, _ = accompaniment_tokens(enc_ids, tokenizer.vocab)
    for ct in rb_tokens:
        chosen.setdefault(ct.tick, {})[ct.sub_role] = ct.token_id
    return chosen


class RuleBasedNLL:
    """The rule-based accompanist turned into a probability model.

    At a scored position the chosen token (what the rule-based accompanist plays
    there) gets ``1 - reserved_mass`` of the probability; the rest is spread over
    the whole vocabulary by an add-k smoothed unigram estimated from the training
    accompaniment tokens. When the rule-based accompanist has no token for a
    position (for example a note's pitch where it plays a rest), the position
    falls back to the smoothed unigram alone. Every per-token distribution sums to
    one over the vocabulary.
    """

    def __init__(
        self,
        vocab: Vocabulary,
        unigram: dict[int, int],
        total: int,
        *,
        k: float,
        reserved_mass: float,
        swing: float = 0.5,
    ) -> None:
        if not 0.0 <= reserved_mass <= 1.0:
            raise ValueError("reserved_mass must be in [0, 1]")
        if k <= 0.0:
            raise ValueError("k must be positive")
        self.vocab = vocab
        self.size = len(vocab)
        self.unigram = unigram
        self.total = total
        self.k = k
        self.reserved_mass = reserved_mass
        self.swing = swing
        self._denom = total + k * self.size

    @classmethod
    def fit(
        cls,
        pairs: Sequence[Sequence[int]],
        tokenizer: Tokenizer,
        *,
        k: float,
        reserved_mass: float,
        swing: float = 0.5,
    ) -> RuleBasedNLL:
        """Estimate the smoothing unigram from ``pairs`` (the training split)."""
        unigram, total = _unigram_counts(pairs, tokenizer.vocab)
        return cls(
            tokenizer.vocab,
            unigram,
            total,
            k=k,
            reserved_mass=reserved_mass,
            swing=swing,
        )

    def _unigram_prob(self, token_id: int) -> float:
        return (self.unigram.get(token_id, 0) + self.k) / self._denom

    def distribution(self, chosen_id: int | None) -> list[float]:
        """The full per-token distribution for a chosen token (sums to one)."""
        base = [self._unigram_prob(t) for t in range(self.size)]
        if chosen_id is None:
            return base
        dist = [self.reserved_mass * p for p in base]
        dist[chosen_id] += 1.0 - self.reserved_mass
        return dist

    def token_prob(self, token_id: int, chosen_id: int | None) -> float:
        """Probability of ``token_id`` given the rule-based chosen token."""
        prob = self._unigram_prob(token_id)
        if chosen_id is None:
            return prob
        prob *= self.reserved_mass
        if token_id == chosen_id:
            prob += 1.0 - self.reserved_mass
        return prob

    def targets(
        self, pairs: Sequence[Sequence[int]], tokenizer: Tokenizer
    ) -> list[tuple[int, int | None]]:
        """``(actual token, rule-based chosen token)`` for every scored position.

        The chosen tokens depend only on the pair, not on ``k`` or the reserved
        mass, so a split's targets can be computed once and reused while those two
        parameters are swept.
        """
        rest_id = tokenizer.vocab.id_of(Token(TokenType.REST))
        pairs_out: list[tuple[int, int | None]] = []
        for ids in pairs:
            toks, num_bars = accompaniment_tokens(ids, tokenizer.vocab)
            key = infer_key(ids, tokenizer)
            chosen = _rulebased_chosen(tokenizer, num_bars, key, self.swing)
            for ct in toks:
                at_tick = chosen.get(ct.tick)
                if at_tick is not None:
                    chosen_id = at_tick.get(ct.sub_role)
                else:
                    chosen_id = rest_id if ct.sub_role == 0 else None
                pairs_out.append((ct.token_id, chosen_id))
        return pairs_out

    def nll_over_targets(self, targets: Sequence[tuple[int, int | None]]) -> float:
        """Mean ``-log p`` over precomputed ``(actual, chosen)`` targets."""
        if not targets:
            raise ValueError("no tokens to score")
        total = 0.0
        for actual, chosen in targets:
            total -= math.log(self.token_prob(actual, chosen))
        return total / len(targets)

    def nll(self, pairs: Sequence[Sequence[int]], tokenizer: Tokenizer) -> float:
        """NLL per accompaniment token over ``pairs``."""
        return self.nll_over_targets(self.targets(pairs, tokenizer))


class NGramNLL:
    """An n-gram over the accompaniment voice conditioned on the performer token.

    Counts are built once up to :attr:`max_history` accompaniment-history tokens.
    Scoring at a position tries the fullest context ``(performer token, recent
    accompaniment tokens)`` the chosen order allows and backs off to a shorter
    accompaniment history whenever a context was never seen in training, down to
    the performer token alone and finally to a performer-free unigram. The
    selected context's counts are add-k smoothed over the whole vocabulary, so the
    per-token distribution is proper and never zero.
    """

    def __init__(
        self,
        vocab: Vocabulary,
        ctx_counts: dict[tuple[int, ...], dict[int, int]],
        ctx_total: dict[tuple[int, ...], int],
        unigram: dict[int, int],
        unigram_total: int,
        *,
        max_history: int,
        order: int,
        k: float = 0.1,
    ) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        if order - 1 > max_history:
            raise ValueError("order exceeds the fitted history length")
        if k <= 0.0:
            raise ValueError("k must be positive")
        self.vocab = vocab
        self.size = len(vocab)
        self.ctx_counts = ctx_counts
        self.ctx_total = ctx_total
        self.unigram = unigram
        self.unigram_total = unigram_total
        self.max_history = max_history
        self.order = order
        self.k = k

    @classmethod
    def fit(
        cls,
        pairs: Sequence[Sequence[int]],
        tokenizer: Tokenizer,
        *,
        max_history: int,
        order: int | None = None,
        k: float = 0.1,
    ) -> NGramNLL:
        """Count contexts up to ``max_history`` over the training ``pairs``."""
        ctx_counts: dict[tuple[int, ...], dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        ctx_total: dict[tuple[int, ...], int] = defaultdict(int)
        unigram: dict[int, int] = defaultdict(int)
        unigram_total = 0
        for seq, perf in _parse_pairs(pairs, tokenizer.vocab):
            for i, token_id in enumerate(seq):
                for h in range(0, max_history + 1):
                    if i - h < 0:
                        break
                    ctx = (perf[i], *seq[i - h : i])
                    ctx_counts[ctx][token_id] += 1
                    ctx_total[ctx] += 1
                unigram[token_id] += 1
                unigram_total += 1
        return cls(
            tokenizer.vocab,
            {c: dict(v) for c, v in ctx_counts.items()},
            dict(ctx_total),
            dict(unigram),
            unigram_total,
            max_history=max_history,
            order=order if order is not None else max_history + 1,
        )

    def with_order(self, order: int) -> NGramNLL:
        """A view of the same counts scored at a different order."""
        return NGramNLL(
            self.vocab,
            self.ctx_counts,
            self.ctx_total,
            self.unigram,
            self.unigram_total,
            max_history=self.max_history,
            order=order,
            k=self.k,
        )

    def _resolve_context(
        self, perf_token: int, history: Sequence[int]
    ) -> tuple[dict[int, int], int]:
        """Back off to the fullest seen context's counts for this position."""
        want = min(self.order - 1, len(history))
        for h in range(want, -1, -1):
            ctx = (perf_token, *history[len(history) - h :]) if h else (perf_token,)
            total = self.ctx_total.get(ctx)
            if total:
                return self.ctx_counts[ctx], total
        return self.unigram, self.unigram_total

    def distribution(self, perf_token: int, history: Sequence[int]) -> list[float]:
        """The full per-token distribution at a position (sums to one)."""
        counts, total = self._resolve_context(perf_token, history)
        denom = total + self.k * self.size
        return [(counts.get(t, 0) + self.k) / denom for t in range(self.size)]

    def token_prob(
        self, token_id: int, perf_token: int, history: Sequence[int]
    ) -> float:
        """Probability of ``token_id`` in the backed-off context."""
        counts, total = self._resolve_context(perf_token, history)
        denom = total + self.k * self.size
        return (counts.get(token_id, 0) + self.k) / denom

    def nll(self, pairs: Sequence[Sequence[int]], tokenizer: Tokenizer) -> float:
        """NLL per accompaniment token over ``pairs`` at the current order."""
        return self._nll_parsed(_parse_pairs(pairs, self.vocab))

    def _nll_parsed(
        self, parsed: Sequence[tuple[list[int], list[int]]]
    ) -> float:
        total = 0.0
        count = 0
        window = self.order - 1
        for seq, perf in parsed:
            for i, token_id in enumerate(seq):
                history = seq[max(0, i - window) : i]
                total -= math.log(self.token_prob(token_id, perf[i], history))
                count += 1
        if count == 0:
            raise ValueError("no tokens to score")
        return total / count


def _unigram_counts(
    pairs: Sequence[Sequence[int]], vocab: Vocabulary
) -> tuple[dict[int, int], int]:
    counts: dict[int, int] = defaultdict(int)
    total = 0
    for ids in pairs:
        toks, _ = accompaniment_tokens(ids, vocab)
        for ct in toks:
            counts[ct.token_id] += 1
            total += 1
    return dict(counts), total


def _parse_pairs(
    pairs: Sequence[Sequence[int]], vocab: Vocabulary
) -> list[tuple[list[int], list[int]]]:
    """Parse each pair once into its accompaniment token and performer-context lists."""
    out: list[tuple[list[int], list[int]]] = []
    for ids in pairs:
        toks, _ = accompaniment_tokens(ids, vocab)
        out.append(([ct.token_id for ct in toks], [ct.perf_token for ct in toks]))
    return out


# Candidate parameter grids. The rule-based reserved mass and k, and the n-gram
# order, are selected from these on the validation split.
DEFAULT_K_GRID = (0.001, 0.01, 0.1, 1.0)
DEFAULT_MASS_GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
DEFAULT_ORDERS = (1, 2, 3, 4)
DEFAULT_NGRAM_K = 0.1


@dataclass(frozen=True)
class RuleBasedSelection:
    """The validation-selected rule-based parameters and their validation NLL."""

    k: float
    reserved_mass: float
    validation_nll: float
    swing: float


def select_rulebased(
    train_pairs: Sequence[Sequence[int]],
    val_pairs: Sequence[Sequence[int]],
    tokenizer: Tokenizer,
    *,
    k_grid: Sequence[float] = DEFAULT_K_GRID,
    mass_grid: Sequence[float] = DEFAULT_MASS_GRID,
    swing: float = 0.5,
) -> RuleBasedSelection:
    """Pick the rule-based k and reserved mass by lowest validation NLL.

    Reads only the training split (for the smoothing unigram) and the validation
    split (for scoring); it never receives the test split.
    """
    unigram, total = _unigram_counts(train_pairs, tokenizer.vocab)
    probe = RuleBasedNLL(
        tokenizer.vocab, unigram, total, k=k_grid[0], reserved_mass=mass_grid[0],
        swing=swing,
    )
    val_targets = probe.targets(val_pairs, tokenizer)
    best: RuleBasedSelection | None = None
    for k in k_grid:
        for mass in mass_grid:
            model = RuleBasedNLL(
                tokenizer.vocab, unigram, total, k=k, reserved_mass=mass, swing=swing
            )
            nll = model.nll_over_targets(val_targets)
            if best is None or nll < best.validation_nll - 1e-12:
                best = RuleBasedSelection(k, mass, nll, swing)
    assert best is not None
    return best


@dataclass(frozen=True)
class NGramSelection:
    """The validation-selected n-gram order and its validation NLL."""

    order: int
    k: float
    validation_nll: float


def select_ngram(
    train_pairs: Sequence[Sequence[int]],
    val_pairs: Sequence[Sequence[int]],
    tokenizer: Tokenizer,
    *,
    orders: Sequence[int] = DEFAULT_ORDERS,
    k: float = DEFAULT_NGRAM_K,
) -> NGramSelection:
    """Pick the n-gram order by lowest validation NLL.

    Reads only the training split (for the counts) and the validation split (for
    scoring); it never receives the test split.
    """
    max_history = max(orders) - 1
    model = NGramNLL.fit(train_pairs, tokenizer, max_history=max_history, k=k)
    parsed_val = _parse_pairs(val_pairs, tokenizer.vocab)
    best: NGramSelection | None = None
    for order in orders:
        nll = model.with_order(order)._nll_parsed(parsed_val)
        if best is None or nll < best.validation_nll - 1e-12:
            best = NGramSelection(order, k, nll)
    assert best is not None
    return best
