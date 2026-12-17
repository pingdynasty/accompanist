"""Score a trained M1 model's NLL per accompaniment token (DEL4 M1 evaluation).

A trained M1 model is a next-token language model over the flat multi-voice id
stream of a duet pair. Its DEL4 quality number is negative log-likelihood (NLL)
per token on the accompaniment it predicts, reported so it is directly comparable
with the two probabilistic baselines in :mod:`accompanist.nll_baselines`.

What is scored
--------------
A duet pair is one id sequence with the performer on
:data:`~accompanist.duet.PERFORMER_VOICE` and the accompaniment on
:data:`~accompanist.duet.ACCOMPANIMENT_VOICE`, the performer preceding the
accompaniment at every grid tick. The model is scored on exactly the tokens the
baselines score: every accompaniment-voice token, found by
:func:`accompaniment_token_indices`, which walks the sequence with the same voice
and event bookkeeping as :func:`accompanist.nll_baselines.accompaniment_tokens`
and returns the flat index of each accompaniment token. The flat index is what a
next-token model needs: the token at flat index ``pos`` is the target predicted by
the model's logits at position ``pos - 1`` (the position whose *next* token is the
accompaniment token). The structural scaffold (``BAR``, ``POSITION``, ``VOICE``)
and the performer voice are not scored, matching the baselines.

How the model number is comparable
----------------------------------
The model's logits at ``pos - 1`` condition, causally, on every token before the
accompaniment token: the bar/position scaffold, the performer's event at the same
tick (which precedes the accompaniment at that tick), and the earlier
accompaniment. So the model is conditioned on the performer just as the baselines
are, and NLL is ``-log_softmax(logits)[target]`` in nats, the same units as the
baselines' ``-log p`` and the model's training cross-entropy. The scored token set
is identical to the baselines' by construction, cross-checked in the tests against
:func:`accompanist.nll_baselines.accompaniment_tokens`.

Context window
--------------
The model has a bounded context (``max_seq_len``), but the window it is *scored*
on is the training window ``context_window`` (the trainer's ``seq_len``), which
may be shorter. This matters because the model uses **learned absolute** position
embeddings: training re-bases every window to absolute position 0 and uses
windows of only ``seq_len`` tokens (the ``m1_duet`` run trained ``seq_len`` 256
inside ``max_seq_len`` 512), so the model only ever saw absolute positions
``0 .. seq_len``. Scoring a position from a longer trailing window re-bases it so
the predicted token falls on an absolute position the model never trained on,
whose positional embedding is untrained noise; the resulting logits are garbage
and the NLL exceeds a uniform distribution's. So a position is scored from the
``context_window`` tokens ending just before it — the same window length, and so
the same absolute read position, as training. ``context_window`` defaults to the
training ``seq_len`` recorded in the checkpoint, falling back to ``max_seq_len``
for older checkpoints that do not record it (overridable per call). When a
sequence fits in the window the whole sequence is run once and the per-position
logits are read off directly; the causal attention guarantees a position's logits
depend only on earlier tokens, so a position's NLL never depends on later tokens
either way.

Making long sequences tractable
-------------------------------
A duet pair is tens of thousands of tokens, far longer than the window, so most
scored positions sit past the first ``context_window`` tokens and each needs its
own trailing-``context_window`` window (the model uses learned absolute positions,
so a window cannot be shared across positions without changing what each position
attends to). Scoring one window per position with a separate forward pass is
correct but runs a forward pass per token. :meth:`M1NLLScorer.token_nlls` keeps
exactly the same per-position windows but evaluates them in batches: the scored
positions within the first ``context_window`` tokens are read from a single
forward pass over the leading prefix, and the remaining positions are grouped into
batches of fixed-length windows and run together. The context each position sees
is unchanged (its trailing ``context_window`` tokens), so the per-token NLLs are
the same as the one-window-per-position path within float tolerance; only the
number of forward passes drops. :meth:`token_nll_at` is kept as the reference path
the batched path is checked against.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .duet import ACCOMPANIMENT_VOICE
from .eval.model import TrainedAccompanist, load_checkpoint
from .tokenizer import TokenizerConfig, TokenType, Vocabulary

__all__ = [
    "accompaniment_token_indices",
    "SplitNLL",
    "M1NLLScorer",
]


def accompaniment_token_indices(
    ids: Sequence[int],
    vocab: Vocabulary,
    *,
    accompaniment_voice: int = ACCOMPANIMENT_VOICE,
) -> list[int]:
    """Flat indices of the accompaniment-voice tokens in a duet sequence.

    The sequence is walked once with the same voice/event stepping as
    :func:`accompanist.nll_baselines.accompaniment_tokens`: on a ``VOICE`` token
    the following event is read (four ids for a note onset: kind, pitch, velocity,
    microtiming; one id otherwise), and when the voice is the accompaniment every
    id of that event is recorded. The returned indices therefore line up exactly,
    in order, with the tokens that function scores, so the model is scored on the
    same tokens as the baselines (asserted in the tests).
    """
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        tok = vocab.token_of(ids[i])
        if tok.type is TokenType.VOICE:
            voice = tok.value
            i += 1
            if i >= n:
                break
            ev = vocab.token_of(ids[i])
            event_len = 4 if ev.type is TokenType.NOTE else 1
            if voice == accompaniment_voice:
                out.extend(range(i, i + event_len))
            i += event_len
        else:
            i += 1
    return out


@dataclass(frozen=True)
class SplitNLL:
    """NLL per accompaniment token over a split, with the token count scored."""

    nll_per_token: float
    num_tokens: int


class M1NLLScorer:
    """Scores a trained causal model's NLL per accompaniment token.

    Wraps the loaded network and the vocabulary its ids are drawn from. Build one
    from a trained checkpoint with :meth:`from_checkpoint`; the checkpoint must be
    a trained model (:class:`accompanist.eval.model.TrainedAccompanist`), the
    format the training runner writes.
    """

    def __init__(
        self,
        net,
        vocab: Vocabulary,
        *,
        max_seq_len: int,
        context_window: int | None = None,
        config: TokenizerConfig | None = None,
        accompaniment_voice: int = ACCOMPANIMENT_VOICE,
        batch_size: int = 256,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be >= 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        window = max_seq_len if context_window is None else int(context_window)
        if not 1 <= window <= max_seq_len:
            raise ValueError("context_window must be in 1..max_seq_len")
        self.net = net
        self.vocab = vocab
        self.max_seq_len = max_seq_len
        self.context_window = window
        self.config = config
        self.accompaniment_voice = accompaniment_voice
        self.batch_size = batch_size
        net.eval()

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, *, context_window: int | None = None
    ) -> M1NLLScorer:
        """Load a trained-format checkpoint and wrap its model for scoring.

        The trailing window each token is scored on is ``context_window`` when
        given, else the training ``seq_len`` recorded in the checkpoint, else
        ``max_seq_len`` for checkpoints that predate that record. It must match the
        window the model trained on: the model learned absolute positions only over
        ``0 .. seq_len``, so a longer window scores tokens at untrained positions
        and the NLL is meaningless.
        """
        checkpoint = load_checkpoint(path)
        model = checkpoint.model
        if not isinstance(model, TrainedAccompanist):
            raise ValueError(
                f"checkpoint at {path} is not a trained M1 model; NLL scoring needs "
                "a trained-format checkpoint"
            )
        vocab = Vocabulary(checkpoint.config)
        if len(vocab) != model.net.config.vocab_size:
            raise ValueError(
                "checkpoint tokenizer vocabulary does not match the model vocab size"
            )
        if context_window is None:
            recorded = checkpoint.meta.get("train_seq_len")
            context_window = int(recorded) if recorded else None
        return cls(
            model.net,
            vocab,
            max_seq_len=model.max_seq_len,
            context_window=context_window,
            config=checkpoint.config,
        )

    def accompaniment_indices(self, ids: Sequence[int]) -> list[int]:
        """Flat indices of the accompaniment tokens scored in ``ids``."""
        return accompaniment_token_indices(
            ids, self.vocab, accompaniment_voice=self.accompaniment_voice
        )

    def target_logprobs_at(self, ids: Sequence[int], pos: int) -> list[float]:
        """Full-vocabulary log-softmax distribution predicting the token at ``pos``.

        The context is the up-to-``context_window`` tokens ending at ``pos - 1``;
        the returned vector is ``log_softmax`` over the whole vocabulary, so its
        exponential sums to one. ``-result[ids[pos]]`` is the token's NLL.
        """
        import torch

        if not 1 <= pos < len(ids):
            raise IndexError("pos must be a scorable position in range(1, len(ids))")
        begin = max(0, pos - self.context_window)
        window = [int(t) for t in ids[begin:pos]]
        with torch.no_grad():
            logits = self.net(torch.tensor([window], dtype=torch.long))[0, -1, :]
            logp = torch.log_softmax(logits.double(), dim=-1)
        return logp.tolist()

    def token_nll_at(self, ids: Sequence[int], pos: int) -> float:
        """NLL in nats of the token at flat index ``pos`` given its causal context."""
        return -self.target_logprobs_at(ids, pos)[int(ids[pos])]

    def token_nlls(self, ids: Sequence[int]) -> list[float]:
        """Per-token NLL for every accompaniment token in ``ids``, in index order.

        Equivalent to ``[self.token_nll_at(ids, pos) for pos in
        self.accompaniment_indices(ids)]`` but evaluated in batches so a long
        sequence takes a handful of forward passes instead of one per token. Each
        scored position still sees exactly its trailing ``context_window`` tokens:
        positions within the first ``context_window`` tokens are read from one
        forward pass over the leading prefix (their full causal context), and
        later positions are grouped into batches of their own fixed-length
        trailing windows. Results match the per-position path within float
        tolerance.
        """
        import torch

        indices = self.accompaniment_indices(ids)
        if not indices:
            return []
        ml = self.context_window
        id_tensor = torch.tensor([int(t) for t in ids], dtype=torch.long)
        nll: dict[int, float] = {}

        prefix_positions = [pos for pos in indices if pos <= ml]
        windowed_positions = [pos for pos in indices if pos > ml]

        with torch.no_grad():
            if prefix_positions:
                prefix_len = min(len(ids), ml)
                logits = self.net(id_tensor[:prefix_len].unsqueeze(0))[0]
                logp = torch.log_softmax(logits.double(), dim=-1)
                for pos in prefix_positions:
                    nll[pos] = -float(logp[pos - 1, int(id_tensor[pos])])
            for start in range(0, len(windowed_positions), self.batch_size):
                chunk = windowed_positions[start : start + self.batch_size]
                windows = torch.stack([id_tensor[pos - ml : pos] for pos in chunk])
                logits = self.net(windows)[:, -1, :]
                logp = torch.log_softmax(logits.double(), dim=-1)
                for row, pos in enumerate(chunk):
                    nll[pos] = -float(logp[row, int(id_tensor[pos])])

        return [nll[pos] for pos in indices]

    def nll(self, pairs: Sequence[Sequence[int]]) -> SplitNLL:
        """NLL per accompaniment token over ``pairs`` (one duet sequence each)."""
        total = 0.0
        count = 0
        for ids in pairs:
            for value in self.token_nlls(ids):
                total += value
                count += 1
        if count == 0:
            raise ValueError("no accompaniment tokens to score")
        return SplitNLL(total / count, count)
