"""The M1 small causal model over the project tokenizer vocabulary (DEL4).

A decoder-only transformer that reads a stream of tokenizer ids and predicts the
next id, trained with next-token cross-entropy. It does not define the grid or
the vocabulary: ids come from :class:`accompanist.tokenizer.Vocabulary` /
``Tokenizer.encode_ids`` and the model only needs the vocabulary size.

Size is set by :class:`ModelConfig`. The real M1 config targets 2-10M parameters
(``d_model`` 256, four layers at the default vocabulary); the tests use tiny dims
(small ``d_model``, one or two layers, short sequences) so they run in seconds on
CPU. Construction is deterministic: :func:`build_model` seeds the generator before
creating the weights, so the same config and seed give the same initial model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

__all__ = ["ModelConfig", "CausalModel", "build_model", "num_parameters"]


@dataclass(frozen=True)
class ModelConfig:
    """Dimensions of the causal model.

    ``vocab_size`` must match the tokenizer vocabulary the ids come from.
    ``max_seq_len`` bounds the learned positional embedding, so inputs longer than
    it are not supported. ``d_model`` must be divisible by ``n_heads``.
    """

    vocab_size: int
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024
    max_seq_len: int = 512
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        if self.max_seq_len < 1:
            raise ValueError("max_seq_len must be >= 1")

    def as_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "max_seq_len": self.max_seq_len,
            "dropout": self.dropout,
        }


class _CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = x.shape
        qkv = self.qkv(x).reshape(batch, seq, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dropout = self.dropout if self.training else 0.0
        out = nn.functional.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout, is_causal=True
        )
        out = out.transpose(1, 2).reshape(batch, seq, dim)
        return self.proj(out)


class _Block(nn.Module):
    """A pre-norm transformer block: causal attention then a feed-forward MLP."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = _CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class CausalModel(nn.Module):
    """Decoder-only transformer producing next-token logits over the vocabulary.

    ``forward`` maps a batch of id sequences ``(batch, seq)`` to logits
    ``(batch, seq, vocab_size)``. :meth:`loss` is the next-token cross-entropy,
    the training objective, shifting the targets by one position.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.n_layers))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying keeps the parameter count down and couples input and output
        # representations, standard for a small language model.
        self.head.weight = self.token_embedding.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        batch, seq = ids.shape
        if seq > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {seq} exceeds max_seq_len={self.config.max_seq_len}"
            )
        positions = torch.arange(seq, device=ids.device).unsqueeze(0)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)

    def loss(self, ids: torch.Tensor) -> torch.Tensor:
        """Next-token cross-entropy over a batch of id sequences.

        The model predicts position ``t+1`` from positions ``0..t``; the last
        position has no target and is dropped.
        """
        logits = self.forward(ids)
        logits = logits[:, :-1, :].reshape(-1, self.config.vocab_size)
        targets = ids[:, 1:].reshape(-1)
        return nn.functional.cross_entropy(logits, targets)


def num_parameters(model: nn.Module) -> int:
    """Count trainable parameters, counting a tied weight once."""
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        total += param.numel()
    return total


def build_model(config: ModelConfig, seed: int = 0) -> CausalModel:
    """Build a model deterministically: seed the generator, then create weights."""
    torch.manual_seed(seed)
    return CausalModel(config)
