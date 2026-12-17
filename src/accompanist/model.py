"""The small causal model over the project tokenizer vocabulary (DEL4/DEL5).

A decoder-only transformer that reads a stream of tokenizer ids and predicts the
next id, trained with next-token cross-entropy. It does not define the grid or
the vocabulary: ids come from :class:`accompanist.tokenizer.Vocabulary` /
``Tokenizer.encode_ids`` and the model only needs the vocabulary size.

Size is set by :class:`ModelConfig`. The real M1 config targets 2-10M parameters
(``d_model`` 256, four layers at the default vocabulary); the tests use tiny dims
(small ``d_model``, one or two layers, short sequences) so they run in seconds on
CPU. Construction is deterministic: :func:`build_model` seeds the generator before
creating the weights, so the same config and seed give the same initial model.

Position encoding is a config option. ``position='learned'`` (the default, as M1
used) adds a learned absolute position embedding, so a forward pass is bounded by
``max_seq_len`` and positions past the trained length are untrained. ``'rotary'``
rotates the query and key vectors (RoPE) inside attention and uses no position
table, so positions are relative: a forward pass longer than any single training
window reads no untrained parameters, and the model can run with a cached sliding
window (:meth:`CausalModel.forward_cached`) for streaming inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

__all__ = [
    "ModelConfig",
    "CausalModel",
    "KVCache",
    "build_model",
    "num_parameters",
]

_ROPE_BASE = 10000.0


@dataclass(frozen=True)
class ModelConfig:
    """Dimensions of the causal model.

    ``vocab_size`` must match the tokenizer vocabulary the ids come from.
    ``d_model`` must be divisible by ``n_heads``. ``position`` selects the position
    encoding: ``'learned'`` (M1 default) uses a learned absolute embedding bounded
    by ``max_seq_len``; ``'rotary'`` uses RoPE, for which ``max_seq_len`` is only a
    cache/validation bound (not a trained table) and ``head_dim`` must be even.
    """

    vocab_size: int
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024
    max_seq_len: int = 512
    dropout: float = 0.0
    position: str = "learned"

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        if self.max_seq_len < 1:
            raise ValueError("max_seq_len must be >= 1")
        if self.position not in ("learned", "rotary"):
            raise ValueError(
                f"position must be 'learned' or 'rotary', got {self.position!r}"
            )
        if self.position == "rotary" and (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(
                "rotary positions require an even head_dim "
                f"(d_model={self.d_model} / n_heads={self.n_heads})"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def as_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "max_seq_len": self.max_seq_len,
            "dropout": self.dropout,
            "position": self.position,
        }


@dataclass
class KVCache:
    """A per-layer key/value cache bounded to a sliding window.

    Holds, for every layer, the rotated keys and the values of the most recent
    ``window`` tokens, and ``offset``, the absolute position of the next token to
    be appended. Only valid under rotary positions, where relative offsets within
    the retained window are preserved as the earliest entries are dropped. Create
    one with :meth:`CausalModel.new_cache`.
    """

    window: int
    offset: int
    layers: list[dict] = field(default_factory=list)


def _rope_cos_sin(
    seq: int, head_dim: int, device, dtype, offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine and sine tables for RoPE at positions ``offset .. offset+seq``.

    Returns two ``(seq, head_dim)`` tensors to multiply the rotated vectors by.
    """
    half = head_dim // 2
    inv_freq = _ROPE_BASE ** (
        -(torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    pos = torch.arange(offset, offset + seq, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (seq, half)
    emb = torch.cat([freqs, freqs], dim=-1)  # (seq, head_dim)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` (batch, heads, seq, head_dim) by the RoPE tables (seq, head_dim)."""
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos + _rotate_half(x) * sin


class _CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask.

    Under ``position='rotary'`` the query and key vectors are rotated by RoPE
    before the scaled-dot-product attention call; values are left unrotated.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.rotary = config.position == "rotary"
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)
        self.dropout = config.dropout

    def _qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq, _ = x.shape
        qkv = self.qkv(x).reshape(batch, seq, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq, head_dim)
        return qkv[0], qkv[1], qkv[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = x.shape
        q, k, v = self._qkv(x)
        if self.rotary:
            cos, sin = _rope_cos_sin(seq, self.head_dim, x.device, x.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
        dropout = self.dropout if self.training else 0.0
        out = nn.functional.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout, is_causal=True
        )
        out = out.transpose(1, 2).reshape(batch, seq, dim)
        return self.proj(out)

    def forward_cached(
        self, x: torch.Tensor, layer_cache: dict, offset: int, window: int
    ) -> torch.Tensor:
        """Attention over the cached window plus the new tokens ``x``.

        ``x`` is ``(batch, n_new, dim)`` at absolute positions ``offset ..``.
        Updates ``layer_cache`` in place (rotated keys and values, truncated to the
        last ``window`` entries) and returns the attention output for the new
        tokens only.
        """
        batch, n_new, dim = x.shape
        q, k, v = self._qkv(x)
        cos, sin = _rope_cos_sin(n_new, self.head_dim, x.device, x.dtype, offset=offset)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if layer_cache.get("k") is not None:
            k = torch.cat([layer_cache["k"], k], dim=2)
            v = torch.cat([layer_cache["v"], v], dim=2)
        if k.shape[2] > window:
            k = k[:, :, -window:, :]
            v = v[:, :, -window:, :]
        layer_cache["k"] = k
        layer_cache["v"] = v
        total = k.shape[2]
        # New queries attend to every cached key; among themselves they are causal.
        attn_mask = torch.ones(n_new, total, dtype=torch.bool, device=x.device)
        causal = torch.tril(torch.ones(n_new, n_new, dtype=torch.bool, device=x.device))
        attn_mask[:, total - n_new :] = causal
        out = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0
        )
        out = out.transpose(1, 2).reshape(batch, n_new, dim)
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

    def forward_cached(
        self, x: torch.Tensor, layer_cache: dict, offset: int, window: int
    ) -> torch.Tensor:
        x = x + self.attn.forward_cached(self.ln1(x), layer_cache, offset, window)
        x = x + self.mlp(self.ln2(x))
        return x


class CausalModel(nn.Module):
    """Decoder-only transformer producing next-token logits over the vocabulary.

    ``forward`` maps a batch of id sequences ``(batch, seq)`` to logits
    ``(batch, seq, vocab_size)``. :meth:`loss` is the next-token cross-entropy,
    the training objective, shifting the targets by one position.

    Under rotary positions, :meth:`forward_cached` runs the model over a cached
    sliding window for streaming inference, calling the model per tick without
    re-encoding the whole history.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        if config.position == "learned":
            self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        else:
            self.position_embedding = None
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.n_layers))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying keeps the parameter count down and couples input and output
        # representations, standard for a small language model.
        self.head.weight = self.token_embedding.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        _, seq = ids.shape
        x = self.token_embedding(ids)
        if self.config.position == "learned":
            if seq > self.config.max_seq_len:
                raise ValueError(
                    f"sequence length {seq} exceeds max_seq_len="
                    f"{self.config.max_seq_len}"
                )
            positions = torch.arange(seq, device=ids.device).unsqueeze(0)
            x = x + self.position_embedding(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)

    def new_cache(self, batch_size: int = 1, window: int | None = None) -> KVCache:
        """Create an empty sliding-window cache for :meth:`forward_cached`.

        ``window`` defaults to ``max_seq_len`` and bounds how many trailing tokens
        the cache keeps.
        """
        if self.config.position != "rotary":
            raise ValueError("cached forward requires position='rotary'")
        w = self.config.max_seq_len if window is None else int(window)
        if w < 1:
            raise ValueError("window must be >= 1")
        layers = [{"k": None, "v": None} for _ in range(self.config.n_layers)]
        return KVCache(window=w, offset=0, layers=layers)

    def forward_cached(
        self, ids: torch.Tensor, cache: KVCache | None = None
    ) -> tuple[torch.Tensor, KVCache]:
        """Advance the model over new tokens using a cached sliding window.

        ``ids`` is ``(batch, n_new)``: the tokens appended since the last call (one
        per tick for the streaming engine, or a prefill block). Returns the logits
        for those new tokens ``(batch, n_new, vocab_size)`` and the updated cache.
        Only valid under rotary positions.
        """
        if self.config.position != "rotary":
            raise ValueError("forward_cached requires position='rotary'")
        batch, n_new = ids.shape
        if cache is None:
            cache = self.new_cache(batch_size=batch)
        if n_new > cache.window:
            raise ValueError(
                f"cannot append {n_new} tokens to a window of {cache.window}"
            )
        x = self.token_embedding(ids)
        x = self.drop(x)
        for layer_cache, block in zip(cache.layers, self.blocks, strict=True):
            x = block.forward_cached(x, layer_cache, cache.offset, cache.window)
        x = self.ln_f(x)
        logits = self.head(x)
        cache.offset += n_new
        return logits, cache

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
