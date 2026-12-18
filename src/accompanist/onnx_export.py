"""Export the trained causal models to ONNX (DEL8).

Two model families are exported, matching how each is run at inference.

The **M1** model is the learned-absolute-position causal transformer in
:mod:`accompanist.model`. Inference never calls it directly: the M1 decode
adapter (:class:`accompanist.eval.TrainedAccompanist`) feeds it a growing window
of token ids and reads the last position's logits. The M1 export captures exactly
that forward pass, :meth:`accompanist.model.CausalModel.forward`, as an ONNX
graph: a batch of id windows ``(batch, seq)`` to next-token logits
``(batch, seq, vocab)``, with ``batch`` and ``seq`` dynamic so one exported graph
serves every window the adapter feeds it, from a single BOS token up to the
model's ``max_seq_len``.

The **M2** model is the rotary-position (RoPE) multi-part band model. Its decode
(:class:`accompanist.eval.TrainedBand`) streams one token at a time through the
cached sliding-window path :meth:`accompanist.model.CausalModel.forward_cached`,
which keeps, per layer, the rotated keys and values of the recent window in a
:class:`~accompanist.model.KVCache`. The M2 export captures that per-step cached
forward as an autoregressive-with-past ONNX graph: one new token id plus its
absolute RoPE position and, per layer, the past rotated keys/values as graph
inputs, producing the new token's logits and the per-layer present keys/values as
graph outputs. The sliding-window truncation stays in the Python adapter
(:class:`accompanist.onnx_infer.OnnxCachedCausalModel`), so the one exported graph
serves any window without baking the bound in, and the streaming engine keeps its
cached path on either backend. RoPE has no learned position table, so the position
is an unbounded graph input: the window may run past ``max_seq_len``.

A JSON sidecar is written beside each ``.onnx`` file carrying the tokenizer
config, model dimensions, training window and key, so the exported model is
self-describing and the matching loader in :mod:`accompanist.onnx_infer`
(:func:`~accompanist.onnx_infer.load_onnx_accompanist` for M1,
:func:`~accompanist.onnx_infer.load_onnx_band` for M2) can rebuild the inference
adapter from the file alone.

The project venv has no ``onnxscript``, so the dynamo exporter is unavailable;
this module uses the legacy TorchScript exporter (``dynamo=False``), which the
equivalence tests prove reproduces PyTorch's output tokens. The only
data-dependent branches traced as constants are bounds checks the adapter
enforces before it ever calls the model, so baking them in is harmless.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

from accompanist.eval.model import MODEL_FORMAT
from accompanist.model import CausalModel, ModelConfig

__all__ = [
    "ONNX_M1_FORMAT",
    "ONNX_M2_FORMAT",
    "DEFAULT_OPSET",
    "ExportError",
    "ExportedModel",
    "export_net",
    "export_checkpoint",
    "load_trained_net",
    "load_m1_checkpoint",
    "load_m2_checkpoint",
    "max_logit_diff",
]

# Format tags recorded in the sidecar so a reader knows what the .onnx file is and
# which inference adapter rebuilds it.
ONNX_M1_FORMAT = "accompanist-onnx-m1-v1"
ONNX_M2_FORMAT = "accompanist-onnx-m2-v1"

# Opset 17 is widely supported by the installed onnxruntime and covers
# scaled-dot-product attention and the gather/range used for learned positions.
DEFAULT_OPSET = 17

_ONNX_INPUT = "ids"
_ONNX_OUTPUT = "logits"
_ONNX_POSITIONS = "positions"


class ExportError(RuntimeError):
    """Raised when a model cannot be exported."""


@dataclass(frozen=True)
class ExportedModel:
    """The result of an export: the ``.onnx`` file, its sidecar and the metadata."""

    onnx_path: Path
    meta_path: Path
    meta: dict


def load_trained_net(path: str | Path) -> tuple[CausalModel, ModelConfig, dict]:
    """Load any trained checkpoint (M1 or M2) as a ready-to-export network.

    Reads the trained-model torch archive the training runner writes
    (:data:`accompanist.eval.model.MODEL_FORMAT`) and rebuilds the causal model in
    eval mode, whatever its position encoding. Returns the network, its
    :class:`~accompanist.model.ModelConfig` and the full checkpoint payload (minus
    the weights) so the caller can carry the tokenizer config, training window and
    key into the sidecar. :func:`export_net` routes on the model's position.
    """
    import torch

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    data = torch.load(str(path), map_location="cpu", weights_only=False)
    fmt = data.get("format")
    if fmt != MODEL_FORMAT:
        raise ExportError(
            f"not a trained model checkpoint: format {fmt!r}, expected {MODEL_FORMAT!r}"
        )
    model_config = ModelConfig(**data["model"])
    net = CausalModel(model_config)
    net.load_state_dict(data["state_dict"])
    net.eval()
    payload = {k: v for k, v in data.items() if k not in ("state_dict", "optimizer")}
    payload.pop("torch_rng", None)
    payload.pop("python_rng", None)
    return net, model_config, payload


def load_m1_checkpoint(path: str | Path) -> tuple[CausalModel, ModelConfig, dict]:
    """Load a trained M1 (learned-absolute) checkpoint as a ready-to-export network.

    A thin wrapper over :func:`load_trained_net` that rejects a rotary (M2)
    checkpoint, so M1-only callers fail loudly rather than silently exporting the
    wrong path.
    """
    net, model_config, payload = load_trained_net(path)
    if model_config.position != "learned":
        raise ExportError(
            f"not an M1 model: position={model_config.position!r}. Use "
            f"load_m2_checkpoint / the M2 export for a rotary band model."
        )
    return net, model_config, payload


def load_m2_checkpoint(path: str | Path) -> tuple[CausalModel, ModelConfig, dict]:
    """Load a trained M2 (rotary band) checkpoint as a ready-to-export network.

    A thin wrapper over :func:`load_trained_net` that requires rotary positions
    (the M2 streaming path), so an M1 checkpoint is rejected here.
    """
    net, model_config, payload = load_trained_net(path)
    if model_config.position != "rotary":
        raise ExportError(
            f"not an M2 band model: position={model_config.position!r}. Use "
            f"load_m1_checkpoint / the M1 export for a learned-absolute model."
        )
    return net, model_config, payload


def export_net(
    net: CausalModel,
    model_config: ModelConfig,
    out_path: str | Path,
    *,
    tokenizer_meta: dict,
    train_seq_len: int | None = None,
    key: dict | None = None,
    chord: str | None = None,
    opset: int = DEFAULT_OPSET,
    example_seq_len: int = 16,
    source: str | None = None,
) -> ExportedModel:
    """Export a trained network to ONNX and write its sidecar, routing on position.

    A learned-absolute (M1) network exports its full ``forward`` (see
    :func:`_export_m1`); a rotary (M2) network exports its per-step cached forward
    (see :func:`_export_m2_cached`). ``tokenizer_meta`` is the tokenizer config
    dict the checkpoint carries, ``train_seq_len`` the training window the
    inference adapter defaults to, and ``key``/``chord`` the evaluation context.
    """
    if model_config.position == "learned":
        return _export_m1(
            net,
            model_config,
            out_path,
            tokenizer_meta=tokenizer_meta,
            train_seq_len=train_seq_len,
            key=key,
            chord=chord,
            opset=opset,
            example_seq_len=example_seq_len,
            source=source,
        )
    if model_config.position == "rotary":
        return _export_m2_cached(
            net,
            model_config,
            out_path,
            tokenizer_meta=tokenizer_meta,
            train_seq_len=train_seq_len,
            key=key,
            chord=chord,
            opset=opset,
            source=source,
        )
    raise ExportError(f"unsupported position encoding {model_config.position!r}")


def _export_m1(
    net: CausalModel,
    model_config: ModelConfig,
    out_path: str | Path,
    *,
    tokenizer_meta: dict,
    train_seq_len: int | None,
    key: dict | None,
    chord: str | None,
    opset: int,
    example_seq_len: int,
    source: str | None,
) -> ExportedModel:
    """Export a learned-absolute M1 network's full forward to ONNX.

    The graph has dynamic ``batch`` and ``seq`` axes so it serves the adapter's
    growing decode window up to ``max_seq_len``. Writes ``out_path`` and a
    ``<out_path>.meta.json`` sidecar, and returns both with the recorded metadata.
    """
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seq = max(1, min(int(example_seq_len), model_config.max_seq_len))
    example = torch.zeros((1, seq), dtype=torch.long)
    net.eval()
    with warnings.catch_warnings():
        # The legacy exporter is the only one available here (no onnxscript); its
        # deprecation notice and the bounds-check TracerWarning are expected.
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=torch.jit.TracerWarning)
        with torch.no_grad():
            torch.onnx.export(
                net,
                (example,),
                str(out_path),
                input_names=[_ONNX_INPUT],
                output_names=[_ONNX_OUTPUT],
                dynamic_axes={
                    _ONNX_INPUT: {0: "batch", 1: "seq"},
                    _ONNX_OUTPUT: {0: "batch", 1: "seq"},
                },
                opset_version=int(opset),
                dynamo=False,
            )

    meta = {
        "format": ONNX_M1_FORMAT,
        "model_format": MODEL_FORMAT,
        "input_name": _ONNX_INPUT,
        "output_name": _ONNX_OUTPUT,
        "opset": int(opset),
        "model": model_config.as_dict(),
        "tokenizer": tokenizer_meta,
        "train_seq_len": int(train_seq_len) if train_seq_len else None,
        "key": key,
        "chord": chord,
    }
    if source is not None:
        meta["source"] = source
    return _write_sidecar(out_path, meta)


def _export_m2_cached(
    net: CausalModel,
    model_config: ModelConfig,
    out_path: str | Path,
    *,
    tokenizer_meta: dict,
    train_seq_len: int | None,
    key: dict | None,
    chord: str | None,
    opset: int,
    source: str | None,
) -> ExportedModel:
    """Export a rotary M2 network's per-step cached forward as an ONNX graph.

    The graph takes one new token id ``(batch, 1)``, its absolute RoPE position
    ``(1,)``, and per layer the past rotated keys/values
    ``(batch, heads, past, head_dim)``; it returns the new token's logits
    ``(batch, 1, vocab)`` and, per layer, the present keys/values
    ``(batch, heads, past+1, head_dim)`` -- the standard autoregressive-with-past
    pattern. ``batch`` and the ``past``/``present`` lengths are dynamic, so one
    graph serves any window; the sliding-window truncation lives in the adapter,
    which feeds at most ``window-1`` past entries per step so the attended set
    matches :meth:`accompanist.model.CausalModel.forward_cached` exactly.

    The sliding window is a single new query attending to every retained key, so
    no attention mask is needed (the keys are all at positions at or before the
    new token). RoPE's cosine/sine tables are built inside the graph from the
    position input and a constant inverse-frequency buffer, matching
    :func:`accompanist.model._rope_cos_sin` term for term.
    """
    import torch
    from torch import nn

    from accompanist.model import _ROPE_BASE, _apply_rope

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_layers = model_config.n_layers
    n_heads = model_config.n_heads
    head_dim = model_config.head_dim
    d_model = model_config.d_model

    class _CachedStep(nn.Module):
        """One streaming step of ``forward_cached`` with the KV cache as graph I/O."""

        def __init__(self, inner: CausalModel) -> None:
            super().__init__()
            self.inner = inner
            half = head_dim // 2
            inv_freq = _ROPE_BASE ** (
                -(torch.arange(0, half, dtype=torch.float32) / half)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        def forward(self, ids, positions, *past_kv):
            inner = self.inner
            x = inner.token_embedding(ids)
            x = inner.drop(x)
            freqs = positions.unsqueeze(-1) * self.inv_freq.unsqueeze(0)
            emb = torch.cat([freqs, freqs], dim=-1)
            cos = emb.cos().to(x.dtype)
            sin = emb.sin().to(x.dtype)
            presents: list[torch.Tensor] = []
            for i, block in enumerate(inner.blocks):
                past_k = past_kv[2 * i]
                past_v = past_kv[2 * i + 1]
                h = block.ln1(x)
                batch, seq, _ = h.shape
                qkv = block.attn.qkv(h).reshape(batch, seq, 3, n_heads, head_dim)
                qkv = qkv.permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)
                out = nn.functional.scaled_dot_product_attention(q, k, v)
                out = out.transpose(1, 2).reshape(batch, seq, d_model)
                x = x + block.attn.proj(out)
                x = x + block.mlp(block.ln2(x))
                presents.append(k)
                presents.append(v)
            x = inner.ln_f(x)
            logits = inner.head(x)
            return (logits, *presents)

    net.eval()
    wrapper = _CachedStep(net).eval()

    example_past = 3
    ids = torch.zeros((1, 1), dtype=torch.long)
    positions = torch.zeros((1,), dtype=torch.float32)
    pasts: list[torch.Tensor] = []
    for _ in range(n_layers):
        shape = (1, n_heads, example_past, head_dim)
        pasts.append(torch.zeros(shape, dtype=torch.float32))
        pasts.append(torch.zeros(shape, dtype=torch.float32))

    input_names = [_ONNX_INPUT, _ONNX_POSITIONS]
    output_names = [_ONNX_OUTPUT]
    dynamic_axes: dict[str, dict] = {
        _ONNX_INPUT: {0: "batch"},
        _ONNX_OUTPUT: {0: "batch"},
    }
    past_names: list[str] = []
    present_names: list[str] = []
    for i in range(n_layers):
        kin, vin = f"past_k_{i}", f"past_v_{i}"
        kout, vout = f"present_k_{i}", f"present_v_{i}"
        input_names += [kin, vin]
        output_names += [kout, vout]
        past_names += [kin, vin]
        present_names += [kout, vout]
        dynamic_axes[kin] = {0: "batch", 2: "past"}
        dynamic_axes[vin] = {0: "batch", 2: "past"}
        dynamic_axes[kout] = {0: "batch", 2: "present"}
        dynamic_axes[vout] = {0: "batch", 2: "present"}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=torch.jit.TracerWarning)
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (ids, positions, *pasts),
                str(out_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=int(opset),
                dynamo=False,
            )

    meta = {
        "format": ONNX_M2_FORMAT,
        "model_format": MODEL_FORMAT,
        "input_name": _ONNX_INPUT,
        "position_name": _ONNX_POSITIONS,
        "output_name": _ONNX_OUTPUT,
        "past_names": past_names,
        "present_names": present_names,
        "opset": int(opset),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "model": model_config.as_dict(),
        "tokenizer": tokenizer_meta,
        "train_seq_len": int(train_seq_len) if train_seq_len else None,
        "key": key,
        "chord": chord,
    }
    if source is not None:
        meta["source"] = source
    return _write_sidecar(out_path, meta)


def _write_sidecar(out_path: Path, meta: dict) -> ExportedModel:
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return ExportedModel(onnx_path=out_path, meta_path=meta_path, meta=meta)


def export_checkpoint(
    ckpt_path: str | Path,
    out_path: str | Path,
    *,
    opset: int = DEFAULT_OPSET,
) -> ExportedModel:
    """Export a trained checkpoint file (M1 or M2) to ONNX, carrying its metadata.

    Detects the model's position encoding from the archive and routes to the M1 or
    M2 export path via :func:`export_net`.
    """
    ckpt_path = Path(ckpt_path)
    net, model_config, payload = load_trained_net(ckpt_path)
    return export_net(
        net,
        model_config,
        out_path,
        tokenizer_meta=payload["tokenizer"],
        train_seq_len=payload.get("train_seq_len"),
        key=payload.get("key"),
        chord=payload.get("chord"),
        opset=opset,
        source=ckpt_path.name,
    )


def max_logit_diff(net: CausalModel, onnx_net, ids) -> float:
    """Largest absolute difference between the PyTorch and ONNX logits on ``ids``.

    A small diagnostic used by the export script and the equivalence tests to
    report numerical fidelity before checking the decoded token path. ``onnx_net``
    is any callable returning logits for the same input (see
    :class:`accompanist.onnx_infer.OnnxCausalModel`); it applies to the M1 full
    forward.
    """
    import torch

    net.eval()
    with torch.no_grad():
        ref = net(ids)
    got = onnx_net(ids)
    return float((ref - got).abs().max())
