"""Export the closed M1 causal model to ONNX (DEL8).

The M1 model is the learned-absolute-position causal transformer in
:mod:`accompanist.model`. Inference never calls the model directly: the decode
adapter (:class:`accompanist.eval.TrainedAccompanist`) feeds it a growing window
of token ids and reads the last position's logits. This module captures exactly
that forward pass, :meth:`accompanist.model.CausalModel.forward`, as an ONNX
graph: a batch of id windows ``(batch, seq)`` to next-token logits
``(batch, seq, vocab)``, with ``batch`` and ``seq`` dynamic so one exported graph
serves every window the adapter feeds it, from a single BOS token up to the
model's ``max_seq_len`` (the adapter caps its window at the DEL4 256 training
``seq_len``).

A JSON sidecar is written beside the ``.onnx`` file carrying the tokenizer
config, model dimensions, training window and key, so the exported model is
self-describing and :func:`accompanist.onnx_infer.load_onnx_accompanist` can
rebuild the inference adapter from the file alone.

Only the learned-absolute M1 model is in scope. The M2 export (rotary positions
and the cached sliding-window :meth:`~accompanist.model.CausalModel.forward_cached`
streaming path) is deliberately out of scope and is rejected with a clear error;
see ``reports/del8-m1-onnx-export.md`` for what it will need.

The project venv has no ``onnxscript``, so the dynamo exporter is unavailable;
this module uses the legacy TorchScript exporter (``dynamo=False``), which the
equivalence tests prove reproduces PyTorch's output tokens. The one data-dependent
branch traced as a constant is the ``seq > max_seq_len`` bounds check, which the
adapter enforces before it ever calls the model, so baking it in is harmless.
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
    "DEFAULT_OPSET",
    "ExportedModel",
    "export_net",
    "export_checkpoint",
    "load_m1_checkpoint",
    "max_logit_diff",
]

# Format tag recorded in the sidecar so a reader knows what the .onnx file is and
# which inference adapter rebuilds it.
ONNX_M1_FORMAT = "accompanist-onnx-m1-v1"

# Opset 17 is widely supported by the installed onnxruntime and covers
# scaled-dot-product attention and the gather/range used for learned positions.
DEFAULT_OPSET = 17

_ONNX_INPUT = "ids"
_ONNX_OUTPUT = "logits"


class ExportError(RuntimeError):
    """Raised when a model cannot be exported (for example an M2 rotary model)."""


@dataclass(frozen=True)
class ExportedModel:
    """The result of an export: the ``.onnx`` file, its sidecar and the metadata."""

    onnx_path: Path
    meta_path: Path
    meta: dict


def load_m1_checkpoint(path: str | Path) -> tuple[CausalModel, ModelConfig, dict]:
    """Load a trained M1 checkpoint as a ready-to-export network.

    Reads the trained-model torch archive the training runner writes
    (:data:`accompanist.eval.model.MODEL_FORMAT`) and rebuilds the causal model
    in eval mode. Returns the network, its :class:`~accompanist.model.ModelConfig`
    and the full checkpoint payload (minus the weights) so the caller can carry
    the tokenizer config, training window and key into the sidecar.

    Rejects a rotary (M2) checkpoint: its streaming inference uses a cached
    sliding-window path that this export does not capture.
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
    """Export a learned-absolute M1 network to ONNX and write its sidecar.

    ``net`` must be a learned-absolute :class:`~accompanist.model.CausalModel`
    (the M1 model); a rotary model is rejected. ``tokenizer_meta`` is the tokenizer
    config dict the checkpoint carries, ``train_seq_len`` the training window the
    inference adapter defaults to, and ``key``/``chord`` the evaluation context.

    The graph has dynamic ``batch`` and ``seq`` axes so it serves the adapter's
    growing decode window up to ``max_seq_len``. Writes ``out_path`` and a
    ``<out_path>.meta.json`` sidecar, and returns both with the recorded metadata.
    """
    import torch

    if model_config.position != "learned":
        raise ExportError(
            f"onnx_export handles the learned-absolute M1 model only, got "
            f"position={model_config.position!r}. The M2 export (rotary positions "
            f"and the cached sliding-window forward path) is out of scope."
        )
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
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return ExportedModel(onnx_path=out_path, meta_path=meta_path, meta=meta)


def export_checkpoint(
    ckpt_path: str | Path,
    out_path: str | Path,
    *,
    opset: int = DEFAULT_OPSET,
) -> ExportedModel:
    """Export a trained M1 checkpoint file to ONNX, carrying its metadata across."""
    ckpt_path = Path(ckpt_path)
    net, model_config, payload = load_m1_checkpoint(ckpt_path)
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
    :class:`accompanist.onnx_infer.OnnxCausalModel`).
    """
    import torch

    net.eval()
    with torch.no_grad():
        ref = net(ids)
    got = onnx_net(ids)
    return float((ref - got).abs().max())
