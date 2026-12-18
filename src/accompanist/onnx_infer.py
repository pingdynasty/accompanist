"""Run an exported M1 ONNX model through onnxruntime at inference (DEL8).

:class:`OnnxCausalModel` is a drop-in for the inference surface of
:class:`accompanist.model.CausalModel`: it exposes ``eval()`` and a call that maps
a batch of id windows ``(batch, seq)`` to logits ``(batch, seq, vocab)``, backed
by onnxruntime instead of PyTorch. Because that is the only thing
:class:`accompanist.eval.TrainedAccompanist` asks of the network, the exact same
decode produces the same output tokens whether it runs the PyTorch model or the
exported ONNX one, so the engine can run either.

:func:`load_onnx_accompanist` mirrors :func:`accompanist.eval.load_checkpoint`:
given an exported ``.onnx`` file (and its sidecar), it returns an
:class:`OnnxCheckpoint` whose ``model`` is a ready
:class:`~accompanist.eval.TrainedAccompanist` reading the ONNX network, a
one-for-one substitute for a loaded trained checkpoint.

The call returns a ``torch.Tensor`` so the decode adapter, which indexes and runs
softmax/argmax over the logits, needs no change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from accompanist.dataset import tokenizer_config_from_dict
from accompanist.eval.model import TrainedAccompanist
from accompanist.eval.theory import Key
from accompanist.onnx_export import ONNX_M1_FORMAT
from accompanist.tokenizer import TokenizerConfig

__all__ = [
    "OnnxCausalModel",
    "OnnxCheckpoint",
    "load_onnx_accompanist",
]


class OnnxCausalModel:
    """An onnxruntime-backed stand-in for :class:`accompanist.model.CausalModel`.

    Loads an exported ``.onnx`` graph and runs it on CPU. The call takes a
    ``(batch, seq)`` long tensor of token ids and returns a ``(batch, seq, vocab)``
    tensor of next-token logits, matching the PyTorch ``forward`` the exporter
    captured. ``eval()`` is a no-op returning ``self`` so it substitutes for a
    ``torch.nn.Module`` in the decode adapter.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        input_name: str | None = None,
        output_name: str | None = None,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"no ONNX model at {self.onnx_path}")
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = input_name or self.session.get_inputs()[0].name
        self.output_name = output_name or self.session.get_outputs()[0].name

    def eval(self) -> OnnxCausalModel:
        return self

    def __call__(self, ids):
        import numpy as np
        import torch

        if hasattr(ids, "detach"):
            array = ids.detach().cpu().numpy()
        else:
            array = np.asarray(ids)
        array = array.astype(np.int64, copy=False)
        if array.ndim == 1:
            array = array[None, :]
        out = self.session.run([self.output_name], {self.input_name: array})[0]
        return torch.from_numpy(out)


@dataclass
class OnnxCheckpoint:
    """An exported model loaded for inference, shaped like ``eval.Checkpoint``.

    ``model`` is a :class:`~accompanist.eval.TrainedAccompanist` driving the ONNX
    network, so callers that accept a loaded checkpoint accept this unchanged.
    """

    model: TrainedAccompanist
    config: TokenizerConfig
    key: Key | None = None
    chord_label: str | None = None
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def name(self) -> str:
        if self.path is not None:
            return self.path.name
        return self.meta.get("source", "onnx-model")


def _sidecar_path(onnx_path: Path) -> Path:
    return Path(str(onnx_path) + ".meta.json")


def load_onnx_accompanist(
    onnx_path: str | Path,
    *,
    context_window: int | None = None,
    meta: dict | None = None,
) -> OnnxCheckpoint:
    """Load an exported M1 ONNX model as an inference-ready checkpoint.

    Reads the ``<onnx_path>.meta.json`` sidecar (or an explicit ``meta``) written
    by :func:`accompanist.onnx_export.export_net`, builds an
    :class:`OnnxCausalModel` and wraps it in a
    :class:`~accompanist.eval.TrainedAccompanist` with the recorded tokenizer
    config, training window and key. ``context_window`` overrides how many trailing
    tokens the model is shown; it defaults to the recorded ``train_seq_len`` (the
    DEL4 256 faithful window), exactly as :func:`accompanist.eval.load_checkpoint`.
    """
    onnx_path = Path(onnx_path)
    if meta is None:
        sidecar = _sidecar_path(onnx_path)
        if not sidecar.exists():
            raise FileNotFoundError(f"no sidecar metadata at {sidecar}")
        meta = json.loads(sidecar.read_text())
    fmt = meta.get("format")
    if fmt != ONNX_M1_FORMAT:
        raise ValueError(
            f"unsupported ONNX sidecar format {fmt!r}, expected {ONNX_M1_FORMAT!r}"
        )
    config = tokenizer_config_from_dict(meta["tokenizer"])
    model_meta = meta["model"]
    if context_window is None:
        recorded = meta.get("train_seq_len")
        context_window = int(recorded) if recorded else None
    net = OnnxCausalModel(
        onnx_path,
        input_name=meta.get("input_name"),
        output_name=meta.get("output_name"),
    )
    model = TrainedAccompanist(
        net,
        config,
        max_seq_len=int(model_meta["max_seq_len"]),
        context_window=context_window,
    )
    key = Key(**meta["key"]) if meta.get("key") else None
    return OnnxCheckpoint(
        model=model,
        config=config,
        key=key,
        chord_label=meta.get("chord"),
        meta=meta,
        path=onnx_path,
    )
