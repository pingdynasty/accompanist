"""Run the exported ONNX models through onnxruntime at inference (DEL8).

Two adapters mirror the two inference surfaces of
:class:`accompanist.model.CausalModel`, so the same decode gives the same output
tokens on either backend and the engine can run either.

:class:`OnnxCausalModel` is the **M1** adapter: a drop-in for the full forward,
exposing ``eval()`` and a call that maps a batch of id windows ``(batch, seq)`` to
logits ``(batch, seq, vocab)``. That is the only thing
:class:`accompanist.eval.TrainedAccompanist` asks of the network, so the M1 decode
is unchanged. :func:`load_onnx_accompanist` mirrors
:func:`accompanist.eval.load_checkpoint`, returning an :class:`OnnxCheckpoint`
whose ``model`` is a ready :class:`~accompanist.eval.TrainedAccompanist`.

:class:`OnnxCachedCausalModel` is the **M2** adapter: a drop-in for the cached
sliding-window streaming surface (``eval()``, ``new_cache(window=...)`` and
``forward_cached(ids, cache)``) that :class:`accompanist.eval.TrainedBand` drives.
It runs the autoregressive-with-past ONNX graph one token at a time and keeps the
per-layer rotated keys/values in a :class:`~accompanist.model.KVCache`, truncating
the window host-side exactly as :meth:`accompanist.model.CausalModel.forward_cached`
does, so the grammar-constrained band decode yields the same multi-part token
stream. :func:`load_onnx_band` mirrors
:func:`accompanist.eval.load_band_checkpoint`, returning an
:class:`OnnxBandCheckpoint` whose ``model`` is a ready
:class:`~accompanist.eval.TrainedBand` reading the ONNX network.

Both calls return ``torch.Tensor`` logits so the decode adapters, which index and
run softmax/argmax over the logits, need no change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from accompanist.dataset import tokenizer_config_from_dict
from accompanist.eval.model import TrainedAccompanist
from accompanist.eval.theory import Key
from accompanist.onnx_export import ONNX_M1_FORMAT, ONNX_M2_FORMAT
from accompanist.tokenizer import TokenizerConfig

__all__ = [
    "OnnxCausalModel",
    "OnnxCachedCausalModel",
    "OnnxCheckpoint",
    "OnnxBandCheckpoint",
    "load_onnx_accompanist",
    "load_onnx_band",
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


class OnnxCachedCausalModel:
    """An onnxruntime-backed stand-in for the cached streaming surface of the net.

    Drives the autoregressive-with-past ONNX graph exported for an M2 (rotary)
    model. It is a drop-in for the slice of :class:`accompanist.model.CausalModel`
    that :class:`accompanist.eval.TrainedBand` uses: ``eval()``,
    :meth:`new_cache` and :meth:`forward_cached`. The band decode feeds one token
    at a time and reads the last position's logits, so the exact same
    grammar-constrained decode yields the same multi-part token stream whether the
    net is PyTorch or ONNX.

    The exported graph takes one new token, its absolute RoPE position and the
    per-layer past rotated keys/values, and returns the new logits and the
    per-layer present keys/values. The sliding-window truncation stays here: the
    cache keeps at most ``window`` entries per layer, and each step feeds at most
    ``window - 1`` of them so the attended set
    (``past`` kept + the new token) matches
    :meth:`accompanist.model.CausalModel.forward_cached` exactly.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        meta: dict | None = None,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"no ONNX model at {self.onnx_path}")
        if meta is None:
            sidecar = _sidecar_path(self.onnx_path)
            if not sidecar.exists():
                raise FileNotFoundError(f"no sidecar metadata at {sidecar}")
            meta = json.loads(sidecar.read_text())
        self.meta = meta
        model_meta = meta["model"]
        self.n_layers = int(meta.get("n_layers", model_meta["n_layers"]))
        self.n_heads = int(meta.get("n_heads", model_meta["n_heads"]))
        self.head_dim = int(
            meta.get("head_dim", model_meta["d_model"] // model_meta["n_heads"])
        )
        self.max_seq_len = int(model_meta["max_seq_len"])
        self.input_name = meta.get("input_name", "ids")
        self.position_name = meta.get("position_name", "positions")
        self.output_name = meta.get("output_name", "logits")
        self.past_names = list(
            meta.get("past_names")
            or [n for i in range(self.n_layers) for n in (f"past_k_{i}", f"past_v_{i}")]
        )
        self.present_names = list(
            meta.get("present_names")
            or [
                n
                for i in range(self.n_layers)
                for n in (f"present_k_{i}", f"present_v_{i}")
            ]
        )
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=providers or ["CPUExecutionProvider"],
        )

    def eval(self) -> OnnxCachedCausalModel:
        return self

    def new_cache(self, batch_size: int = 1, window: int | None = None):
        """Create an empty sliding-window cache, like ``CausalModel.new_cache``.

        ``window`` bounds how many trailing tokens the cache keeps; it defaults to
        ``max_seq_len`` but the band always passes its context window explicitly.
        """
        from accompanist.model import KVCache

        w = self.max_seq_len if window is None else int(window)
        if w < 1:
            raise ValueError("window must be >= 1")
        layers = [{"k": None, "v": None} for _ in range(self.n_layers)]
        return KVCache(window=w, offset=0, layers=layers)

    def forward_cached(self, ids, cache=None):
        """Advance the model over new tokens using the exported cached graph.

        ``ids`` is ``(batch, n_new)``: the tokens appended since the last call. The
        new tokens are streamed through the graph one at a time (the band feeds one
        per tick), the cache is updated in place, and the logits for all new tokens
        ``(batch, n_new, vocab)`` are returned with the cache, matching
        :meth:`accompanist.model.CausalModel.forward_cached`.
        """
        import numpy as np
        import torch

        if hasattr(ids, "detach"):
            array = ids.detach().cpu().numpy()
        else:
            array = np.asarray(ids)
        array = array.astype(np.int64, copy=False)
        if array.ndim == 1:
            array = array[None, :]
        batch, n_new = array.shape
        if cache is None:
            cache = self.new_cache(batch_size=batch)
        if n_new > cache.window:
            raise ValueError(
                f"cannot append {n_new} tokens to a window of {cache.window}"
            )
        keep = cache.window - 1
        step_logits = []
        for t in range(n_new):
            token = array[:, t : t + 1]
            positions = np.asarray([cache.offset], dtype=np.float32)
            inputs = {self.input_name: token, self.position_name: positions}
            for layer, kin, vin in zip(
                cache.layers, self.past_names[0::2], self.past_names[1::2], strict=True
            ):
                inputs[kin] = self._fed(layer["k"], keep, batch)
                inputs[vin] = self._fed(layer["v"], keep, batch)
            outputs = self.session.run(self.present_names + [self.output_name], inputs)
            presents = outputs[: len(self.present_names)]
            logits = outputs[-1]
            for layer, present_k, present_v in zip(
                cache.layers, presents[0::2], presents[1::2], strict=True
            ):
                layer["k"] = present_k
                layer["v"] = present_v
            step_logits.append(logits)
            cache.offset += 1
        stacked = np.concatenate(step_logits, axis=1)
        return torch.from_numpy(stacked), cache

    def _fed(self, past, keep: int, batch: int):
        """The past keys/values to feed the graph: the last ``keep`` entries.

        An empty ``(batch, heads, 0, head_dim)`` array stands in for an empty cache
        (the first token) or a window of one, so the graph always sees a
        concrete-shaped past.
        """
        import numpy as np

        if past is None or keep <= 0:
            return np.zeros((batch, self.n_heads, 0, self.head_dim), dtype=np.float32)
        if past.shape[2] > keep:
            past = past[:, :, -keep:, :]
        return np.ascontiguousarray(past, dtype=np.float32)


@dataclass
class OnnxBandCheckpoint:
    """An exported M2 band loaded for inference, shaped like ``band.BandCheckpoint``.

    ``model`` is a :class:`accompanist.eval.TrainedBand` driving the ONNX network,
    so callers that accept a loaded band checkpoint accept this unchanged.
    """

    model: object
    config: TokenizerConfig
    key: Key | None = None
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def name(self) -> str:
        if self.path is not None:
            return self.path.name
        return self.meta.get("source", "onnx-band")


def _band_config_from_meta(meta: dict) -> TokenizerConfig:
    """Rebuild the band tokenizer config, tupling the reserved slot lists."""
    fields = dict(meta.get("tokenizer", {}))
    for key in ("chord_labels", "part_names"):
        if key in fields and fields[key] is not None:
            fields[key] = tuple(fields[key])
    return TokenizerConfig(**fields)


def load_onnx_band(
    onnx_path: str | Path,
    *,
    context_window: int | None = None,
    meta: dict | None = None,
):
    """Load an exported M2 ONNX band model as an inference-ready checkpoint.

    Reads the ``<onnx_path>.meta.json`` sidecar (or an explicit ``meta``), builds
    an :class:`OnnxCachedCausalModel` and wraps it in a
    :class:`accompanist.eval.TrainedBand` with the recorded tokenizer config,
    training window, key and part names, mirroring
    :func:`accompanist.eval.load_band_checkpoint`. The returned band decodes the
    same grammar-constrained multi-part stream as the PyTorch band, so the engine
    can run either. ``context_window`` overrides how many trailing tokens the cache
    keeps; it defaults to the recorded ``train_seq_len``.
    """
    from accompanist.eval.band import TrainedBand

    onnx_path = Path(onnx_path)
    if meta is None:
        sidecar = _sidecar_path(onnx_path)
        if not sidecar.exists():
            raise FileNotFoundError(f"no sidecar metadata at {sidecar}")
        meta = json.loads(sidecar.read_text())
    fmt = meta.get("format")
    if fmt != ONNX_M2_FORMAT:
        raise ValueError(
            f"unsupported ONNX sidecar format {fmt!r}, expected {ONNX_M2_FORMAT!r}"
        )
    config = _band_config_from_meta(meta)
    if not config.part_names:
        raise ValueError(
            "exported M2 model has no part_names; it is a single-part model, "
            "not a band"
        )
    model_meta = meta["model"]
    if context_window is None:
        recorded = meta.get("train_seq_len")
        context_window = int(recorded) if recorded else None
    net = OnnxCachedCausalModel(onnx_path, meta=meta)
    key = Key(**meta["key"]) if meta.get("key") else None
    model = TrainedBand(
        net,
        config,
        key=key,
        max_seq_len=int(model_meta["max_seq_len"]),
        context_window=context_window,
        part_names=config.part_names,
    )
    return OnnxBandCheckpoint(
        model=model,
        config=config,
        key=key,
        meta=meta,
        path=onnx_path,
    )
