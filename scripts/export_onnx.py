"""Export the M1 causal model to ONNX and optionally verify equivalence (DEL8).

Two sources:

* ``--checkpoint PATH`` exports a trained M1 checkpoint (the trained-model torch
  archive the training runner writes), carrying its tokenizer config, training
  window and key into the sidecar.
* ``--fixture`` builds a tiny M1 model in memory from a small synthetic duet (no
  ``$DATA_DIR``, GPU or network) and exports it, so the whole export path can be
  exercised end to end without a trained checkpoint.

With ``--verify`` the script loads the exported model back through
:func:`accompanist.onnx_infer.load_onnx_accompanist` and confirms it reproduces
the PyTorch model's output tokens on the DEL6 scripted stimuli over the faithful
training window, which is the DEL8 done-when (same output tokens as PyTorch).

Examples::

    python scripts/export_onnx.py --checkpoint "$RUNS_DIR/m1-001/checkpoints/step_078284.ckpt" \
        --out "$RUNS_DIR/m1-001/m1.onnx" --verify
    python scripts/export_onnx.py --fixture --out /tmp/m1_fixture.onnx --verify
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.dataset import write_dataset  # noqa: E402
from accompanist.duet import pair_ids  # noqa: E402
from accompanist.eval import TrainedAccompanist, load_checkpoint  # noqa: E402
from accompanist.eval.scripted import scripted_performances  # noqa: E402
from accompanist.eval.theory import Key  # noqa: E402
from accompanist.onnx_export import (  # noqa: E402
    export_checkpoint,
    export_net,
    load_m1_checkpoint,
    max_logit_diff,
)
from accompanist.onnx_infer import load_onnx_accompanist  # noqa: E402
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig  # noqa: E402


def _build_fixture_net(tmp_dir: Path, steps: int):
    """Train a tiny M1 model on a synthetic duet and return it ready to export.

    Mirrors the shape of a real M1 checkpoint (a learned-absolute causal model and
    its tokenizer/seq-len/key metadata) at a size that trains in a second or two on
    CPU, so ``--fixture`` needs no dataset, GPU or network.
    """
    from accompanist.training import TrainConfig
    from accompanist.training.trainer import M1Trainer

    config = TokenizerConfig()
    performer = [Note(60 + (b % 4), 90, float(b), b + 0.5) for b in range(8)]
    bass = [Note(40 + (b % 3), 80, float(b), b + 0.9) for b in range(8)]
    ids = pair_ids(performer, bass, Tokenizer(config))
    dataset = write_dataset(tmp_dir / "duet", [ids] * 4, config)
    cfg = TrainConfig.from_dict(
        {
            "model": "m1",
            "steps": steps,
            "seed": 0,
            "dataset": str(dataset),
            "d_model": 32,
            "n_layers": 1,
            "n_heads": 2,
            "d_ff": 64,
            "max_seq_len": 320,
            "seq_len": 256,
            "batch_size": 8,
            "lr": 3e-3,
            "eval_key_tonic": 0,
            "eval_key_mode": "major",
        }
    )
    trainer = M1Trainer(cfg)
    for _ in range(steps):
        trainer.train_step()
    ckpt = tmp_dir / "fixture.ckpt"
    trainer.save(ckpt)
    net, model_config, payload = load_m1_checkpoint(ckpt)
    return net, model_config, payload


def _verify(net, exported, config, key) -> int:
    """Compare the PyTorch and ONNX decode on the scripted stimuli; report."""
    loaded = load_onnx_accompanist(exported.onnx_path)
    train_seq_len = exported.meta.get("train_seq_len")
    pt_adapter = TrainedAccompanist(
        net,
        config,
        max_seq_len=exported.meta["model"]["max_seq_len"],
        context_window=train_seq_len,
    )
    onnx_adapter = loaded.model

    performances = scripted_performances(key) if key else []
    if not performances:
        print("verify: no key recorded, cannot run the scripted stimuli")
        return 1
    mismatches = 0
    for perf in performances:
        pt_notes = pt_adapter.accompany(list(perf.notes), config)
        onnx_notes = onnx_adapter.accompany(list(perf.notes), config)
        ok = pt_notes == onnx_notes
        mismatches += not ok
        print(f"  {perf.name:16s} notes={len(pt_notes):3d} equal={ok}")

    # One numeric fidelity reading over a representative window.
    import torch

    from accompanist.onnx_infer import OnnxCausalModel

    onnx_net = OnnxCausalModel(exported.onnx_path)
    ids = torch.zeros((1, min(64, exported.meta["model"]["max_seq_len"])), dtype=torch.long)
    diff = max_logit_diff(net, onnx_net, ids)
    print(f"  max logit diff over a {ids.shape[1]}-token window: {diff:.3e}")
    if mismatches:
        print(f"verify: FAILED, {mismatches} stimuli differ")
        return 1
    print(f"verify: OK, all {len(performances)} stimuli match PyTorch output tokens")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the M1 model to ONNX.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="trained M1 checkpoint to export")
    source.add_argument(
        "--fixture",
        action="store_true",
        help="build and export a tiny in-repo M1 model (no dataset/GPU/network)",
    )
    parser.add_argument("--out", required=True, help="output .onnx path")
    parser.add_argument(
        "--opset", type=int, default=None, help="ONNX opset (default: module default)"
    )
    parser.add_argument(
        "--steps", type=int, default=300, help="training steps for --fixture (default: 300)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="load the export back and confirm it matches PyTorch output tokens",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import tempfile

    from accompanist.onnx_export import DEFAULT_OPSET

    args = parse_args(argv)
    opset = args.opset if args.opset is not None else DEFAULT_OPSET
    out = Path(args.out)

    if args.checkpoint:
        exported = export_checkpoint(args.checkpoint, out, opset=opset)
        print(f"export_onnx: wrote {exported.onnx_path} (+ {exported.meta_path.name})")
        if args.verify:
            net, _, payload = load_m1_checkpoint(args.checkpoint)
            config = load_checkpoint(args.checkpoint).config
            key = Key(**payload["key"]) if payload.get("key") else None
            return _verify(net, exported, config, key)
        return 0

    # --fixture
    with tempfile.TemporaryDirectory() as td:
        net, model_config, payload = _build_fixture_net(Path(td), args.steps)
        exported = export_net(
            net,
            model_config,
            out,
            tokenizer_meta=payload["tokenizer"],
            train_seq_len=payload.get("train_seq_len"),
            key=payload.get("key"),
            chord=payload.get("chord"),
            opset=opset,
            source="fixture",
        )
        print(f"export_onnx: wrote {exported.onnx_path} (+ {exported.meta_path.name})")
        if args.verify:
            from accompanist.dataset import tokenizer_config_from_dict

            config = tokenizer_config_from_dict(payload["tokenizer"])
            key = Key(**payload["key"]) if payload.get("key") else None
            return _verify(net, exported, config, key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
