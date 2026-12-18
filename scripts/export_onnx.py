"""Export a trained causal model to ONNX and optionally verify equivalence (DEL8).

Handles both model families, routing on the model's position encoding.

Sources:

* ``--checkpoint PATH`` exports a trained checkpoint (the trained-model torch
  archive the training runner writes), carrying its tokenizer config, training
  window and key into the sidecar. An M1 (learned-absolute) checkpoint exports its
  full forward; an M2 (rotary band) checkpoint exports its per-step cached forward.
* ``--fixture`` builds a tiny M1 model in memory from a small synthetic duet and
  exports it. ``--m2-fixture`` builds a tiny rotary band model in memory and
  exports it. Neither needs ``$DATA_DIR``, a GPU or the network, so the whole
  export path can be exercised end to end without a trained checkpoint.

With ``--verify`` the script loads the exported model back and confirms it
reproduces the PyTorch model's output tokens, which is the DEL8 done-when. For M1
that is the decoded accompaniment on the DEL6 scripted stimuli; for M2 that is the
grammar-constrained band decode across all parts under the fixed decode seed.

Examples::

    python scripts/export_onnx.py --checkpoint "$RUNS_DIR/m1-001/checkpoints/step_078284.ckpt" \
        --out "$RUNS_DIR/m1-001/m1.onnx" --verify
    python scripts/export_onnx.py --checkpoint "$RUNS_DIR/m2-band-002/checkpoints/latest.ckpt" \
        --out "$RUNS_DIR/m2-band-002/m2.onnx" --verify
    python scripts/export_onnx.py --fixture --out /tmp/m1_fixture.onnx --verify
    python scripts/export_onnx.py --m2-fixture --out /tmp/m2_fixture.onnx --verify
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.dataset import (
    tokenizer_config_from_dict,  # noqa: E402
    write_dataset,  # noqa: E402
)
from accompanist.duet import pair_ids  # noqa: E402
from accompanist.eval import TrainedAccompanist  # noqa: E402
from accompanist.eval.band import TrainedBand, load_band_checkpoint  # noqa: E402
from accompanist.eval.m2 import standard_chart_expectations  # noqa: E402
from accompanist.eval.scripted import scripted_performances  # noqa: E402
from accompanist.eval.theory import Key  # noqa: E402
from accompanist.onnx_export import (  # noqa: E402
    export_net,
    load_m1_checkpoint,
    load_trained_net,
    max_logit_diff,
)
from accompanist.onnx_infer import (  # noqa: E402
    load_onnx_accompanist,
    load_onnx_band,
)
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig, Vocabulary  # noqa: E402

_M2_PART_NAMES = ("performer", "bass", "piano", "drums", "melodic")
_M2_CHORD_LABELS = ("C7", "F7", "G7", "Dm7", "Cmaj7", "Cm7", "Fm7")


def _build_fixture_net(tmp_dir: Path, steps: int):
    """Train a tiny M1 model on a synthetic duet and return it ready to export."""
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


def _build_m2_fixture(tmp_dir: Path):
    """Build a tiny rotary band model in memory and save it in the trained format.

    A fixed-seed untrained net is enough to exercise the export path end to end; it
    is not musical, but both backends read the same weights so --verify checks a
    faithful export, not quality.
    """
    import torch

    config = TokenizerConfig(
        steps_per_beat=4,
        beats_per_bar=4,
        num_voices=4,
        chord_labels=_M2_CHORD_LABELS,
        max_choruses=4,
        part_names=_M2_PART_NAMES,
    )
    from accompanist.model import ModelConfig, build_model

    vocab_size = len(Vocabulary(config))
    model_config = ModelConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_seq_len=128,
        position="rotary",
    )
    net = build_model(model_config, seed=0)
    tokenizer = {
        "steps_per_beat": config.steps_per_beat,
        "beats_per_bar": config.beats_per_bar,
        "num_voices": config.num_voices,
        "min_pitch": config.min_pitch,
        "max_pitch": config.max_pitch,
        "velocity_bins": config.velocity_bins,
        "microtiming_bins": config.microtiming_bins,
        "chord_labels": list(config.chord_labels),
        "max_choruses": config.max_choruses,
        "part_names": list(config.part_names),
        "ticks_per_beat": config.ticks_per_beat,
    }
    ckpt = tmp_dir / "m2_fixture.ckpt"
    torch.save(
        {
            "format": "accompanist-model-v1",
            "tokenizer": tokenizer,
            "model": model_config.as_dict(),
            "state_dict": net.state_dict(),
            "key": {"tonic": 0, "mode": "major"},
            "train_seq_len": 128,
        },
        ckpt,
    )
    net, model_config, payload = load_trained_net(ckpt)
    return ckpt, net, model_config, payload


def _verify_m1(net, exported, config, key) -> int:
    """Compare the PyTorch and ONNX M1 decode on the scripted stimuli; report."""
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


def _verify_m2(ckpt_path: Path, exported, config) -> int:
    """Compare the PyTorch and ONNX band decode across all parts; report."""
    pt_band = load_band_checkpoint(ckpt_path).model
    onnx_band = load_onnx_band(exported.onnx_path).model
    if not isinstance(onnx_band, TrainedBand):
        print("verify: ONNX band did not load as a TrainedBand")
        return 1

    def signature(score):
        return {
            part: [(n.pitch, round(n.start, 6), round(n.end, 6), n.velocity) for n in notes]
            for part, notes in sorted(score.parts.items())
        }

    mismatches = 0
    charts = ["ii_V_I", "blues_major"]
    for band in (pt_band, onnx_band):
        band.max_bars = 4
        band.seed = 0
    for name in charts:
        chart = standard_chart_expectations([name], [0], choruses=1)[0]
        pt_score = pt_band.accompany_chart(chart, config, None)
        onnx_score = onnx_band.accompany_chart(chart, config, None)
        ok = signature(pt_score) == signature(onnx_score)
        mismatches += not ok
        parts = ",".join(f"{p}:{len(n)}" for p, n in sorted(pt_score.parts.items()))
        print(f"  {name:12s} parts[{parts}] equal={ok}")
    if mismatches:
        print(f"verify: FAILED, {mismatches} charts differ")
        return 1
    print(f"verify: OK, all {len(charts)} charts match PyTorch band output tokens")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained model to ONNX.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="trained checkpoint to export (M1 or M2)")
    source.add_argument(
        "--fixture",
        action="store_true",
        help="build and export a tiny in-repo M1 model (no dataset/GPU/network)",
    )
    source.add_argument(
        "--m2-fixture",
        action="store_true",
        help="build and export a tiny in-repo M2 band model (no dataset/GPU/network)",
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
        ckpt = Path(args.checkpoint)
        net, model_config, payload = load_trained_net(ckpt)
        exported = export_net(
            net,
            model_config,
            out,
            tokenizer_meta=payload["tokenizer"],
            train_seq_len=payload.get("train_seq_len"),
            key=payload.get("key"),
            chord=payload.get("chord"),
            opset=opset,
            source=ckpt.name,
        )
        print(f"export_onnx: wrote {exported.onnx_path} (+ {exported.meta_path.name})")
        if args.verify:
            config = tokenizer_config_from_dict(payload["tokenizer"])
            key = Key(**payload["key"]) if payload.get("key") else None
            if model_config.position == "rotary":
                return _verify_m2(ckpt, exported, config)
            return _verify_m1(net, exported, config, key)
        return 0

    if args.m2_fixture:
        with tempfile.TemporaryDirectory() as td:
            ckpt, net, model_config, payload = _build_m2_fixture(Path(td))
            exported = export_net(
                net,
                model_config,
                out,
                tokenizer_meta=payload["tokenizer"],
                train_seq_len=payload.get("train_seq_len"),
                key=payload.get("key"),
                chord=payload.get("chord"),
                opset=opset,
                source="m2-fixture",
            )
            print(f"export_onnx: wrote {exported.onnx_path} (+ {exported.meta_path.name})")
            if args.verify:
                config = tokenizer_config_from_dict(payload["tokenizer"])
                return _verify_m2(ckpt, exported, config)
        return 0

    # --fixture (M1)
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
            config = tokenizer_config_from_dict(payload["tokenizer"])
            key = Key(**payload["key"]) if payload.get("key") else None
            return _verify_m1(net, exported, config, key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
