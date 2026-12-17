"""A trained checkpoint loads through eval.load_checkpoint and accompanies.

Trains a tiny model on a small duet fixture (performer on the lower voice,
accompaniment on the next) just enough that greedy decoding emits an
accompaniment, saves it, then drives the evaluation loader and the generation
adapter. CPU-only and fast. A separate deterministic stand-in net isolates the
performer-conditioning of the adapter itself, with no training.
"""

from pathlib import Path

from accompanist.dataset import write_dataset
from accompanist.duet import pair_ids
from accompanist.eval import TrainedAccompanist, evaluate_checkpoint, load_checkpoint
from accompanist.eval.theory import Key
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig, Vocabulary
from accompanist.training import TrainConfig
from accompanist.training.trainer import M1Trainer

# A two-bar duet the tiny model can overfit: the performer plays a note on each
# beat and the bass plays a root under it, so the model has an accompaniment
# voice to learn.
_DUET_PERFORMER = [Note(60 + (b % 4), 90, float(b), b + 0.5) for b in range(8)]
_DUET_BASS = [Note(40 + (b % 3), 80, float(b), b + 0.9) for b in range(8)]


class _ContextCountNet:
    """A deterministic stand-in whose next-token logits count the context.

    The logit for each id is how often that id already appears in the input
    window, so a greedy pick is the most frequent allowed id seen so far. The
    output therefore depends on exactly what tokens precede it. Because the
    adapter interleaves the performer's tokens into that window, two different
    performers drive different picks; an adapter that ignored the performer would
    feed an identical window and pick identically. This isolates the defect from
    issue33 without training a model.
    """

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def eval(self):
        return self

    def __call__(self, ids):
        import torch

        counts = torch.zeros(self.vocab_size)
        for tid in ids[0].tolist():
            counts[tid] += 1.0
        seq_len = ids.shape[1]
        logits = torch.zeros(1, seq_len, self.vocab_size)
        logits[0, -1, :] = counts
        return logits


def _dense_performer() -> list[Note]:
    # Four distinct onsets across the bar.
    return [Note(60 + 2 * b, 90, float(b), b + 0.9) for b in range(4)]


def _held_performer() -> list[Note]:
    # One onset held across the whole bar: the same span, very different content.
    return [Note(72, 90, 0.0, 4.0)]


def _write_duet_fixture(path: Path, config: TokenizerConfig) -> Path:
    tokenizer = Tokenizer(config)
    ids = pair_ids(_DUET_PERFORMER, _DUET_BASS, tokenizer)
    return write_dataset(path / "duet", [ids] * 4, config)


def _trained_checkpoint(path: Path, steps: int = 300) -> Path:
    dataset = _write_duet_fixture(path, TokenizerConfig())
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
            "seq_len": 300,
            "batch_size": 8,
            "lr": 3e-3,
            "eval_key_tonic": 0,
            "eval_key_mode": "major",
        }
    )
    trainer = M1Trainer(cfg)
    for _ in range(steps):
        trainer.train_step()
    ckpt = path / "trained.ckpt"
    trainer.save(ckpt)
    return ckpt


def test_trained_checkpoint_loads_and_accompanies(tmp_path):
    ckpt = _trained_checkpoint(tmp_path)
    loaded = load_checkpoint(ckpt)
    assert isinstance(loaded.model, TrainedAccompanist)
    assert loaded.key == Key(0, "major")

    notes = loaded.model.accompany(list(_DUET_PERFORMER), loaded.config)
    assert notes, "a trained duet model should decode at least one note"
    config = loaded.config
    for n in notes:
        assert config.min_pitch <= n.pitch <= config.max_pitch
        assert n.end > n.start
        assert 0 <= n.voice < config.num_voices
    # Grid-valid: the notes re-encode without error.
    Tokenizer(config).encode(notes)


def test_trained_decode_is_deterministic(tmp_path):
    ckpt = _trained_checkpoint(tmp_path)
    config = load_checkpoint(ckpt).config
    a = load_checkpoint(ckpt).model.accompany(list(_DUET_PERFORMER), config)
    b = load_checkpoint(ckpt).model.accompany(list(_DUET_PERFORMER), config)
    assert a == b


def test_make_eval_can_evaluate_a_trained_checkpoint(tmp_path):
    ckpt = _trained_checkpoint(tmp_path)
    out = tmp_path / "eval"
    result = evaluate_checkpoint(ckpt, out_dir=out, history_path=out / "history.jsonl")
    assert result.report_path.exists()
    assert "in_key_rate" in result.report_path.read_text()


def _conditioning_adapter(config: TokenizerConfig) -> TrainedAccompanist:
    net = _ContextCountNet(len(Vocabulary(config)))
    return TrainedAccompanist(net, config, max_seq_len=512)


def test_decode_conditions_on_performer():
    # Two performers over the same one-bar span but different content must yield
    # different accompaniment: the exact defect from issue33.
    config = TokenizerConfig()
    adapter = _conditioning_adapter(config)

    dense = adapter.accompany(_dense_performer(), config)
    held = adapter.accompany(_held_performer(), config)

    assert dense != held, "accompaniment must depend on the performer content"


def test_decode_is_deterministic_per_performer():
    config = TokenizerConfig()
    adapter = _conditioning_adapter(config)
    performer = _dense_performer()
    assert adapter.accompany(performer, config) == adapter.accompany(performer, config)


def test_accompaniment_excludes_the_performer_part():
    # The returned part must be the accompaniment voice alone. The performer here
    # holds one note across the whole bar; were it leaking into the output, it
    # would overlap the accompaniment onsets and break the single-voice invariant.
    config = TokenizerConfig()
    adapter = _conditioning_adapter(config)
    accompaniment = adapter.accompany(_held_performer(), config)
    ordered = sorted(accompaniment, key=lambda n: n.start)
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        assert later.start >= earlier.end - 1e-9, "accompaniment must be one voice"
    # The returned part re-encodes on the grid without error.
    Tokenizer(config).encode(accompaniment)
