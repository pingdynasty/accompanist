"""Offline tests for the duet-pair bass reference statistics.

These build a tiny duet dataset in-memory (no ``$DATA_DIR``, no ``$RUNS_DIR``, no
MMA, no network) and check the bass-voice extraction, the unambiguous-key map
and the end-to-end aggregation, including that transposition does not change the
in-key rate.
"""

from pathlib import Path

import pytest

from accompanist.charts import NOTE_NAMES
from accompanist.duet import (
    ACCOMPANIMENT_VOICE,
    PERFORMER_VOICE,
    SOURCE_WEIMAR,
    pair_ids,
    transposed_pairs,
    write_duet_dataset,
)
from accompanist.eval.duet_reference import (
    accompaniment_tokens,
    duet_bass_statistics,
    unambiguous_keys,
)
from accompanist.eval.sequences import iter_onsets
from accompanist.eval.theory import Key
from accompanist.tokenizer import Note, Tokenizer, TokenizerConfig


@pytest.fixture
def tokenizer() -> Tokenizer:
    return Tokenizer(TokenizerConfig())


def _c_major_bass() -> list[Note]:
    # One note per beat across a bar, all C-major pitch classes (C, E, G, B).
    return [
        Note(36, 80, 0.0, 1.0),
        Note(40, 80, 1.0, 2.0),
        Note(43, 80, 2.0, 3.0),
        Note(47, 80, 3.0, 4.0),
    ]


def _performer() -> list[Note]:
    return [Note(72, 80, 0.0, 1.0), Note(74, 80, 2.0, 3.0)]


def test_accompaniment_tokens_extracts_only_its_voice(tokenizer: Tokenizer):
    performer = _performer()
    bass = _c_major_bass()
    ids = pair_ids(performer, bass, tokenizer)
    vocab = tokenizer.vocab

    bass_onsets = list(
        iter_onsets(accompaniment_tokens(ids, vocab, ACCOMPANIMENT_VOICE), tokenizer.config)
    )
    perf_onsets = list(
        iter_onsets(accompaniment_tokens(ids, vocab, PERFORMER_VOICE), tokenizer.config)
    )

    assert [o.pitch for o in bass_onsets] == [n.pitch for n in bass]
    assert all(o.voice == ACCOMPANIMENT_VOICE for o in bass_onsets)
    assert [o.pitch for o in perf_onsets] == [n.pitch for n in performer]
    assert all(o.voice == PERFORMER_VOICE for o in perf_onsets)


def test_unambiguous_keys_drops_multi_key_and_unparsable():
    def parse(raw: str) -> Key | None:
        return Key.parse(raw) if raw else None

    raw_by_title = {
        "Single": {"C major"},
        "TwoKeys": {"C major", "G major"},
        "NoKey": {""},
    }
    keys = unambiguous_keys(raw_by_title, parse)
    assert set(keys) == {"Single"}
    assert keys["Single"] == Key(0, "major")


def _write_tiny_duet(out_dir: Path, tokenizer: Tokenizer) -> None:
    def key_name(offset: int) -> str:
        return NOTE_NAMES[offset % 12]

    pairs = []
    # Two tunes with a known key, one tune whose key is unknown. Each gets an
    # untransposed pair (label "C") plus a transposed copy (label "D").
    for tune_id in ("Known-A", "Known-B", "Unknown"):
        pairs.extend(
            transposed_pairs(
                _performer(),
                _c_major_bass(),
                tokenizer,
                source=SOURCE_WEIMAR,
                tune_id=tune_id,
                synthetic=True,
                offsets=[0, 2],
                key_name=key_name,
            )
        )
    write_duet_dataset(out_dir, pairs, tokenizer.config)


def test_duet_bass_statistics_scores_untransposed_only(tmp_path, tokenizer: Tokenizer):
    _write_tiny_duet(tmp_path, tokenizer)
    split_dirs = [tmp_path / s for s in ("train", "validation", "test")]
    tune_keys = {"Known-A": Key(0, "major"), "Known-B": Key(0, "major")}

    stats, selection = duet_bass_statistics(
        split_dirs, tune_keys, name="tiny bass"
    )

    # Two known tunes, one untransposed pair each; the "D" copies and the
    # unknown-key tune are not scored.
    assert selection["bass_lines_scored"] == 2
    assert selection["untransposed_pairs"] == 3
    assert selection["skipped_unknown_key"] == 1
    assert stats["name"] == "tiny bass"
    assert stats["kind"] == "bass"
    assert stats["sequence_count"] == 2
    # The bass is wholly within C major, scored against C major.
    assert stats["metrics"]["in_key_rate"]["mean"] == pytest.approx(1.0)


def test_duet_bass_in_key_rate_is_transposition_invariant(tokenizer: Tokenizer):
    # A bass with an out-of-key note so the rate is not a trivial 1.0.
    bass = [Note(36, 80, 0.0, 1.0), Note(37, 80, 1.0, 2.0), Note(43, 80, 2.0, 3.0)]
    vocab = tokenizer.vocab

    def rate_for(offset: int) -> float:
        notes = [Note(n.pitch + offset, n.velocity, n.start, n.end) for n in bass]
        ids = pair_ids(_performer(), notes, tokenizer)
        onsets = list(
            iter_onsets(accompaniment_tokens(ids, vocab, ACCOMPANIMENT_VOICE), tokenizer.config)
        )
        from accompanist.eval.metrics import in_key_rate

        return in_key_rate(onsets, Key(offset % 12, "major")).value

    base = rate_for(0)
    assert base == pytest.approx(2 / 3)
    for offset in (2, 5, 7):
        assert rate_for(offset) == pytest.approx(base)


def test_duet_bass_statistics_rejects_no_known_keys(tmp_path, tokenizer: Tokenizer):
    _write_tiny_duet(tmp_path, tokenizer)
    split_dirs = [tmp_path / s for s in ("train", "validation", "test")]
    with pytest.raises(ValueError):
        duet_bass_statistics(split_dirs, {}, name="tiny bass")
