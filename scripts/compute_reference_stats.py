"""Compute the DEL6 model-free reference statistics from real data.

Loads each source through its own loader, computes the model-free metrics on the
shared grid with :func:`accompanist.eval.reference.source_statistics`, and writes
a per-source reference file the evaluation reads as its default baseline. This
reads ``$DATA_DIR`` through the loaders, so it runs in a task, not in a gate.

Sources covered here are the ones whose loaders exist: the Weimar Jazz Database
(melodic), the Groove MIDI Dataset (drums) and the duet-pair accompaniment
(bass, built from Weimar charts rendered by MMA). Further sources (FiloBass,
JazzSAMBA, Jazz Harmony Treebank) slot in as new ``sources`` entries without
reshaping the file.

The duet-bass source is a like-for-like in-key reference for the bass M1
accompaniment: it reads the bass side of the duet-pair dataset (under
``$RUNS_DIR``), not ``$DATA_DIR``, and scores each untransposed bass line against
the key of the Weimar tune it was rendered from.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.eval.duet_reference import duet_bass_statistics, unambiguous_keys  # noqa: E402
from accompanist.eval.metrics import Chart  # noqa: E402
from accompanist.eval.reference import REFERENCE_SCHEMA, source_statistics  # noqa: E402
from accompanist.eval.sequences import OnsetEvent  # noqa: E402
from accompanist.eval.theory import Key, chord_pitch_classes, note_name_to_pc  # noqa: E402
from accompanist.groove import load_groove  # noqa: E402
from accompanist.tokenizer import Token, TokenizerConfig, TokenType  # noqa: E402
from accompanist.weimar import load_solos  # noqa: E402

DUET_SPLITS = ("train", "validation", "test")

DEFAULT_OUT = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "accompanist"
    / "eval"
    / "reference"
    / "reference_stats.json"
)

# WJazzD names a key as "<note>-<mode>" (or a bare note for major). Map its mode
# abbreviations onto the scales the theory module defines; modes it has no scale
# for (for example "blues") leave the solo without a key, so in-key rate skips it.
_WJAZZD_MODE = {
    "maj": "major",
    "min": "minor",
    "mix": "mixolydian",
    "dor": "dorian",
    "chrom": "chromatic",
}


def weimar_key(raw: str | None) -> Key | None:
    """Parse a WJazzD key string into a :class:`Key`, or None if not representable."""
    text = (raw or "").strip()
    if not text:
        return None
    note, _, mode = text.partition("-") if "-" in text else (text, "", "maj")
    scale = _WJAZZD_MODE.get(mode or "maj")
    if scale is None:
        return None
    try:
        return Key(note_name_to_pc(note), scale)
    except ValueError:
        return None


def weimar_chord_pcs(label: str | None) -> frozenset[int] | None:
    """Map a WJazzD chord label to its chord-tone pitch classes, or None.

    WJazzD writes a minor chord with a trailing ``-`` (``C-7``), a major seventh
    with ``j`` (``Fj7``), a diminished chord with ``o`` (``Bbo7``) and an
    augmented chord with ``+``. Extensions and alterations beyond the base
    quality are dropped onto the nearest quality the theory module knows; a slash
    chord keeps its upper chord. Labels with no clear triad (``NC``, ``sus``)
    return None, so the chord-tone metric does not judge onsets under them.
    """
    text = (label or "").strip()
    if not text or text.upper() == "NC":
        return None
    text = text.split("/", 1)[0].strip()  # drop the bass note of a slash chord
    if not text:
        return None
    i = 2 if len(text) > 1 and text[1] in "#b" else 1
    root, suffix = text[:i], text[i:]

    if "sus" in suffix:
        return None
    if "m7b5" in suffix:
        quality = "m7b5"
    elif suffix.startswith("o7"):
        quality = "dim7"
    elif suffix.startswith("o"):
        quality = "dim"
    elif suffix.startswith("j"):
        quality = "maj7"
    elif suffix.startswith("+"):
        quality = "aug"
    elif suffix.startswith("-"):
        rest = suffix[1:]
        if rest.startswith("j"):
            quality = "maj7"
        elif rest[:1] in ("7", "9"):
            quality = "min7"
        else:
            quality = "min"
    elif suffix.startswith("6"):
        quality = "6"
    elif suffix[:1] in ("7", "9"):
        quality = "7"
    elif suffix == "":
        quality = ""
    else:
        return None

    try:
        return chord_pitch_classes(root + quality)
    except ValueError:
        return None


def weimar_chart(tokens: list[Token], config: TokenizerConfig) -> Chart | None:
    """Build a chord chart from the CHORD markers in a WJazzD token stream.

    CHORD markers sit at the grid step where the chord changes; the active chord
    carries forward until the next change. Returns None when the stream has no
    parseable chord, so the chord-tone metric reports as non-applicable.
    """
    spbar = config.steps_per_bar
    bar = -1
    steps: list[int] = []
    pcs: list[frozenset[int] | None] = []
    position = 0
    for tok in tokens:
        if tok.type is TokenType.BAR:
            bar += 1
        elif tok.type is TokenType.POSITION:
            position = tok.value
        elif tok.type is TokenType.CHORD:
            step = max(bar, 0) * spbar + position
            steps.append(step)
            pcs.append(weimar_chord_pcs(tok.value))

    if not steps or all(p is None for p in pcs):
        return None

    def chart(onset: OnsetEvent) -> frozenset[int] | None:
        idx = bisect.bisect_right(steps, onset.step) - 1
        if idx < 0:
            return None
        return pcs[idx]

    return chart


def compute_weimar(db_path: Path) -> tuple[dict, int]:
    config = TokenizerConfig()
    sequences: list[list[Token]] = []
    keys: list[Key | None] = []
    charts: list[Chart | None] = []
    for solo in load_solos(db_path):
        if not solo.tokens:
            continue
        sequences.append(solo.tokens)
        keys.append(weimar_key(solo.key))
        charts.append(weimar_chart(solo.tokens, config))
    stats = source_statistics(sequences, config, keys=keys, charts=charts)
    stats["name"] = "Weimar Jazz Database (WJazzD)"
    stats["kind"] = "melodic"
    return stats, len(sequences)


def compute_groove(data_dir: Path, time_signature: str = "4-4") -> tuple[dict, int]:
    # The metrics assume the tokenizer's 4/4 grid; keep only matching performances.
    config = TokenizerConfig(num_voices=8)
    sequences: list[list[Token]] = []
    for perf in load_groove(data_dir):
        if time_signature and perf.time_signature != time_signature:
            continue
        if not perf.tokens:
            continue
        sequences.append(perf.tokens)
    stats = source_statistics(sequences, config)
    stats["name"] = "Groove MIDI Dataset"
    stats["kind"] = "drums"
    stats["time_signature"] = time_signature
    return stats, len(sequences)


def weimar_title_keys(db_path: Path) -> dict[str, Key]:
    """Map each Weimar tune title to its key, keeping only unambiguous titles.

    A duet pair records the tune title, not the solo it came from, so a title
    that appears with more than one key cannot be tied to a particular bass line
    and is dropped (see :func:`unambiguous_keys`).
    """
    raw_by_title: dict[str, set[str]] = defaultdict(set)
    for solo in load_solos(db_path):
        title = solo.title.strip() or f"melid-{solo.melid}"
        raw_by_title[title].add(solo.key)
    return unambiguous_keys(raw_by_title, weimar_key)


def compute_duet_bass(db_path: Path, duet_dir: Path) -> tuple[dict, dict]:
    """Bass reference from the duet-pair accompaniment, keyed by the Weimar tune."""
    tune_keys = weimar_title_keys(db_path)
    split_dirs = [duet_dir / split for split in DUET_SPLITS if (duet_dir / split).is_dir()]
    if not split_dirs:
        raise SystemExit(f"no duet-pair splits found under {duet_dir}")
    stats, selection = duet_bass_statistics(
        split_dirs, tune_keys, name="M1 duet-pair accompaniment (Weimar+MMA bass)"
    )
    return stats, selection


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    data_dir = os.environ.get("DATA_DIR")
    runs_dir = os.environ.get("RUNS_DIR")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=data_dir,
        help="dataset root (default: $DATA_DIR)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="reference file to write (default: the committed reference)",
    )
    parser.add_argument(
        "--duet-dir",
        default=(str(Path(runs_dir) / "m1_duet_pairs") if runs_dir else None),
        help="duet-pair dataset root for the bass reference (default: "
        "$RUNS_DIR/m1_duet_pairs)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.data_dir:
        raise SystemExit("no --data-dir given and DATA_DIR is not set")
    data_dir = Path(args.data_dir)

    weimar_stats, weimar_n = compute_weimar(data_dir / "wjazzd" / "wjazzd.db")
    groove_stats, groove_n = compute_groove(data_dir / "groove")

    if not args.duet_dir:
        raise SystemExit("no --duet-dir given and RUNS_DIR is not set")
    duet_stats, duet_selection = compute_duet_bass(
        data_dir / "wjazzd" / "wjazzd.db", Path(args.duet_dir)
    )

    reference = {
        "schema": REFERENCE_SCHEMA,
        "grid": {
            "steps_per_beat": TokenizerConfig().steps_per_beat,
            "beats_per_bar": TokenizerConfig().beats_per_bar,
        },
        "default_baseline_source": "weimar",
        "sources": {
            "weimar": weimar_stats,
            "groove": groove_stats,
            "duet_bass": duet_stats,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n")

    print(f"reference: wrote {out}")
    print(f"  weimar: {weimar_n} sequences, metrics {sorted(weimar_stats['metrics'])}")
    print(f"  groove: {groove_n} sequences, metrics {sorted(groove_stats['metrics'])}")
    print(
        f"  duet_bass: {duet_selection['bass_lines_scored']} bass lines "
        f"({duet_selection['skipped_unknown_key']} untransposed pairs skipped for "
        f"an unknown key), metrics {sorted(duet_stats['metrics'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
