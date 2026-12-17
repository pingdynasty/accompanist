"""Loader for the Jazz Harmony Treebank charts into the common chart format (DEL1).

The Jazz Harmony Treebank (JHT) is a corpus of chord charts of jazz standards.
Each tune is a chord sequence laid out on a bar/beat grid plus metadata; the
corpus carries no audio or MIDI, only the symbolic changes, so this is a chart
loader for M2 (G2/DEL5) rather than a performance loader. The source
``treebank.json`` is a JSON array of tune objects with these fields:

``title``, ``composers``, ``year``, ``key``
    Tune metadata. ``key`` is the home key as a note name.
``meter``
    ``{"numerator": n, "denominator": d}``; the corpus is quarter-note-beat
    music (``d`` is 4 throughout, meters 3/4, 4/4 and 6/4).
``measures``, ``beats``, ``chords``
    Three parallel arrays, one entry per chord onset. ``measures[i]`` is the
    1-indexed bar the chord falls in, ``beats[i]`` the 1-indexed beat within that
    bar, and ``chords[i]`` the leadsheet chord symbol (for example ``"D7"``,
    ``"G^7"``, ``"F#m7"``, ``"D%7"``). Measure numbers are non-decreasing; a bar
    with no onset simply does not appear, and the chord sounding into it is the
    previous onset (the chord sustains).
``turnaround`` (optional)
    The corpus's turnaround marker, a bar count, when present (the corpus uses 0
    for none and -1 where unannotated); the value is passed through unchanged.
``trees``, ``comments`` (optional)
    Harmonic analysis and editorial notes; not read here.

Form/section info
-----------------
JHT does not label named sections (no explicit A/B/bridge). The form a chart
carries is its bar layout: :attr:`JhtTune.num_bars` is the chorus length in bars
(the span from the first to the last bar that holds an onset) and
:attr:`JhtTune.turnaround` the corpus turnaround marker when present. ``meter``
and ``key`` complete the form description.

Mapping chords onto beats and bars
-----------------------------------
The chart is mapped onto the tokenizer's existing BAR / POSITION / CHORD
vocabulary on the tokenizer's own grid; the grid and vocabulary are not
redefined here. For each chord onset:

- the **bar index** is ``measure - first_measure`` (0-indexed), so the first bar
  that carries an onset is bar 0;
- the **grid position** within the bar is ``(beat - 1) * steps_per_beat``, since
  a beat is one quarter note and the grid has ``steps_per_beat`` ticks per beat
  (beat 1 maps to position 0, beat 2 to ``steps_per_beat``, and so on). A beat
  that runs past the tokenizer's 4-beat bar (rare off-meter entries, and beats 5
  and 6 of a 6/4 bar) is clamped to the bar's last grid tick so the position
  stays a valid POSITION id.

The tokenized chart is a flat token stream, one bar at a time::

    BAR
      POSITION(p) CHORD(label)
      POSITION(p2) CHORD(label2)
    BAR            # a bar with no onset: the chord sustains
    BAR
      POSITION(p) CHORD(label)
      ...

Every bar from the first to the last onset bar emits a BAR token so empty bars
(a sustaining chord) keep the bar count honest; a bar's chords follow in beat
order. The CHORD label is the treebank's leadsheet symbol used verbatim.

Chord labels and model ids
--------------------------
The tokenizer reserves the CHORD token type but leaves its label set empty by
default, so the default vocabulary cannot map a CHORD token to an id. To encode a
corpus to ids for M2, build a tokenizer whose config carries the chart's labels,
which this module collects with :func:`collect_chord_labels`::

    tunes = list(load_jht(data_dir))
    labels = collect_chord_labels(tunes)
    tk = chord_tokenizer(labels)
    ids = tk.vocab.encode_ids(tunes[0].tokens)

This uses the tokenizer's own ``chord_labels`` config slot; it does not change
the tokenizer. The licence (CC BY-NC-SA 4.0) is recorded in ``LICENSE.txt``
beside the data by the download step; this loader never writes the data.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from accompanist.tokenizer import Token, Tokenizer, TokenizerConfig, TokenType

__all__ = [
    "TREEBANK_FILENAME",
    "ChartChord",
    "JhtTune",
    "chord_tokenizer",
    "collect_chord_labels",
    "default_tokenizer",
    "find_jht_root",
    "load_jht",
]

TREEBANK_FILENAME = "treebank.json"


def default_tokenizer() -> Tokenizer:
    """A tokenizer on the default grid, used only for its bar/beat grid here."""
    return Tokenizer(TokenizerConfig())


def chord_tokenizer(chord_labels: Iterable[str]) -> Tokenizer:
    """A tokenizer whose vocabulary can encode the given chord labels.

    The labels fill the tokenizer's ``chord_labels`` config slot so that CHORD
    tokens map to ids; the grid stays the default. Pass the result's
    ``vocab.encode_ids`` a chart's :attr:`JhtTune.tokens`.
    """
    return Tokenizer(TokenizerConfig(chord_labels=tuple(chord_labels)))


@dataclass(frozen=True)
class ChartChord:
    """One chord onset placed on the bar/beat grid.

    ``label`` is the treebank leadsheet symbol. ``measure`` and ``beat`` are the
    1-indexed source bar and beat. ``bar`` is the 0-indexed bar in the token
    stream and ``position`` the grid tick within that bar (see the module
    docstring for the mapping).
    """

    label: str
    measure: int
    beat: int
    bar: int
    position: int


@dataclass(frozen=True)
class JhtTune:
    """One JHT tune as a chord chart in the common format.

    ``title``, ``composers``, ``key`` are the tune metadata (``""`` when the
    source omits a string field) and ``year`` the composition year (``None`` when
    absent). ``meter`` is the signature as ``"num/den"``. ``num_bars`` is the
    chorus length in bars and ``turnaround`` the corpus turnaround marker in bars
    (``None`` when the source omits it). ``chords`` is the chord sequence as
    :class:`ChartChord` records in onset order, and ``tokens`` the tokenized chart
    on the shared grid (BAR / POSITION / CHORD); map it to ids with a
    :func:`chord_tokenizer` built over :func:`collect_chord_labels`.
    """

    title: str
    composers: str
    year: int | None
    key: str
    meter: str
    num_bars: int
    turnaround: int | None
    chords: list[ChartChord]
    tokens: list[Token]


def find_jht_root(data_dir: str | Path) -> Path:
    """Locate the JHT root (the directory holding ``treebank.json``).

    Accepts either that directory directly or a parent holding it one level down
    in ``jht/`` (the layout the download step unpacks into ``$DATA_DIR/jht``).
    """
    root = Path(data_dir)
    for candidate in (root, root / "jht"):
        if (candidate / TREEBANK_FILENAME).is_file():
            return candidate
    raise FileNotFoundError(f"no {TREEBANK_FILENAME} found under {root}")


def _meter_string(meter: object) -> str:
    if isinstance(meter, dict):
        num = meter.get("numerator")
        den = meter.get("denominator")
        if num is not None and den is not None:
            return f"{num}/{den}"
    return ""


def _year(raw: object) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    return None


def _position(beat: int, config: TokenizerConfig) -> int:
    """Grid tick within the bar for a 1-indexed beat, clamped into the bar."""
    pos = (beat - 1) * config.steps_per_beat
    return max(0, min(pos, config.steps_per_bar - 1))


def _chart_chords(tune: dict, config: TokenizerConfig) -> list[ChartChord]:
    measures = tune.get("measures") or []
    beats = tune.get("beats") or []
    labels = tune.get("chords") or []
    if not measures:
        return []
    first_measure = measures[0]
    chords: list[ChartChord] = []
    for measure, beat, label in zip(measures, beats, labels, strict=False):
        chords.append(
            ChartChord(
                label=str(label),
                measure=measure,
                beat=beat,
                bar=measure - first_measure,
                position=_position(beat, config),
            )
        )
    return chords


def _chart_tokens(chords: list[ChartChord], num_bars: int) -> list[Token]:
    """Flatten the chart to a BAR / POSITION / CHORD stream, one bar at a time."""
    if num_bars <= 0:
        return []
    by_bar: dict[int, list[ChartChord]] = {}
    for chord in chords:
        by_bar.setdefault(chord.bar, []).append(chord)
    tokens: list[Token] = []
    for bar in range(num_bars):
        tokens.append(Token(TokenType.BAR))
        for chord in sorted(by_bar.get(bar, []), key=lambda c: c.position):
            tokens.append(Token(TokenType.POSITION, chord.position))
            tokens.append(Token(TokenType.CHORD, chord.label))
    return tokens


def collect_chord_labels(tunes: Iterable[JhtTune]) -> tuple[str, ...]:
    """The sorted unique chord labels across the given tunes.

    Pass the result to :func:`chord_tokenizer` to get a vocabulary that can
    encode the tunes' chart tokens to ids.
    """
    labels: set[str] = set()
    for tune in tunes:
        for chord in tune.chords:
            labels.add(chord.label)
    return tuple(sorted(labels))


def load_jht(
    data_dir: str | Path,
    *,
    tokenizer: Tokenizer | None = None,
    titles: Iterable[str] | None = None,
    limit: int | None = None,
) -> Iterator[JhtTune]:
    """Yield :class:`JhtTune` records from the unpacked treebank.

    ``data_dir`` is the dataset root (see :func:`find_jht_root`). ``tokenizer``
    supplies the bar/beat grid and defaults to :func:`default_tokenizer`.
    ``titles`` keeps only tunes whose title is in the given set; ``limit`` stops
    after that many tunes. Tunes are yielded in the order they appear in
    ``treebank.json``.
    """
    root = find_jht_root(data_dir)
    tk = tokenizer or default_tokenizer()
    config = tk.config
    title_filter = set(titles) if titles is not None else None

    with open(root / TREEBANK_FILENAME) as fh:
        corpus = json.load(fh)

    yielded = 0
    for tune in corpus:
        if limit is not None and yielded >= limit:
            return
        title = str(tune.get("title", ""))
        if title_filter is not None and title not in title_filter:
            continue
        chords = _chart_chords(tune, config)
        num_bars = (max(c.bar for c in chords) + 1) if chords else 0
        yield JhtTune(
            title=title,
            composers=str(tune.get("composers", "")),
            year=_year(tune.get("year")),
            key=str(tune.get("key", "")),
            meter=_meter_string(tune.get("meter")),
            num_bars=num_bars,
            turnaround=(
                tune["turnaround"] if isinstance(tune.get("turnaround"), int) else None
            ),
            chords=chords,
            tokens=_chart_tokens(chords, num_bars),
        )
        yielded += 1
