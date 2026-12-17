"""Loader for the MMA Songs archive charts into the common chart format (DEL1).

The MMA Songs archive is a collection of jazz standards (and a few country and
Latin tunes) written as `MMA <https://www.mellowood.ca/mma/>`_ input files: one
``.mma`` file per tune, each a chord chart laid out bar by bar with sections,
repeats, intros/endings and groove changes. The files carry no audio or MIDI,
only the symbolic changes, so this is a chart loader for M2 (G2/DEL5) alongside
:mod:`accompanist.jht`, not a performance loader.

What an MMA file looks like
---------------------------
MMA mixes directives with chord-data lines::

    // One Note Samba
    Tempo 140
    KeySig Bb
    Groove BossaNova
    1   Dm7
    2   Db7
    17  Dm7   /   Db7
    27  BM7   B6@2.5
    45  Bb6  z!

A **chord-data line** begins with an integer bar number, followed by the chords
for that bar. MMA places chords one per beat starting at beat 1, in order; a
bare ``/`` or ``-`` repeats the previous chord on the next beat, ``name@beat``
pins a chord to an explicit (possibly fractional) beat, and ``z`` / ``z!`` /
``chordz<tracks>`` are MMA's track-mute shortcut (a bar or beat with no sounding
chord). A trailing ``* N`` repeats the bar ``N`` times. Anything in ``{...}`` is
inline solo/riff data and anything in ``[...]`` is a lyric; both are dropped
here, as MMA drops them from the chord line. MMA writes a flat ``&`` as ``b``, so
``D&7`` means ``Db7``; this loader applies the same rewrite to chord labels.

Everything else is a **directive**. This loader reads only the three that
describe the chart's form -- ``Time``/``Timesig`` (beats per bar), ``KeySig``
(home key) and ``Tempo`` -- and the first ``Groove`` for metadata; it ignores
the performance directives (``Volume``, ``Cresc``, ``Harmony``, ``Seq`` and the
rest). Lines inside a ``Begin ... End`` block (solo and riff definitions) are
skipped, and control-flow directives (``Repeat``, ``RepeatEnd``, ``If``,
``Goto``) are treated as no-ops: the chart is the chord-data lines in the order
they are written, one pass through the file, not the fully expanded performance.

Mapping chords onto beats and bars
-----------------------------------
Each chord-data line is one bar. A chord's beat (1-indexed, from its slot or its
``@`` value) maps onto the tokenizer's existing BAR / POSITION / CHORD grid the
same way :mod:`accompanist.jht` does: the grid position is
``round((beat - 1) * steps_per_beat)``, clamped into the bar so an off-meter or
fractional beat stays a valid POSITION id.

MMA's performance-voicing markers on a chord -- a leading ``+``/``-`` (octave
shift), a trailing ``>N`` (inversion), a ``:N`` (barre) and a ``|`` polychord
tail -- are stripped so the CHORD label is the bare harmonic symbol, comparable
with the other chart sources; a slash bass note (``C/E``) is harmonic and kept.
Physical lines joined by a trailing backslash are a single logical line, so a
continued directive (an ``Set ... Riff`` note definition, say) is not mistaken
for chord data. The grid and vocabulary are the
tokenizer's own; nothing is redefined here. The tokenized chart is a flat token
stream, one bar at a time::

    BAR
      POSITION(p) CHORD(label)
      POSITION(p2) CHORD(label2)
    BAR            # a bar with only muted/rest beats: no chord
    ...

Chord labels and model ids
--------------------------
As in :mod:`accompanist.jht`, CHORD labels are the chart symbols used verbatim
(after the ``&`` -> ``b`` rewrite). Build a tokenizer that can encode them with
:func:`chord_tokenizer` over :func:`collect_chord_labels`, both reused from
:mod:`accompanist.jht`::

    songs = list(load_mma_songs(data_dir))
    tk = chord_tokenizer(collect_chord_labels(songs))
    ids = tk.vocab.encode_ids(songs[0].tokens)

The licence (educational/private-research use only; see the module that writes
``LICENSE.txt`` beside the data) is recorded by the download step; this loader
never writes the data.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from accompanist.jht import chord_tokenizer, collect_chord_labels, default_tokenizer
from accompanist.tokenizer import Token, TokenizerConfig, TokenType

__all__ = [
    "MMA_SONGS_GLOB",
    "MmaChord",
    "MmaSong",
    "chord_tokenizer",
    "collect_chord_labels",
    "default_tokenizer",
    "find_mma_songs_root",
    "load_mma_songs",
]

MMA_SONGS_GLOB = "*.mma"

_COMMENT = re.compile(r"//.*$")
_SOLO = re.compile(r"\{[^{}]*\}")
_LYRIC = re.compile(r"\[[^\[\]]*\]")
# Performance-voicing tail on a chord: an inversion (``>N``) or barre (``:N``).
_VOICING_TAIL = re.compile(r"[>:].*$")

# Directives whose first token names a Begin/End block or control flow we skip.
_BEGIN = "BEGIN"
_END = "END"

_TIME_WORDS = {"COMMON": 4, "CUT": 2}


def find_mma_songs_root(data_dir: str | Path) -> Path:
    """Locate the directory holding the ``.mma`` song files.

    Accepts the directory of ``.mma`` files directly, a parent holding them in an
    ``mma_songs/`` subdirectory (the layout the download step unpacks into
    ``$DATA_DIR/mma_songs``), or a parent holding a single versioned
    ``mma-songs-*`` subdirectory (the archive's own top-level folder).
    """
    root = Path(data_dir)
    candidates = [root, root / "mma_songs"]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob(MMA_SONGS_GLOB)):
            return candidate
    for candidate in candidates:
        if candidate.is_dir():
            versioned = sorted(d for d in candidate.glob("mma-songs-*") if d.is_dir())
            for d in versioned:
                if any(d.glob(MMA_SONGS_GLOB)):
                    return d
    raise FileNotFoundError(f"no {MMA_SONGS_GLOB} files found under {root}")


@dataclass(frozen=True)
class MmaChord:
    """One chord onset placed on the bar/beat grid.

    ``label`` is the MMA chord symbol (``&`` rewritten to ``b``). ``beat`` is the
    1-indexed source beat (fractional when pinned with ``@``). ``bar`` is the
    0-indexed bar in the token stream and ``position`` the grid tick within that
    bar.
    """

    label: str
    beat: float
    bar: int
    position: int


@dataclass(frozen=True)
class MmaSong:
    """One MMA Songs tune as a chord chart in the common format.

    ``title`` is the tune name (the first ``//`` comment line, else the file
    stem) and ``source_file`` the ``.mma`` file name. ``key`` is the home key
    from ``KeySig`` (``""`` when absent), ``meter`` the time signature as
    ``"num/den"`` and ``tempo`` the first ``Tempo`` (``None`` when absent).
    ``groove`` is the first ``Groove`` named. ``num_bars`` is the number of bars,
    ``chords`` the chord onsets in bar/beat order and ``tokens`` the tokenized
    chart on the shared grid (BAR / POSITION / CHORD).
    """

    title: str
    source_file: str
    key: str
    meter: str
    tempo: int | None
    groove: str
    num_bars: int
    chords: list[MmaChord]
    tokens: list[Token]


def _position(beat: float, config: TokenizerConfig) -> int:
    """Grid tick within the bar for a 1-indexed beat, clamped into the bar."""
    pos = round((beat - 1) * config.steps_per_beat)
    return max(0, min(pos, config.steps_per_bar - 1))


def _beats_per_bar(tokens: list[str]) -> int | None:
    """Beats per bar from a ``Time``/``Timesig`` directive's arguments."""
    if not tokens:
        return None
    first = tokens[0].upper()
    if first in _TIME_WORDS:
        return _TIME_WORDS[first]
    if "/" in first:
        num = first.split("/", 1)[0]
        return int(num) if num.isdigit() else None
    if first.isdigit():
        return int(first)
    return None


def _tempo(tokens: list[str]) -> int | None:
    if not tokens:
        return None
    try:
        return int(round(float(tokens[0])))
    except ValueError:
        return None


def _title_from_text(text: str, fallback: str) -> str:
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("//"):
            title = stripped.lstrip("/").strip()
            if title:
                return title
            continue
        break
    return fallback


def _bar_chords(chord_tokens: list[str], bar: int, config: TokenizerConfig) -> list[MmaChord]:
    """Resolve a bar's chord tokens to placed :class:`MmaChord` onsets."""
    chords: list[MmaChord] = []
    prev_label: str | None = None
    beat_slot = 1
    for tok in chord_tokens:
        if "@" in tok:
            name, _, raw_beat = tok.partition("@")
            try:
                beat = float(raw_beat)
            except ValueError:
                continue
        else:
            name = tok
            beat = float(beat_slot)
            beat_slot += 1

        label = _resolve_label(name, prev_label)
        if label is None:
            continue
        chords.append(
            MmaChord(label=label, beat=beat, bar=bar, position=_position(beat, config))
        )
        prev_label = label
    return chords


def _resolve_label(name: str, prev_label: str | None) -> str | None:
    """Chord label for a single token, or ``None`` for a rest/mute.

    ``/`` and ``-`` repeat the previous chord; a ``z`` mute keeps the chord part
    before the ``z`` (a bare ``z``/``z!`` is a rest). MMA voicing markers are
    stripped to the bare harmonic symbol: a leading ``+``/``-`` (octave), a
    trailing ``>N`` (inversion) or ``:N`` (barre), and a ``|`` polychord tail. A
    slash bass note (``C/E``) is harmonic and kept. ``&`` becomes ``b``.
    """
    if name in ("/", "-"):
        return prev_label
    if name.startswith("$"):  # an MMA macro reference, never a chord
        return None
    if "z" in name:
        name = name.split("z", 1)[0]
        if not name:  # bare ``z`` / ``z!``: a muted (rest) beat
            return None
    if name in ("/", "-"):  # e.g. ``/z<tracks>``: repeat, then mute some tracks
        return prev_label
    name = name.split("|", 1)[0]  # polychord: keep the primary chord
    while name[:1] in ("+", "-"):  # octave adjustment
        name = name[1:]
    name = _VOICING_TAIL.sub("", name)  # inversion / barre
    if not name:
        return None
    return name.replace("&", "b")


def _logical_lines(text: str) -> Iterator[str]:
    """Yield logical lines, joining physical lines continued with a trailing backslash."""
    buffer = ""
    for raw in text.splitlines():
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        yield buffer + raw
        buffer = ""
    if buffer:
        yield buffer


def _parse_song(
    text: str, fallback_title: str, source_file: str, config: TokenizerConfig
) -> MmaSong:
    key = ""
    meter = ""
    tempo: int | None = None
    groove = ""
    bars: list[list[MmaChord]] = []
    begin_depth = 0

    for raw in _logical_lines(text):
        line = _COMMENT.sub("", raw).strip()
        if not line:
            continue
        tokens = line.split()
        head = tokens[0].upper()

        if head == _BEGIN:
            begin_depth += 1
            continue
        if head == _END:
            begin_depth = max(0, begin_depth - 1)
            continue
        if begin_depth:
            continue

        if tokens[0].isdigit():
            rest = tokens[1:]
            count = 1
            if len(rest) >= 2 and rest[-2] == "*":
                try:
                    count = max(1, int(rest[-1]))
                except ValueError:
                    count = 1
                rest = rest[:-2]
            chord_line = " ".join(rest)
            chord_line = _SOLO.sub(" ", chord_line)
            chord_line = _LYRIC.sub(" ", chord_line)
            chord_tokens = chord_line.split()
            if not chord_tokens:
                continue
            for _ in range(count):
                bars.append(_bar_chords(chord_tokens, len(bars), config))
            continue

        if head in ("TIME", "TIMESIG"):
            bpb = _beats_per_bar(tokens[1:])
            if bpb and not meter:
                meter = f"{bpb}/4"
        elif head == "KEYSIG" and not key and len(tokens) > 1:
            key = " ".join(tokens[1:]).replace("&", "b")
        elif head == "TEMPO" and tempo is None:
            tempo = _tempo(tokens[1:])
        elif head == "GROOVE" and not groove and len(tokens) > 1:
            groove = tokens[1]

    tokens_stream = _chart_tokens(bars)
    return MmaSong(
        title=_title_from_text(text, fallback_title),
        source_file=source_file,
        key=key,
        meter=meter or "4/4",
        tempo=tempo,
        groove=groove,
        num_bars=len(bars),
        chords=[chord for bar in bars for chord in bar],
        tokens=tokens_stream,
    )


def _chart_tokens(bars: list[list[MmaChord]]) -> list[Token]:
    """Flatten the chart to a BAR / POSITION / CHORD stream, one bar at a time."""
    tokens: list[Token] = []
    for bar_chords in bars:
        tokens.append(Token(TokenType.BAR))
        for chord in sorted(bar_chords, key=lambda c: c.position):
            tokens.append(Token(TokenType.POSITION, chord.position))
            tokens.append(Token(TokenType.CHORD, chord.label))
    return tokens


def load_mma_songs(
    data_dir: str | Path,
    *,
    config: TokenizerConfig | None = None,
    titles: Iterable[str] | None = None,
    limit: int | None = None,
) -> Iterator[MmaSong]:
    """Yield :class:`MmaSong` records from the unpacked MMA Songs archive.

    ``data_dir`` is the dataset root (see :func:`find_mma_songs_root`).
    ``config`` supplies the bar/beat grid and defaults to a plain
    :class:`TokenizerConfig`. ``titles`` keeps only tunes whose title is in the
    given set; ``limit`` stops after that many tunes. Files are read in sorted
    file-name order so the stream is stable.
    """
    root = find_mma_songs_root(data_dir)
    config = config or TokenizerConfig()
    title_filter = set(titles) if titles is not None else None

    yielded = 0
    for path in sorted(root.glob(MMA_SONGS_GLOB)):
        if limit is not None and yielded >= limit:
            return
        text = path.read_text(encoding="utf-8", errors="replace")
        song = _parse_song(text, path.stem, path.name, config)
        if title_filter is not None and song.title not in title_filter:
            continue
        yield song
        yielded += 1
