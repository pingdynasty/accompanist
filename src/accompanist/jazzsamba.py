"""Loader for the JazzSAMBA dataset into the common token format (DEL1).

JazzSAMBA is a multitrack dataset of studio recordings of jazz standards. The
pipeline is symbolic only, so this loader reads the automatic-transcription (AMT)
MIDI stems and never touches the audio. Each AMT stem is one close-mic
instrument line (``bass``, ``trumpet``, ``saxophone_alto`` or
``saxophone_tenor``) of one take, stored as ``<instrument>.transcribed.derived.mid``
under ``<protocol>/songs/<basename>/{preferred,alternate}/``. The ground-truth
piano and drum MIDI and the ``extras/`` folder are not AMT stems and are left
unread.

A track here is one AMT stem: the loader yields one :class:`JazzSambaTrack` per
stem, tokenized onto the shared grid. Per-stem metadata (title, genre, tempo,
time signature and the swing flag) comes from the catalog ``songs.csv``, keyed on
the song directory basename; the catalog's notated tempo agrees with the stem's
MIDI tempo, and the catalog also carries the title, genre and swing flag the MIDI
lacks. Any catalog field is optional: a stem still loads with its tokenized
sequence when its catalog row or a field is missing.

The grid (steps per beat, beats per bar) is the tokenizer's and is not redefined
here. AMT over-transcription occasionally stacks more simultaneous notes on a
single melodic stem than the tokenizer's voice budget holds; those surplus
overlaps are dropped deterministically (see :func:`_fit_polyphony`) so every stem
yields a valid stream, matching how the tokenizer's own greedy voice packing
would place them. The dataset records its CC BY-NC-SA 4.0 licence beside the data
(``LICENSE``/``LICENSE.txt``); the download script writes that licence and this
loader never writes the data.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from accompanist.tokenizer import Note, Token, Tokenizer, TokenizerConfig

__all__ = [
    "AMT_SUFFIX",
    "PROTOCOLS",
    "QUALITIES",
    "JazzSambaTrack",
    "default_tokenizer",
    "find_jazzsamba_root",
    "load_jazzsamba",
]

# AMT stems carry this compound suffix; ``.derived.`` marks a derived file and
# ``.transcribed.`` an automatic transcription. Globbing it reaches only the AMT
# MIDI, never the ground-truth piano/drum MIDI or the audio stems.
AMT_SUFFIX = ".transcribed.derived.mid"

# Recording protocols, each a top-level directory; a song uses exactly one.
PROTOCOLS = ("async", "sync")

# Take quality folders that are takes. ``extras/`` holds unplanned saxophone and
# superseded media and is not a take, so it is never read.
QUALITIES = ("preferred", "alternate")

_CATALOG = "songs.csv"
_BASENAME_COLUMN = "song_subdir_basename"


def default_tokenizer() -> Tokenizer:
    """A tokenizer on the default grid, as used for a melodic AMT stem."""
    return Tokenizer(TokenizerConfig())


@dataclass(frozen=True)
class JazzSambaTrack:
    """One JazzSAMBA AMT stem in the common token format.

    ``song_id`` is the catalog key (``None`` when the stem's song is absent from
    the catalog) and ``title`` the standard's title (``""`` when unknown).
    ``instrument`` is the stem instrument (for example ``"bass"`` or
    ``"saxophone_tenor"``). ``protocol`` is ``"async"`` or ``"sync"`` and
    ``quality`` is ``"preferred"`` or ``"alternate"``. ``genre`` is the catalog
    genre (``""`` when unknown), ``tempo`` the notated tempo in beats per minute
    (``None`` when the catalog gives none), ``time_signature`` the catalog
    signature (for example ``"4/4"``, ``""`` when absent) and ``is_swung`` the
    catalog swing flag (``False`` when unknown). ``notes`` are the stem notes in
    beats and ``tokens`` is the tokenized sequence on the shared grid; map it to
    model ids with ``tokenizer.vocab.encode_ids``.
    """

    song_id: int | None
    title: str
    instrument: str
    protocol: str
    quality: str
    genre: str
    tempo: float | None
    time_signature: str
    is_swung: bool
    midi_path: Path
    notes: list[Note]
    tokens: list[Token]


def find_jazzsamba_root(data_dir: str | Path) -> Path:
    """Locate the JazzSAMBA root (the directory holding ``songs.csv``).

    Accepts either that directory directly or a parent holding it one level down
    in ``jazzsamba/`` (the layout the download script unpacks into
    ``$DATA_DIR/jazzsamba``).
    """
    root = Path(data_dir)
    for candidate in (root, root / "jazzsamba"):
        if (candidate / _CATALOG).is_file():
            return candidate
    raise FileNotFoundError(f"no {_CATALOG} found under {root}")


def _read_catalog(root: Path) -> dict[str, dict[str, str]]:
    """Map each song directory basename to its catalog row."""
    catalog: dict[str, dict[str, str]] = {}
    with open(root / _CATALOG, newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row.get(_BASENAME_COLUMN) or "").strip()
            if key:
                catalog.setdefault(key, row)
    return catalog


def _instrument_of(path: Path) -> str:
    """The instrument name an AMT stem filename encodes before its suffix."""
    name = path.name
    if name.endswith(AMT_SUFFIX):
        return name[: -len(AMT_SUFFIX)]
    return path.stem


def _song_id(row: dict[str, str]) -> int | None:
    raw = (row.get("song_id") or "").strip()
    try:
        return int(raw) if raw else None
    except ValueError:
        return None


def _tempo_bpm(row: dict[str, str]) -> float | None:
    raw = (row.get("bpm") or "").strip()
    try:
        return float(raw) if raw else None
    except ValueError:
        return None


def _is_swung(row: dict[str, str]) -> bool:
    return (row.get("is_swung") or "").strip().lower() == "true"


def _clamp_pitches(notes: list[Note], config: TokenizerConfig) -> list[Note]:
    """Clamp any note pitch into the tokenizer range so encoding never fails."""
    clamped: list[Note] = []
    for n in notes:
        pitch = max(config.min_pitch, min(config.max_pitch, n.pitch))
        if pitch == n.pitch:
            clamped.append(n)
        else:
            clamped.append(Note(pitch, n.velocity, n.start, n.end, n.voice))
    return clamped


def _fit_polyphony(notes: list[Note], num_voices: int) -> list[Note]:
    """Drop notes whose onset finds every voice still busy.

    AMT transcription of a melodic stem sometimes leaves more notes sounding at
    once than the tokenizer's ``num_voices`` budget. This packs notes greedily by
    the tokenizer's own rule, onset then pitch, assigning each to the first free
    voice and dropping it when none is free, so what remains fits the budget and
    the tokenizer's voice assignment then succeeds unchanged.
    """
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    voice_free_at = [float("-inf")] * num_voices
    kept: list[Note] = []
    for n in ordered:
        for v in range(num_voices):
            if n.start >= voice_free_at[v] - 1e-9:
                voice_free_at[v] = n.end
                kept.append(n)
                break
    return kept


def load_jazzsamba(
    data_dir: str | Path,
    *,
    tokenizer: Tokenizer | None = None,
    instruments: Iterable[str] | None = None,
    protocols: Iterable[str] | None = None,
    limit: int | None = None,
) -> Iterator[JazzSambaTrack]:
    """Yield :class:`JazzSambaTrack` records from the unpacked dataset.

    ``data_dir`` is the dataset root (see :func:`find_jazzsamba_root`).
    ``tokenizer`` defaults to :func:`default_tokenizer`. ``instruments`` keeps only
    stems whose instrument is in the given set; ``protocols`` restricts the
    recording protocols read (defaults to both); ``limit`` stops after that many
    stems. Stems are yielded by protocol, then song basename, then take quality,
    then instrument filename, each in ascending order. A protocol directory that
    is absent is skipped.
    """
    root = find_jazzsamba_root(data_dir)
    tk = tokenizer or default_tokenizer()
    catalog = _read_catalog(root)
    instrument_filter = set(instruments) if instruments is not None else None
    protocol_order = tuple(protocols) if protocols is not None else PROTOCOLS

    yielded = 0
    for protocol in protocol_order:
        songs_dir = root / protocol / "songs"
        if not songs_dir.is_dir():
            continue
        for song_dir in sorted(p for p in songs_dir.iterdir() if p.is_dir()):
            row = catalog.get(song_dir.name, {})
            for quality in QUALITIES:
                take_dir = song_dir / quality
                if not take_dir.is_dir():
                    continue
                for midi_path in sorted(take_dir.glob("*" + AMT_SUFFIX)):
                    if limit is not None and yielded >= limit:
                        return
                    instrument = _instrument_of(midi_path)
                    if instrument_filter is not None and instrument not in instrument_filter:
                        continue
                    notes = _fit_polyphony(
                        _clamp_pitches(tk.read_midi(midi_path), tk.config),
                        tk.config.num_voices,
                    )
                    tokens = tk.encode(notes) if notes else []
                    yield JazzSambaTrack(
                        song_id=_song_id(row),
                        title=(row.get("title") or "").strip(),
                        instrument=instrument,
                        protocol=protocol,
                        quality=quality,
                        genre=(row.get("genre") or "").strip(),
                        tempo=_tempo_bpm(row),
                        time_signature=(row.get("time_signature") or "").strip(),
                        is_swung=_is_swung(row),
                        midi_path=midi_path,
                        notes=notes,
                        tokens=tokens,
                    )
                    yielded += 1
