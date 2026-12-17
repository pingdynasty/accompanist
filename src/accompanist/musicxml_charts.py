"""Read chord charts from MusicXML lead sheets and transcriptions (offline).

MusicXML scores carry their harmony as ``<harmony>`` elements: a chord root
(step plus chromatic alteration) and a kind (``maj7``, ``m7``, ``7b9`` and so
on). This module turns those into a plain per-measure chord progression, reads
the score's first tempo and key signature, and offers a heuristic to recover the
repeating form length of a performance whose chorus is played several times.

It is pure XML parsing with the standard library: no audio, no network, no
dataset. A caller points it at a score and gets a :class:`ParsedScore`; the
chord content is the score's own annotation, transposition and form are left to
the caller. Datasets keep their own licences beside their data, and this module
never writes anything.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ChordSymbol",
    "ParsedScore",
    "parse_musicxml",
    "parse_musicxml_text",
    "detect_period",
    "key_name_from_fifths",
]

# Natural pitch class of each diatonic step letter.
_STEP_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Major-key tonic name for each key-signature fifths count, flats and sharps.
_FIFTHS_MAJOR: dict[int, str] = {
    -7: "Cb",
    -6: "Gb",
    -5: "Db",
    -4: "Ab",
    -3: "Eb",
    -2: "Bb",
    -1: "F",
    0: "C",
    1: "G",
    2: "D",
    3: "A",
    4: "E",
    5: "B",
    6: "F#",
    7: "C#",
}
# Relative-minor tonic name for each key-signature fifths count.
_FIFTHS_MINOR: dict[int, str] = {
    -7: "Ab",
    -6: "Eb",
    -5: "Bb",
    -4: "F",
    -3: "C",
    -2: "G",
    -1: "D",
    0: "A",
    1: "E",
    2: "B",
    3: "F#",
    4: "C#",
    5: "G#",
    6: "D#",
    7: "A#",
}


@dataclass(frozen=True)
class ChordSymbol:
    """One chord: pitch-class root (0-11), a kind string and a spelled symbol.

    ``root_pc`` is the chromatic pitch class for transposition maths; ``kind`` is
    the MusicXML chord kind as written (for example ``"m7"`` or ``"7b9"``), empty
    when the score gives none; ``symbol`` is the human chord name spelled from the
    score's own root step and alteration (for example ``"Db7b9"``).
    """

    root_pc: int
    kind: str
    symbol: str


def _spell_root(step: str, alter: int) -> str:
    if alter > 0:
        return step + "#" * alter
    if alter < 0:
        return step + "b" * (-alter)
    return step


def _chord_from_harmony(harmony: ET.Element) -> ChordSymbol | None:
    root = harmony.find("root")
    if root is None:
        return None
    step = root.findtext("root-step")
    if not step or step not in _STEP_PC:
        return None
    alter = int(root.findtext("root-alter") or 0)
    pc = (_STEP_PC[step] + alter) % 12
    kind_el = harmony.find("kind")
    kind = ""
    if kind_el is not None:
        kind = (kind_el.get("text") or kind_el.text or "").strip()
        if kind == "other":
            kind = ""
    return ChordSymbol(pc, kind, _spell_root(step, alter) + kind)


@dataclass(frozen=True)
class ParsedScore:
    """A MusicXML score's harmony, tempo and key.

    ``measures`` is one list of :class:`ChordSymbol` per measure of the first
    part, in document order (empty when a measure carries no harmony). ``tempo``
    is the first tempo marking in beats per minute, ``None`` when absent;
    ``key_fifths`` and ``key_mode`` are the first key signature, and ``key_name``
    its tonic name (minor keys named from the relative-minor table), ``None`` when
    absent. ``title`` is the movement title when present.
    """

    title: str | None
    tempo: float | None
    key_fifths: int | None
    key_mode: str | None
    key_name: str | None
    measures: list[list[ChordSymbol]]

    @property
    def n_measures(self) -> int:
        return len(self.measures)

    def chords_per_measure(self) -> list[list[ChordSymbol]]:
        return self.measures


def key_name_from_fifths(fifths: int | None, mode: str | None) -> str | None:
    """Tonic name for a key signature, or ``None`` when the fifths are unknown."""
    if fifths is None:
        return None
    if mode == "minor":
        return _FIFTHS_MINOR.get(fifths)
    return _FIFTHS_MAJOR.get(fifths)


def _first_tempo(part: ET.Element) -> float | None:
    for sound in part.iter("sound"):
        tempo = sound.get("tempo")
        if tempo:
            return round(float(tempo), 3)
    return None


def _first_key(part: ET.Element) -> tuple[int | None, str | None]:
    for key in part.iter("key"):
        fifths = key.findtext("fifths")
        if fifths is not None:
            return int(fifths), key.findtext("mode")
    return None, None


def _root_element(source: str | Path) -> ET.Element:
    text = str(source)
    if "<" in text and ">" in text:
        return ET.fromstring(text)
    return ET.parse(str(source)).getroot()


def _parse_root(root: ET.Element) -> ParsedScore:
    part = root.find("part")
    if part is None:
        return ParsedScore(None, None, None, None, None, [])
    title = root.findtext("movement-title") or root.findtext("work/work-title")
    measures: list[list[ChordSymbol]] = []
    for measure in part.findall("measure"):
        chords: list[ChordSymbol] = []
        for child in measure:
            if child.tag == "harmony":
                chord = _chord_from_harmony(child)
                if chord is not None:
                    chords.append(chord)
        measures.append(chords)
    fifths, mode = _first_key(part)
    return ParsedScore(
        title=title,
        tempo=_first_tempo(part),
        key_fifths=fifths,
        key_mode=mode,
        key_name=key_name_from_fifths(fifths, mode),
        measures=measures,
    )


def parse_musicxml_text(text: str) -> ParsedScore:
    """Parse a MusicXML document held in a string."""
    return _parse_root(ET.fromstring(text))


def parse_musicxml(source: str | Path) -> ParsedScore:
    """Parse a MusicXML file by path, or a document passed as a string."""
    return _parse_root(_root_element(source))


def detect_period(
    measures: list[list[ChordSymbol]], *, tolerance: float = 0.02
) -> tuple[int | None, float]:
    """Estimate the repeating form length (bars per chorus) of a progression.

    The harmony-bearing measures are reduced to one ``(root_pc, kind)`` tuple per
    chord and compared against themselves shifted by each candidate period. The
    score of a period is the fraction of positions that match the position one
    period earlier. The smallest period whose score is within ``tolerance`` of the
    best score is returned (so an exact double does not hide the fundamental),
    with its score as a confidence. ``(None, 0.0)`` when there are too few
    harmony-bearing measures to judge.
    """
    seq = [tuple((c.root_pc, c.kind) for c in m) for m in measures if m]
    n = len(seq)
    if n < 4:
        return None, 0.0
    scores: dict[int, float] = {}
    for period in range(1, n // 2 + 1):
        matches = sum(1 for i in range(period, n) if seq[i] == seq[i - period])
        scores[period] = matches / (n - period)
    best = max(scores.values())
    for period in sorted(scores):
        if scores[period] >= best - tolerance:
            return period, round(scores[period], 4)
    return None, 0.0
