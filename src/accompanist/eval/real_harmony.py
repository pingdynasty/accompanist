"""Real harmonic-agreement reference from charted real subsets (DEL5).

The real-pair test subsets (FiloBass/JazzSAMBA/Groove aligned stems) carry no
chord track, so the per-part chord-tone (harmonic) agreement DEL5 compares the
band against cannot be measured on them directly. One real source is charted,
though: FiloBass ships MusicXML transcriptions whose bass part carries both the
notes and the tune's ``<harmony>`` chord symbols, in one score timebase. This
module reads those scores and measures, per track, the fraction of bass onsets
that are chord tones of the chord sounding under them -- the real
harmonic-agreement range the band's bass chord-tone rate is judged against.

Only pitch classes matter to the metric, so the score-quantised bass is the
right source for harmonic agreement (groove and microtiming come from the
fully-aligned MIDI through the real-pair dataset path, not from here). The chord
assignment uses document order: in MusicXML a ``<harmony>`` element precedes the
notes it governs, so the chord in force at a note is the last ``<harmony>`` seen
before it. The chord-tone set is built from the same qualities
:func:`accompanist.eval.theory.chord_pitch_classes` uses for the band's charts,
so the real range and the band's rate are the same metric.

It is pure standard-library XML parsing: no audio, no network, and it never
writes the dataset (FiloBass records its own MIT licence beside its data).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .reference import summarize

__all__ = [
    "FILOBASS_SOURCE",
    "FILOBASS_PART",
    "MUSICXML_SUBDIR",
    "HARMONIC_METRIC",
    "HarmonicAgreement",
    "chord_tones_from_kind",
    "score_bass_chord_tone_rate",
    "filobass_harmonic_agreement",
]

# The charted real source and the part its harmony judges.
FILOBASS_SOURCE = "filobass"
FILOBASS_PART = "bass"
# Where the MusicXML transcriptions sit under the FiloBass root.
MUSICXML_SUBDIR = "musicxml"
# The metric name the agreement is reported under, matching the band's.
HARMONIC_METRIC = "chord_tone_rate"

# Natural pitch class of each diatonic step letter.
_STEP_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Chord-tone semitone offsets per MusicXML chord kind. These match the qualities
# :func:`accompanist.eval.theory.chord_pitch_classes` produces for the band's
# chart labels, so the real range and the band's chord-tone rate are comparable.
_KIND_OFFSETS: dict[str, tuple[int, ...]] = {
    "7": (0, 4, 7, 10),
    "m7": (0, 3, 7, 10),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "m7b5": (0, 3, 6, 10),
    "dim": (0, 3, 6, 9),
    "dim7": (0, 3, 6, 9),
    "mmaj7": (0, 3, 7, 11),
    "aug": (0, 4, 8),
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "m": (0, 3, 7),
}


def chord_tones_from_kind(root_pc: int, kind: str) -> frozenset[int]:
    """Chord-tone pitch classes for a MusicXML root and kind.

    ``kind`` is the kind text as the score writes it (``"m7"``, ``"7b9"``,
    ``"maj7/Eb"`` and so on). A slash bass is dropped (the tones are the chord's),
    and an extended or altered dominant/minor/major reduces to its base
    seventh -- enough to judge whether a bass note is a chord tone. An unknown
    kind falls back to a dominant seventh, the common jazz default.
    """
    base = kind.split("/", 1)[0].strip()
    if base in _KIND_OFFSETS:
        offsets = _KIND_OFFSETS[base]
    elif base.startswith("maj"):
        offsets = (0, 4, 7, 11)
    elif base.startswith(("dim", "°")):
        offsets = (0, 3, 6, 9)
    elif base.startswith("aug") or base.startswith("+"):
        offsets = (0, 4, 8)
    elif base.startswith("m") and not base.startswith("maj"):
        offsets = (0, 3, 7, 10)
    else:
        offsets = (0, 4, 7, 10)
    return frozenset((root_pc + off) % 12 for off in offsets)


def _harmony_tones(harmony: ET.Element) -> frozenset[int] | None:
    """Chord tones for a ``<harmony>`` element, or ``None`` when it has no root."""
    root = harmony.find("root")
    if root is None:
        return None
    step = root.findtext("root-step")
    if not step or step.strip() not in _STEP_PC:
        return None
    alter = int(root.findtext("root-alter") or 0)
    root_pc = (_STEP_PC[step.strip()] + alter) % 12
    kind_el = harmony.find("kind")
    kind = ""
    if kind_el is not None:
        kind = (kind_el.get("text") or kind_el.text or "").strip()
        if kind == "other":
            kind = ""
    return chord_tones_from_kind(root_pc, kind)


def _note_pc(note: ET.Element) -> int | None:
    """Pitch class of a pitched ``<note>``, or ``None`` for a rest or grace note."""
    if note.find("rest") is not None or note.find("grace") is not None:
        return None
    pitch = note.find("pitch")
    if pitch is None:
        return None
    step = pitch.findtext("step")
    if not step or step.strip() not in _STEP_PC:
        return None
    alter = int(pitch.findtext("alter") or 0)
    return (_STEP_PC[step.strip()] + alter) % 12


def score_bass_chord_tone_rate(source: str | Path | ET.Element) -> tuple[int, int]:
    """Count a score's chord-tone and judged bass onsets.

    Walks the first part's measures in document order, tracking the chord in force
    (the last ``<harmony>`` seen), and for each pitched bass note counts it as
    judged when a chord is in force and as a chord tone when its pitch class is a
    chord tone. Returns ``(chord_tones, judged)``; a note before the first chord,
    or whose measure carries no harmony yet, is not judged.
    """
    if isinstance(source, ET.Element):
        root = source
    else:
        text = str(source)
        root = ET.fromstring(text) if ("<" in text and ">" in text) else ET.parse(text).getroot()
    part = root.find("part")
    if part is None:
        return 0, 0
    current: frozenset[int] | None = None
    chord_tones = judged = 0
    for measure in part.findall("measure"):
        for child in measure:
            if child.tag == "harmony":
                tones = _harmony_tones(child)
                if tones is not None:
                    current = tones
            elif child.tag == "note":
                pc = _note_pc(child)
                if pc is None or current is None:
                    continue
                judged += 1
                if pc in current:
                    chord_tones += 1
    return chord_tones, judged


@dataclass(frozen=True)
class HarmonicAgreement:
    """Per-track chord-tone agreement over a charted real subset.

    ``rates`` is one chord-tone rate per track that carried both chords and judged
    bass notes; ``summary`` is :func:`accompanist.eval.reference.summarize` over
    them (``None`` when no track qualified). ``judged_notes`` and ``tracks`` record
    how much real material the range rests on, for the report.
    """

    source: str
    part: str
    rates: list[float]
    tracks: int
    judged_notes: int
    data_dir: str
    summary: dict | None


def _musicxml_dir(data_dir: str | Path) -> Path:
    """Locate the directory of MusicXML scores under a FiloBass root."""
    root = Path(data_dir)
    for candidate in (root / MUSICXML_SUBDIR, root / "filobass" / MUSICXML_SUBDIR, root):
        if candidate.is_dir() and any(candidate.glob("*.xml")):
            return candidate
    raise FileNotFoundError(f"no MusicXML scores (*.xml) found under {root}")


def filobass_harmonic_agreement(
    data_dir: str | Path, *, limit: int | None = None
) -> HarmonicAgreement:
    """Measure FiloBass bass chord-tone agreement from its charted scores.

    Reads the MusicXML transcriptions under ``data_dir`` (the FiloBass root or its
    ``musicxml/`` directory), computes each track's bass chord-tone rate against
    its own chord symbols, and summarises the per-track rates into a reference
    range. ``limit`` stops after that many scores. This touches only the committed
    FiloBass scores, so it runs offline with no audio and no MIDI.
    """
    xml_dir = _musicxml_dir(data_dir)
    rates: list[float] = []
    judged_total = 0
    tracks = 0
    for path in sorted(xml_dir.glob("*.xml")):
        if limit is not None and tracks >= limit:
            break
        tracks += 1
        chord_tones, judged = score_bass_chord_tone_rate(path)
        if judged == 0:
            continue
        judged_total += judged
        rates.append(chord_tones / judged)
    summary = summarize(rates) if rates else None
    return HarmonicAgreement(
        source=FILOBASS_SOURCE,
        part=FILOBASS_PART,
        rates=rates,
        tracks=tracks,
        judged_notes=judged_total,
        data_dir=str(xml_dir),
        summary=summary,
    )
