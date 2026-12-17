"""Couple a synthetic duet bass to the performer's local activity.

The synthetic M1 duet pairs render the bass from the chord chart alone, so the
bass is conditionally independent of the performer: it walks the same way
whatever the soloist does. A model trained on that data never sees a bass that
reacts to a soloist, which is why the trained accompanist's committed (greedy)
bass does not change within a bar when the performer's playing changes (see the
DEL4 responsiveness diagnosis).

This module post-processes a rendered walking bass so it carries a genuine,
local dependence on the performer, following one general rule drawn from how a
rhythm-section player interacts with a soloist:

* **Where the soloist is busy, the bass leaves space.** On the weak beats of a
  busy region the bass drops its onset and sustains the previous note, thinning
  the walk to a half-note feel so it stays out of the soloist's way.
* **Where the soloist lays out, the bass fills more actively.** In a sparse
  region the bass adds an off-beat onset between its walking notes, becoming
  busier to carry the energy while the soloist rests.
* **Otherwise the bass walks as rendered.**

The rule is derived only from the performer part (its note onsets), is the same
for every pair, and is not tuned to any evaluation stimulus. It keeps the bass
harmonically valid: thinning only removes weak-beat onsets and holds the strong
downbeat chord tones MMA already chose, and filling repeats a pitch the bass
already plays, so every pitch stays a chord tone within the original range.

Local activity is measured as the performer's onsets per beat over a short causal
window (the current beat and the one before), reflecting the brief memory a
player reacts over. "Busy" and "sparse" are fixed onset-rate thresholds on that
window -- musically, running eighth-notes versus mostly resting -- so the mapping
from recent performer density to bass activity is consistent across every pair
and a model can learn it.

The same recent-density signal drives the rest of the M2 band
(:func:`couple_band_to_performer`), each part by its own role: the comping piano
lays out where the soloist is busy and fills the space where the soloist rests,
and the drums simplify under a busy soloist by dropping their off-beat
ornaments and keeping the on-beat pulse. Every rule is derived only from the
performer's onsets, is the same for every pair, and leaves pitches and range
untouched -- it only drops or repeats events the band already played -- so the
coupling is a label the model can learn, not a per-stimulus tweak.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .tokenizer import Note

__all__ = [
    "CouplingParams",
    "performer_onset_rate",
    "couple_bass_to_performer",
    "couple_piano_to_performer",
    "couple_drums_to_performer",
    "couple_band_to_performer",
    "coupling_stats",
    "band_coupling_stats",
]


@dataclass(frozen=True)
class CouplingParams:
    """Parameters of the performer-to-bass coupling rule.

    ``window_beats`` is the causal window (in beats, including the current beat)
    over which the performer's onset rate is measured. ``busy_rate`` and
    ``sparse_rate`` are the onset-per-beat thresholds that make a beat's region
    busy or sparse; a rate at or above ``busy_rate`` is busy, at or below
    ``sparse_rate`` is sparse, and anything between is medium. ``fill_velocity``
    is the velocity of an added fill onset.
    """

    window_beats: int = 2
    busy_rate: float = 1.5
    sparse_rate: float = 0.5
    fill_velocity: int = 72


def _beat_of(start: float) -> int:
    return int(math.floor(start + 1e-9))


def performer_onset_rate(
    performer: Sequence[Note], num_beats: int, params: CouplingParams
) -> list[float]:
    """Performer onsets per beat over a causal window, one value per beat.

    ``result[b]`` is the number of performer note onsets whose beat falls in the
    window ``[b - window_beats + 1, b]`` divided by the number of beats actually
    in that window (so early beats, with a shorter window, are not understated).
    """
    counts = [0] * max(num_beats, 0)
    for note in performer:
        b = _beat_of(note.start)
        if 0 <= b < num_beats:
            counts[b] += 1
    window = max(1, params.window_beats)
    rates: list[float] = []
    for b in range(num_beats):
        lo = max(0, b - window + 1)
        span = b - lo + 1
        rates.append(sum(counts[lo : b + 1]) / span)
    return rates


def _region(rate: float, params: CouplingParams) -> str:
    if rate >= params.busy_rate:
        return "busy"
    if rate <= params.sparse_rate:
        return "sparse"
    return "medium"


def couple_bass_to_performer(
    performer: Sequence[Note],
    bass: Sequence[Note],
    params: CouplingParams | None = None,
) -> list[Note]:
    """Return a bass that reacts to the performer's local onset density.

    The performer and bass are note lists in beats. The bass is assumed to be a
    roughly one-onset-per-beat walking line (as MMA renders it); the returned
    line thins where the performer is busy and fills where the performer is
    sparse, per the module rule, leaving pitches and range untouched.
    """
    params = params or CouplingParams()
    bass_sorted = sorted(bass, key=lambda n: (n.start, n.pitch))
    if not bass_sorted:
        return []

    perf_end = max((n.end for n in performer), default=0.0)
    bass_end = max(n.end for n in bass_sorted)
    num_beats = max(_beat_of(bass_sorted[-1].start), _beat_of(perf_end), 0) + 1
    num_beats = max(num_beats, math.ceil(max(perf_end, bass_end)))
    rates = performer_onset_rate(performer, num_beats, params)

    def region_at(start: float) -> str:
        b = _beat_of(start)
        if 0 <= b < len(rates):
            return _region(rates[b], params)
        return "medium"

    out: list[Note] = []
    for i, note in enumerate(bass_sorted):
        beat = _beat_of(note.start)
        region = region_at(note.start)
        is_weak_beat = (beat % 4) % 2 == 1
        if region == "busy" and is_weak_beat and out:
            prev = out[-1]
            out[-1] = Note(
                prev.pitch, prev.velocity, prev.start, max(prev.end, note.end), prev.voice
            )
            continue
        out.append(note)
        if region == "sparse":
            next_start = (
                bass_sorted[i + 1].start if i + 1 < len(bass_sorted) else note.end
            )
            mid = (note.start + next_start) / 2.0
            if mid - note.start > 1e-6 and next_start - mid > 1e-6:
                vel = max(1, min(127, params.fill_velocity))
                out.append(Note(note.pitch, vel, mid, next_start, note.voice))
    out.sort(key=lambda n: (n.start, n.pitch))
    return out


def coupling_stats(
    performer: Sequence[Note],
    original_bass: Sequence[Note],
    coupled_bass: Sequence[Note],
    params: CouplingParams | None = None,
) -> dict:
    """Summarise how the coupling changed the bass, split by performer region.

    Returns per-region bass-onset counts for the original and coupled bass and
    the number of beats in each region, so a caller can show that the coupled
    bass is busier in sparse regions and sparser in busy regions than the
    original. Used by the dataset-level coupling check.
    """
    params = params or CouplingParams()
    perf_end = max((n.end for n in performer), default=0.0)
    orig_end = max((n.end for n in original_bass), default=0.0)
    coup_end = max((n.end for n in coupled_bass), default=0.0)
    num_beats = max(_beat_of(max(perf_end, orig_end, coup_end)), 0) + 1
    rates = performer_onset_rate(performer, num_beats, params)

    beats = {"busy": 0, "sparse": 0, "medium": 0}
    for r in rates:
        beats[_region(r, params)] += 1

    def onset_by_region(notes: Sequence[Note]) -> dict[str, int]:
        tally = {"busy": 0, "sparse": 0, "medium": 0}
        for n in notes:
            b = _beat_of(n.start)
            rate = rates[b] if 0 <= b < len(rates) else 0.0
            tally[_region(rate, params)] += 1
        return tally

    orig = onset_by_region(original_bass)
    coup = onset_by_region(coupled_bass)

    def per_beat(onsets: dict[str, int]) -> dict[str, float]:
        return {
            region: (onsets[region] / beats[region]) if beats[region] else 0.0
            for region in beats
        }

    return {
        "beats_by_region": beats,
        "original_onsets_by_region": orig,
        "coupled_onsets_by_region": coup,
        "original_onsets_per_beat": per_beat(orig),
        "coupled_onsets_per_beat": per_beat(coup),
    }


# ---------------------------------------------------------------------------
# M2 band coupling: the same recent-density signal, each part by its own role.
# ---------------------------------------------------------------------------

# Part names coupled by their own rule; any other part (for example a second
# melodic voice) is passed through unchanged by :func:`couple_band_to_performer`.
BASS_PART = "bass"
PIANO_PART = "piano"
DRUMS_PART = "drums"


def _num_beats(performer: Sequence[Note], part: Sequence[Note]) -> int:
    perf_end = max((n.end for n in performer), default=0.0)
    part_end = max((n.end for n in part), default=0.0)
    return max(_beat_of(max(perf_end, part_end)), 0) + 1


def _region_at(rates: Sequence[str], start: float) -> str:
    b = _beat_of(start)
    if 0 <= b < len(rates):
        return rates[b]
    return "medium"


def _chord_events(notes: Sequence[Note]) -> list[tuple[float, list[Note]]]:
    """Group notes that share an onset into chord events, ordered by onset."""
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    events: list[tuple[float, list[Note]]] = []
    for n in ordered:
        if events and abs(n.start - events[-1][0]) < 1e-9:
            events[-1][1].append(n)
        else:
            events.append((n.start, [n]))
    return events


def couple_piano_to_performer(
    performer: Sequence[Note],
    piano: Sequence[Note],
    params: CouplingParams | None = None,
) -> list[Note]:
    """Return a comping piano that lays out when busy and fills when sparse.

    The piano is treated as a sequence of chord events (notes sharing an onset).
    Where the performer is busy the whole chord event is dropped (the piano lays
    out of the soloist's way); where the performer lays out a copy of the chord
    is added at the midpoint to the next event (the piano fills the space);
    otherwise the chord stands. Filled chords repeat pitches the piano already
    played, so harmony and range are untouched.
    """
    params = params or CouplingParams()
    if not piano:
        return []
    events = _chord_events(piano)
    rates = [
        _region(r, params)
        for r in performer_onset_rate(performer, _num_beats(performer, piano), params)
    ]
    out: list[Note] = []
    for i, (start, chord) in enumerate(events):
        region = _region_at(rates, start)
        if region == "busy":
            continue
        out.extend(chord)
        if region == "sparse":
            next_start = (
                events[i + 1][0]
                if i + 1 < len(events)
                else max(n.end for n in chord)
            )
            mid = (start + next_start) / 2.0
            if mid - start > 1e-6 and next_start - mid > 1e-6:
                vel = max(1, min(127, params.fill_velocity))
                for n in chord:
                    end = min(next_start, mid + (n.end - n.start))
                    if end > mid:
                        out.append(Note(n.pitch, vel, mid, end, n.voice))
    out.sort(key=lambda n: (n.start, n.pitch))
    return out


def couple_drums_to_performer(
    performer: Sequence[Note],
    drums: Sequence[Note],
    params: CouplingParams | None = None,
) -> list[Note]:
    """Return drums that simplify under a busy soloist.

    Where the performer is busy, the drums drop their off-beat onsets (the ride
    and hat ornaments) and keep only the hits that land on a beat, thinning to
    the core pulse so they stay out of the soloist's way; elsewhere the drums are
    left as played. Pitches (General-MIDI percussion numbers) are never changed.
    """
    params = params or CouplingParams()
    if not drums:
        return []
    rates = [
        _region(r, params)
        for r in performer_onset_rate(performer, _num_beats(performer, drums), params)
    ]
    out: list[Note] = []
    for n in sorted(drums, key=lambda n: (n.start, n.pitch)):
        on_beat = abs(n.start - round(n.start)) < 1e-9
        if _region_at(rates, n.start) == "busy" and not on_beat:
            continue
        out.append(n)
    return out


def couple_band_to_performer(
    performer: Sequence[Note],
    band: dict[str, Sequence[Note]],
    params: CouplingParams | None = None,
) -> dict[str, list[Note]]:
    """Couple every band part to the performer, each by its role's rule.

    ``band`` maps a part name to its notes. ``bass``, ``piano`` and ``drums`` are
    coupled by :func:`couple_bass_to_performer`,
    :func:`couple_piano_to_performer` and :func:`couple_drums_to_performer`; any
    other part (such as a second melodic voice) is returned unchanged. The result
    maps each input part name to its coupled notes.
    """
    params = params or CouplingParams()
    couplers = {
        BASS_PART: couple_bass_to_performer,
        PIANO_PART: couple_piano_to_performer,
        DRUMS_PART: couple_drums_to_performer,
    }
    out: dict[str, list[Note]] = {}
    for name, notes in band.items():
        coupler = couplers.get(name)
        out[name] = coupler(performer, notes, params) if coupler else list(notes)
    return out


def band_coupling_stats(
    performer: Sequence[Note],
    original_band: dict[str, Sequence[Note]],
    coupled_band: dict[str, Sequence[Note]],
    params: CouplingParams | None = None,
) -> dict[str, dict]:
    """Per-part :func:`coupling_stats` for a whole band, keyed by part name."""
    params = params or CouplingParams()
    return {
        name: coupling_stats(
            performer, notes, coupled_band.get(name, []), params
        )
        for name, notes in original_band.items()
    }
