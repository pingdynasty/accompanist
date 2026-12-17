"""Standard jazz charts and their rendering to MMA input (offline).

This module holds the standard practice charts as transposable chord
progressions and turns a chart, key and tempo into the MMA input text that
:mod:`accompanist.mma_render` feeds to MMA. It knows nothing of the MMA
subprocess or the tokenizer, so it is exercised entirely offline.

Charts
------
Each chart is a chord progression written in the key of C (tonic pitch class 0),
one chord per bar. A chart's *bars per chorus* is its number of bars; one chorus
is one pass through the progression. Three standard charts are defined:

- ``blues_major``: the 12-bar major blues (``I7 IV7 I7 I7 | IV7 IV7 I7 I7 |
  V7 IV7 I7 V7``), 12 bars per chorus.
- ``blues_minor``: the 12-bar minor blues (``i7 iv7 i7 i7 | iv7 iv7 i7 i7 |
  bVI7 V7 i7 V7``), 12 bars per chorus.
- ``ii_V_I``: the ii-V-I cell (``iim7 V7 Imaj7 Imaj7``), 4 bars per chorus.
- ``circle_of_fifths``: a cycle of dominant sevenths moving by ascending fourths
  around the circle (``I7 IV7 bVII7 bIII7 bVI7 bII7 V7...``), 8 bars per chorus.
- ``rhythm_changes``: the 32-bar AABA "I Got Rhythm" form reduced to one chord
  per bar. The A section is ``Imaj7 vim7 iim7 V7 | Imaj7 I7 IVmaj7 V7`` and the
  B section (bridge) the dominant cycle ``III7 III7 VI7 VI7 | II7 II7 V7 V7``,
  giving A A B A over 32 bars.
- ``modal_vamp``: a two-chord dorian vamp (``im7 IV7``), 2 bars per chorus, the
  reduced modal cell behind tunes such as "Maiden Voyage".

A :class:`Chord` carries a pitch-class root (0-11) and a quality; transposing a
chart adds a key offset to every root modulo 12, so a chart renders in all 12
keys without redefining the progression.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

__all__ = [
    "NOTE_NAMES",
    "QUALITIES",
    "GROOVE_POOL",
    "Chord",
    "Chart",
    "BackingSpec",
    "HumaniseSpec",
    "STANDARD_CHARTS",
    "chart_to_mma",
    "chart_bar_names",
    "enumerate_specs",
    "make_render_set",
    "unit_id",
]

# Jazz/swing grooves used by default when randomising a render set. Each one
# renders a bass, a chord-comping part and drums (the three parts
# :func:`accompanist.mma_render.extract_parts` pulls back out), so a render set
# drawn from the pool spans many feels without leaving any part empty. The pool
# is a default: a caller passes its own ``grooves`` to widen or narrow it. The
# operator's anti-overfitting limit (DEL5 stage (a)) is met by drawing a groove
# per unit from this pool and randomising the humanise parameters below, so the
# model does not overfit a single MMA pattern.
GROOVE_POOL: tuple[str, ...] = (
    "Swing",
    "Swing1",
    "Swing2",
    "EasySwing",
    "FastSwing",
    "SlowSwing",
    "MellowJazz",
    "ModernJazz",
    "NiteJazz",
    "SlowJazz",
    "JazzCombo",
    "DescendingJazz",
)

# Key and root names for the 12 pitch classes, flats preferred. These label the
# 12 keys a chart is rendered in and name the root of every chord.
NOTE_NAMES: tuple[str, ...] = (
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "Gb",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)

# Chord qualities, mapped to the suffix MMA understands.
QUALITIES: dict[str, str] = {
    "7": "7",
    "m7": "m7",
    "maj7": "maj7",
}


@dataclass(frozen=True)
class Chord:
    """One chord: a pitch-class root (0-11) and a quality from :data:`QUALITIES`."""

    root: int
    quality: str

    def __post_init__(self) -> None:
        if self.quality not in QUALITIES:
            raise ValueError(f"unknown chord quality {self.quality!r}")

    def transpose(self, semitones: int) -> Chord:
        return Chord((self.root + semitones) % 12, self.quality)

    def mma_name(self) -> str:
        return f"{NOTE_NAMES[self.root % 12]}{QUALITIES[self.quality]}"


@dataclass(frozen=True)
class Chart:
    """A chord progression in the key of C, one chord per bar."""

    name: str
    bars: tuple[Chord, ...]

    @property
    def bars_per_chorus(self) -> int:
        return len(self.bars)

    def transpose(self, semitones: int) -> Chart:
        return Chart(self.name, tuple(c.transpose(semitones) for c in self.bars))


def _chart(name: str, spec: tuple[tuple[int, str], ...]) -> Chart:
    return Chart(name, tuple(Chord(root, quality) for root, quality in spec))


# Scale-degree roots are semitones above the tonic: I=0, bII=1, ii=2, bIII=3,
# III=4, IV=5, bV=6, V=7, bVI=8, VI=9, bVII=10, VII=11.
STANDARD_CHARTS: dict[str, Chart] = {
    "blues_major": _chart(
        "blues_major",
        (
            (0, "7"),
            (5, "7"),
            (0, "7"),
            (0, "7"),
            (5, "7"),
            (5, "7"),
            (0, "7"),
            (0, "7"),
            (7, "7"),
            (5, "7"),
            (0, "7"),
            (7, "7"),
        ),
    ),
    "ii_V_I": _chart(
        "ii_V_I",
        (
            (2, "m7"),
            (7, "7"),
            (0, "maj7"),
            (0, "maj7"),
        ),
    ),
    # 12-bar minor blues: i7 iv7 i7 i7 | iv7 iv7 i7 i7 | bVI7 V7 i7 V7 (in C).
    "blues_minor": _chart(
        "blues_minor",
        (
            (0, "m7"),
            (5, "m7"),
            (0, "m7"),
            (0, "m7"),
            (5, "m7"),
            (5, "m7"),
            (0, "m7"),
            (0, "m7"),
            (8, "7"),
            (7, "7"),
            (0, "m7"),
            (7, "7"),
        ),
    ),
    # 32-bar AABA rhythm changes, one chord per bar. A: Imaj7 vim7 iim7 V7 |
    # Imaj7 I7 IVmaj7 V7. Bridge: III7 III7 VI7 VI7 | II7 II7 V7 V7 (in C).
    "rhythm_changes": _chart(
        "rhythm_changes",
        (
            # A1
            (0, "maj7"),
            (9, "m7"),
            (2, "m7"),
            (7, "7"),
            (0, "maj7"),
            (0, "7"),
            (5, "maj7"),
            (7, "7"),
            # A2
            (0, "maj7"),
            (9, "m7"),
            (2, "m7"),
            (7, "7"),
            (0, "maj7"),
            (0, "7"),
            (5, "maj7"),
            (7, "7"),
            # B (bridge)
            (4, "7"),
            (4, "7"),
            (9, "7"),
            (9, "7"),
            (2, "7"),
            (2, "7"),
            (7, "7"),
            (7, "7"),
            # A3
            (0, "maj7"),
            (9, "m7"),
            (2, "m7"),
            (7, "7"),
            (0, "maj7"),
            (0, "7"),
            (5, "maj7"),
            (7, "7"),
        ),
    ),
    # Two-chord dorian vamp: im7 IV7 (in C), the reduced modal cell.
    "modal_vamp": _chart(
        "modal_vamp",
        (
            (0, "m7"),
            (5, "7"),
        ),
    ),
    # Dominant sevenths moving by ascending perfect fourth (+5 semitones), the
    # circle of fifths, for eight bars: C7 F7 Bb7 Eb7 Ab7 Db7 Gb7 B7 (in C).
    "circle_of_fifths": _chart(
        "circle_of_fifths",
        tuple(((5 * i) % 12, "7") for i in range(8)),
    ),
}


@dataclass(frozen=True)
class BackingSpec:
    """Metadata for one rendered unit: a chart in a key at a tempo.

    ``key`` is the key name, ``key_pc`` its pitch class, ``bars_per_chorus`` the
    chart's length and ``choruses`` the number of passes rendered. These fields
    let the duet-pair builder pair a unit with a solo and split it by chart.

    ``rtime``, ``rvolume`` and ``rskip`` are the MMA humanise amounts for this
    unit (``None`` leaves MMA at its groove defaults). :func:`make_render_set`
    fills them with per-unit random draws so a render set spans many feels.
    """

    chart: str
    key: str
    key_pc: int
    tempo: int
    groove: str
    choruses: int
    bars_per_chorus: int
    rtime: int | None = None
    rvolume: int | None = None
    rskip: int | None = None

    @property
    def total_bars(self) -> int:
        return self.bars_per_chorus * self.choruses


@dataclass(frozen=True)
class HumaniseSpec:
    """Inclusive integer ranges for MMA's per-unit humanise parameters.

    Each field is a ``(lo, hi)`` range from which :func:`make_render_set` draws
    one value per rendered unit, written into the MMA text as an ``Alltracks``
    directive by :func:`chart_to_mma`:

    - ``rtime``: random onset shift in MIDI ticks, the swing/timing looseness.
    - ``rvolume``: random velocity variation as a percentage.
    - ``rskip``: random chance (percent) a note is dropped, thinning the texture.

    The defaults are deliberately gentle: enough variation to stop the model
    overfitting MMA's exact pattern-based feel (the DEL5 stage (a) limit),
    small enough that ``rskip`` never empties a part.
    """

    rtime: tuple[int, int] = (0, 6)
    rvolume: tuple[int, int] = (0, 20)
    rskip: tuple[int, int] = (0, 6)

    def __post_init__(self) -> None:
        for name in ("rtime", "rvolume", "rskip"):
            lo, hi = getattr(self, name)
            if lo < 0 or hi < lo:
                raise ValueError(f"{name} range {(lo, hi)!r} must be 0 <= lo <= hi")


def chart_to_mma(
    chart: Chart,
    *,
    tempo: int,
    key_pc: int = 0,
    groove: str = "Swing",
    choruses: int = 1,
    rtime: int | None = None,
    rvolume: int | None = None,
    rskip: int | None = None,
) -> str:
    """Render a chart in a key to MMA input text.

    The chart is transposed by ``key_pc`` semitones and written as ``choruses``
    consecutive passes with continuous MMA bar numbering, under the given tempo
    and groove.

    ``rtime``, ``rvolume`` and ``rskip``, when given, are written as ``Alltracks``
    humanise directives after the groove, so every part gets the same random
    timing, velocity and note-skip variation. Each must be a non-negative
    integer; leaving one ``None`` keeps MMA's groove default for it. These are
    plain text, so the subprocess is not involved and this stays offline.
    """
    if choruses < 1:
        raise ValueError("choruses must be >= 1")
    transposed = chart.transpose(key_pc)
    lines = [f"Tempo {tempo}", f"Groove {groove}"]
    for name, value in (("RTime", rtime), ("RVolume", rvolume), ("RSkip", rskip)):
        if value is None:
            continue
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value}")
        lines.append(f"Alltracks {name} {value}")
    lines.append("")
    bar = 1
    for _ in range(choruses):
        for chord in transposed.bars:
            lines.append(f"{bar} {chord.mma_name()}")
            bar += 1
    return "\n".join(lines) + "\n"


def chart_bar_names(chart: Chart, key_pc: int = 0) -> list[str]:
    """The MMA chord name of each bar for one chorus of a chart in a key.

    The chart is transposed by ``key_pc`` semitones; the returned list has one
    chord name per bar, in order, so a caller can write a plain chord chart
    without the MMA tempo, groove or bar-number scaffolding.
    """
    return [chord.mma_name() for chord in chart.transpose(key_pc).bars]


def unit_id(chart: str, key: str, tempo: int) -> str:
    """Stable file-stem id for a rendered unit."""
    return f"{chart}_{key}_{tempo}bpm"


def enumerate_specs(
    *,
    charts: list[str] | None = None,
    keys: list[int] | None = None,
    tempos: list[int],
    groove: str = "Swing",
    choruses: int = 1,
) -> list[BackingSpec]:
    """List the backing specs for a set of charts, keys and tempos.

    ``charts`` defaults to every chart in :data:`STANDARD_CHARTS`; ``keys``
    defaults to all 12 pitch classes. Specs are ordered chart, then key, then
    tempo.
    """
    chart_names = charts if charts is not None else list(STANDARD_CHARTS)
    key_pcs = keys if keys is not None else list(range(12))
    if not tempos:
        raise ValueError("at least one tempo is required")
    specs: list[BackingSpec] = []
    for name in chart_names:
        chart = STANDARD_CHARTS[name]
        for pc in key_pcs:
            if not 0 <= pc <= 11:
                raise ValueError(f"key pitch class {pc} out of range 0..11")
            for tempo in tempos:
                specs.append(
                    BackingSpec(
                        chart=name,
                        key=NOTE_NAMES[pc],
                        key_pc=pc,
                        tempo=tempo,
                        groove=groove,
                        choruses=choruses,
                        bars_per_chorus=chart.bars_per_chorus,
                    )
                )
    return specs


def make_render_set(
    *,
    tempos: list[int],
    charts: list[str] | None = None,
    keys: list[int] | None = None,
    grooves: list[str] | tuple[str, ...] | None = None,
    humanise: HumaniseSpec | None = None,
    choruses: int = 1,
    seed: int = 0,
) -> list[BackingSpec]:
    """Build a randomised render set: one groove and humanise draw per unit.

    Enumerates the same chart x key x tempo grid as :func:`enumerate_specs`, but
    instead of one fixed groove it draws, for each unit, a groove from
    ``grooves`` (default :data:`GROOVE_POOL`) and an ``rtime``/``rvolume``/
    ``rskip`` value from the ``humanise`` ranges (default :class:`HumaniseSpec`).
    All draws come from a single ``random.Random(seed)``, so a given ``seed``
    yields exactly the same list of specs, while a render set spans many grooves
    and feels across its units (the DEL5 stage (a) anti-overfitting limit). The
    draw happens entirely here, offline; MMA is never involved.
    """
    groove_pool = list(grooves) if grooves is not None else list(GROOVE_POOL)
    if not groove_pool:
        raise ValueError("at least one groove is required")
    humanise = humanise or HumaniseSpec()
    chart_names = charts if charts is not None else list(STANDARD_CHARTS)
    key_pcs = keys if keys is not None else list(range(12))
    if not tempos:
        raise ValueError("at least one tempo is required")
    rng = random.Random(seed)
    specs: list[BackingSpec] = []
    for name in chart_names:
        chart = STANDARD_CHARTS[name]
        for pc in key_pcs:
            if not 0 <= pc <= 11:
                raise ValueError(f"key pitch class {pc} out of range 0..11")
            for tempo in tempos:
                groove = rng.choice(groove_pool)
                rtime = rng.randint(*humanise.rtime)
                rvolume = rng.randint(*humanise.rvolume)
                rskip = rng.randint(*humanise.rskip)
                specs.append(
                    BackingSpec(
                        chart=name,
                        key=NOTE_NAMES[pc],
                        key_pc=pc,
                        tempo=tempo,
                        groove=groove,
                        choruses=choruses,
                        bars_per_chorus=chart.bars_per_chorus,
                        rtime=rtime,
                        rvolume=rvolume,
                        rskip=rskip,
                    )
                )
    return specs
