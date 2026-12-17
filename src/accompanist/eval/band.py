"""Multi-part (M2) accompanist interface, a stub band, and band-checkpoint loading.

The M2 evaluation asks a checkpoint to play a whole rhythm section -- bass,
comping piano and drums (and optionally a second melodic voice) -- over a known
chord chart, then measures each part. This module defines the interface the
evaluation drives (:class:`BandAccompanist`), a deterministic stub band that
follows a chart so the metric code can be exercised without a trained M2 model,
and the loader for a stub band checkpoint.

The real M2 model is a single multi-part transformer (see the M2 design,
``reports/del5-m2-design.md``). It does not exist yet, so the stub plays the role
of the model for gate-safe tests: it reads the chart it is given and emits
chord-tone parts with a swing feel, and it thins its comping when the performer
is busy so the responsiveness metric has something to measure. A trained M2
checkpoint will provide its own :class:`BandAccompanist` and the evaluation code
below will not change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from accompanist.tokenizer import MultiPartScore, Note, TokenizerConfig

from .theory import Key, chord_pitch_classes

if TYPE_CHECKING:
    from .m2 import ExpectedChart

__all__ = [
    "BandAccompanist",
    "M2StubBand",
    "BandCheckpoint",
    "BAND_STUB_FORMAT",
    "DEFAULT_PART_NAMES",
    "load_band_checkpoint",
    "save_band_stub_checkpoint",
]

BAND_STUB_FORMAT = "accompanist-m2-stub-v1"

# The fixed part order of the M2 layout (performer first; see the design). The
# performer is the input, so a band produces the accompaniment parts after it.
DEFAULT_PART_NAMES: tuple[str, ...] = ("performer", "bass", "piano", "drums", "melodic")

# Registers (MIDI note floors) the stub places each part in.
_BASS_FLOOR = 36
_PIANO_FLOOR = 55
# General MIDI percussion notes for a reduced jazz kit.
_DRUM_KICK = 36
_DRUM_HAT = 42


class BandAccompanist(Protocol):
    """Produces a multi-part accompaniment over a known chord chart.

    The evaluation gives an expected chart (the authoritative G2 form material)
    and, optionally, a performer part, and receives a
    :class:`~accompanist.tokenizer.MultiPartScore` of the accompaniment parts. A
    trained M2 model implements the same call, so the evaluation does not care
    whether it drives the stub or a network.
    """

    def accompany_chart(
        self,
        chart: ExpectedChart,
        config: TokenizerConfig,
        performer: list[Note] | None = None,
    ) -> MultiPartScore:
        ...


def _nearest_pitch(pc: int, floor: int) -> int:
    """Lowest MIDI pitch at or above ``floor`` whose pitch class is ``pc``."""
    pitch = floor - (floor % 12) + (pc % 12)
    while pitch < floor:
        pitch += 12
    return pitch


@dataclass
class M2StubBand:
    """A deterministic rhythm section that follows the chart it is given.

    It plays chord tones of each bar's chord: a walking bass (an on-beat chord
    tone plus a swung off-beat passing tone), a piano comping a chord dyad on the
    first and third beats, and drums (kick on the beat, hi-hat on the off-beat).
    Pitches come from the chart, not from any one key, so the band tracks the
    form across choruses. The piano and drums thin out in the beat after the
    performer plays densely, so the band's output depends on the performer and
    the responsiveness metric can measure a reaction.
    """

    swing_offset: float = 0.08
    busy_onsets: int = 1
    part_names: tuple[str, ...] = DEFAULT_PART_NAMES

    def accompany_chart(
        self,
        chart: ExpectedChart,
        config: TokenizerConfig,
        performer: list[Note] | None = None,
    ) -> MultiPartScore:
        bpb = config.beats_per_bar
        total_bars = chart.total_bars
        busy_after = self._busy_beats(performer or [])

        bass: list[Note] = []
        piano: list[Note] = []
        drums: list[Note] = []
        chords: dict[int, str] = {}
        choruses: dict[int, int] = {}

        for bar in range(total_bars):
            label = chart.label_for_bar(bar)
            pcs = sorted(chord_pitch_classes(label))
            chords[bar * bpb] = label
            if bar % chart.bars_per_chorus == 0:
                choruses[bar] = bar // chart.bars_per_chorus
            # Bass walk pattern over the bar: root, fifth, third, fifth.
            if len(pcs) >= 3:
                walk = [pcs[0], pcs[2], pcs[1], pcs[2]]
            else:
                walk = pcs or [0]
            for b in range(bpb):
                beat = bar * bpb + b
                thinned = beat in busy_after
                # Bass: on-beat chord tone plus swung off-beat passing tone.
                on_pc = walk[b % len(walk)]
                bass.append(Note(_nearest_pitch(on_pc, _BASS_FLOOR), 82, float(beat), beat + 0.5))
                off_pc = walk[(b + 1) % len(walk)]
                off_start = beat + 0.5 + self.swing_offset
                bass.append(Note(_nearest_pitch(off_pc, _BASS_FLOOR), 68, off_start, beat + 1.0))
                # Piano: comp a chord dyad on beats 1 and 3, dropped when thinned.
                if b in (0, 2) and not thinned:
                    for pc in pcs[: min(3, len(pcs))]:
                        piano.append(
                            Note(_nearest_pitch(pc, _PIANO_FLOOR), 60, float(beat), beat + 1.0)
                        )
                # Drums: kick on the beat, hat on the off-beat (off-beat dropped when thinned).
                drums.append(Note(_DRUM_KICK, 90, float(beat), beat + 0.25))
                if not thinned:
                    drums.append(Note(_DRUM_HAT, 64, beat + 0.5, beat + 0.75))

        parts = {"bass": bass, "piano": piano, "drums": drums}
        return MultiPartScore(parts=parts, chords=chords, choruses=choruses)

    def _busy_beats(self, performer: list[Note]) -> set[int]:
        """Beats whose previous beat carried a dense burst of performer onsets.

        A thinning in the beat after a density change is what lets the
        responsiveness metric see the band react to the performer.
        """
        import math

        onsets_per_beat: dict[int, int] = {}
        for n in performer:
            beat = int(math.floor(n.start))
            onsets_per_beat[beat] = onsets_per_beat.get(beat, 0) + 1
        return {beat + 1 for beat, count in onsets_per_beat.items() if count >= self.busy_onsets}


@dataclass
class BandCheckpoint:
    """A loaded multi-part checkpoint: the band plus the context the metrics need."""

    model: BandAccompanist
    config: TokenizerConfig
    key: Key | None = None
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def name(self) -> str:
        if self.path is not None:
            return self.path.name
        return self.meta.get("name", "m2-checkpoint")


def _config_from_meta(meta: dict) -> TokenizerConfig:
    fields = dict(meta.get("tokenizer", {}))
    for key in ("chord_labels", "part_names"):
        if key in fields:
            fields[key] = tuple(fields[key])
    return TokenizerConfig(**fields)


def load_band_checkpoint(path: str | Path) -> BandCheckpoint:
    """Load a multi-part (M2) checkpoint.

    Only the stub band format (:data:`BAND_STUB_FORMAT`) is read here; a trained
    M2 checkpoint will add its own case. A directory holds ``meta.json`` (the
    stub); dispatching mirrors the M1 :func:`accompanist.eval.model.load_checkpoint`.
    """
    path = Path(path)
    meta_path = path / "meta.json" if path.is_dir() else path
    if not meta_path.exists():
        raise FileNotFoundError(f"no checkpoint metadata at {meta_path}")
    meta = json.loads(meta_path.read_text())
    fmt = meta.get("format")
    if fmt != BAND_STUB_FORMAT:
        raise NotImplementedError(
            f"unsupported M2 checkpoint format {fmt!r}; expected {BAND_STUB_FORMAT!r}. "
            "A trained M2 model will add its own loader case."
        )
    config = _config_from_meta(meta)
    key = Key(**meta["key"]) if meta.get("key") else None
    model = M2StubBand(
        swing_offset=meta.get("swing_offset", 0.08),
        part_names=config.part_names or DEFAULT_PART_NAMES,
    )
    base_dir = path if path.is_dir() else path.parent
    return BandCheckpoint(model=model, config=config, key=key, meta=meta, path=base_dir)


def save_band_stub_checkpoint(
    path: str | Path,
    config: TokenizerConfig | None = None,
    key: Key | None = None,
    swing_offset: float = 0.08,
) -> Path:
    """Write a stub band checkpoint directory. Used to build the test fixture."""
    config = config or TokenizerConfig(part_names=DEFAULT_PART_NAMES)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": BAND_STUB_FORMAT,
        "tokenizer": {
            "steps_per_beat": config.steps_per_beat,
            "beats_per_bar": config.beats_per_bar,
            "num_voices": config.num_voices,
            "part_names": list(config.part_names or DEFAULT_PART_NAMES),
        },
        "swing_offset": swing_offset,
    }
    if key is not None:
        meta["key"] = {"tonic": key.tonic, "mode": key.mode}
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path
