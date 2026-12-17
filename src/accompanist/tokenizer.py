"""Token format and tokenizer for the MIDI accompanist.

The representation is a REMI-style grid of ticks, relative to the beat, with one
voice-event per voice per grid tick and a signed microtiming offset on every note
onset. It encodes MIDI to a flat token stream and decodes that stream back to
MIDI; onsets and pitches survive the round trip to within the grid resolution.

Grid
----
Time is a grid of ``steps_per_beat`` ticks per quarter-note beat (4 for
sixteenths, 3 for eighth-note triplets, 6 for sixteenth-note triplets). A bar
holds ``beats_per_bar * steps_per_beat`` positions. Every onset is quantised to
the nearest grid tick; the residual is kept as a signed microtiming offset so
swing, laying back and rushing can be modelled explicitly rather than discarded.

Voices
------
A voice is a monophonic stream. Polyphony is spread across voices by greedy
interval partitioning, so overlapping notes land in different voices and each
voice holds at most one note at a time. Each grid tick carries exactly one event
per voice: a *rest*, a *hold* (the voice's current note sustains into this tick)
or a *note* onset carrying pitch, velocity and microtiming.

Token stream
------------
Tokens are emitted in grid order and flattened REMI-style::

    BAR
    POSITION(p)
      VOICE(v) REST
      VOICE(v) HOLD
      VOICE(v) NOTE PITCH(p) VELOCITY(b) MICRO(m)
    POSITION(p+1)
      ...

``BAR`` opens every bar, ``POSITION`` indexes the grid tick within the bar, and
``VOICE`` tags the voice the following event belongs to. A note onset expands to
the compound ``NOTE PITCH VELOCITY MICRO``. ``PAD``/``BOS``/``EOS`` are reserved
for model batching and are never produced by :meth:`Tokenizer.encode`.

Milestone 2
-----------
M2 layers a chord chart, form tracking and several named parts over the same
grid. The additions are the ``CHORD`` (a chart chord label per beat), ``CHORUS``
(the chorus index within the form) and ``PART`` (a named part tag) token types,
and a multi-part per-tick layout emitted by :meth:`Tokenizer.encode_parts` and
read back by :meth:`Tokenizer.decode_parts`::

    BAR  CHORUS(k)
      POSITION(p)
        CHORD(label)                 # at each beat, anticipatory: the chord for
                                     #   the beat about to be played
        PART(performer) VOICE(v) <event> ...   # fixed order: performer, then
        PART(bass)      VOICE(v) <event> ...   #   bass, piano, drums, melodic
        PART(piano)     VOICE(v) <event> ...   #   voice (whichever are present)
        PART(drums)     VOICE(v) <event> ...
      POSITION(p+1)
        ...

Voices are part-local: ``VOICE`` restarts at 0 within each ``PART`` block, so the
``VOICE`` range (``num_voices``, the maximum voices in any one part) is reused
across parts rather than summed over them. The layout is emit-only-sounding: a
part emits a voice block only for voices that have an onset or are sustaining at
that tick, so there are no ``REST`` tokens in the M2 stream and the per-tick cost
is proportional to how much is actually playing. Decode treats an absent voice
(and an absent part) as a rest.

M1 is unchanged: :meth:`encode`/:meth:`decode` still produce and read the
single-stream layout, and a config with no ``part_names`` (and no ``chord_labels``
or ``max_choruses``) yields exactly the M1 vocabulary and ids.
"""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import mido

__all__ = [
    "TokenType",
    "Token",
    "Note",
    "MultiPartScore",
    "TokenizerConfig",
    "Vocabulary",
    "Tokenizer",
]


class TokenType(Enum):
    """The kinds of token the stream can contain."""

    PAD = "PAD"
    BOS = "BOS"
    EOS = "EOS"
    BAR = "BAR"
    POSITION = "POSITION"
    VOICE = "VOICE"
    REST = "REST"
    HOLD = "HOLD"
    NOTE = "NOTE"
    PITCH = "PITCH"
    VELOCITY = "VELOCITY"
    MICRO = "MICRO"
    # Reserved for Milestone 2 (chord chart, form and named parts).
    CHORD = "CHORD"
    CHORUS = "CHORUS"
    PART = "PART"


# A structured token. ``value`` is an int index for parameterised types
# (POSITION, VOICE, PITCH, VELOCITY, MICRO, CHORUS), a str label for CHORD, a str
# part name for PART, and None for the markers (BAR, REST, HOLD, NOTE, PAD, BOS,
# EOS).
Token = namedtuple("Token", ["type", "value"], defaults=[None])


@dataclass(frozen=True)
class Note:
    """A note in beats, as used by the encoder and decoder.

    ``start`` and ``end`` are in quarter-note beats; ``voice`` is the monophonic
    stream index. ``end`` is exclusive.
    """

    pitch: int
    velocity: int
    start: float
    end: float
    voice: int = 0


@dataclass
class MultiPartScore:
    """A multi-part musical fragment for the M2 layout.

    ``parts`` maps a part name (which must be one of the tokenizer's configured
    ``part_names``) to that part's notes in beats; voices within a part are
    part-local and are assigned automatically when the notes all carry voice 0,
    exactly as single-stream encoding does. ``chords`` maps an absolute beat index
    (0 = the first beat of bar 0) to a chord label drawn from the configured
    ``chord_labels``; ``choruses`` maps an absolute bar index to its chorus number.
    Both are optional and may be sparse; a beat or bar with no entry simply emits
    no ``CHORD``/``CHORUS`` token.
    """

    parts: dict[str, list[Note]] = field(default_factory=dict)
    chords: dict[int, str] = field(default_factory=dict)
    choruses: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class TokenizerConfig:
    """Fixed vocabulary dimensions and grid resolution.

    The same config must encode and decode a stream: it fixes the grid, the
    voice count and every token range, so ids are stable across a run.
    """

    steps_per_beat: int = 4
    beats_per_bar: int = 4
    num_voices: int = 4
    min_pitch: int = 21
    max_pitch: int = 108
    velocity_bins: int = 32
    # Signed microtiming resolution: a note's onset residual spans at most half a
    # grid step and is quantised to one of ``microtiming_bins`` levels each side.
    microtiming_bins: int = 8
    # Milestone-2 reservations. The chord labels and part names are reserved slot
    # lists and the chorus count a reserved range; M1 leaves them unused. A single
    # ``num_voices`` is the maximum voices in any one part (part-local), not the
    # sum across parts.
    chord_labels: tuple[str, ...] = ()
    max_choruses: int = 0
    part_names: tuple[str, ...] = ()
    # Pulses per quarter note used when writing MIDI back out.
    ticks_per_beat: int = 480

    def __post_init__(self) -> None:
        if self.steps_per_beat < 1:
            raise ValueError("steps_per_beat must be >= 1")
        if self.beats_per_bar < 1:
            raise ValueError("beats_per_bar must be >= 1")
        if self.num_voices < 1:
            raise ValueError("num_voices must be >= 1")
        if not 0 <= self.min_pitch <= self.max_pitch <= 127:
            raise ValueError("pitch range must satisfy 0 <= min <= max <= 127")
        if self.velocity_bins < 1:
            raise ValueError("velocity_bins must be >= 1")
        if self.microtiming_bins < 1:
            raise ValueError("microtiming_bins must be >= 1")
        if len(set(self.part_names)) != len(self.part_names):
            raise ValueError("part_names must be unique")

    @property
    def steps_per_bar(self) -> int:
        return self.steps_per_beat * self.beats_per_bar

    @property
    def step_in_beats(self) -> float:
        return 1.0 / self.steps_per_beat


class Vocabulary:
    """Bidirectional map between structured tokens and integer ids.

    Ids are assigned in a fixed order from the config so a given config always
    produces the same vocabulary. Markers occupy one id each; parameterised
    types occupy a contiguous block.
    """

    def __init__(self, config: TokenizerConfig) -> None:
        self.config = config
        self._to_id: dict[Token, int] = {}
        self._to_token: list[Token] = []
        self._build()

    def _add(self, token: Token) -> None:
        if token in self._to_id:
            raise ValueError(f"duplicate token {token}")
        self._to_id[token] = len(self._to_token)
        self._to_token.append(token)

    def _build(self) -> None:
        c = self.config
        for t in (TokenType.PAD, TokenType.BOS, TokenType.EOS, TokenType.BAR):
            self._add(Token(t))
        for p in range(c.steps_per_bar):
            self._add(Token(TokenType.POSITION, p))
        for v in range(c.num_voices):
            self._add(Token(TokenType.VOICE, v))
        for t in (TokenType.REST, TokenType.HOLD, TokenType.NOTE):
            self._add(Token(t))
        for pitch in range(c.min_pitch, c.max_pitch + 1):
            self._add(Token(TokenType.PITCH, pitch))
        for b in range(c.velocity_bins):
            self._add(Token(TokenType.VELOCITY, b))
        for m in range(-c.microtiming_bins, c.microtiming_bins + 1):
            self._add(Token(TokenType.MICRO, m))
        for label in c.chord_labels:
            self._add(Token(TokenType.CHORD, label))
        for ch in range(c.max_choruses):
            self._add(Token(TokenType.CHORUS, ch))
        for name in c.part_names:
            self._add(Token(TokenType.PART, name))

    def __len__(self) -> int:
        return len(self._to_token)

    def id_of(self, token: Token) -> int:
        try:
            return self._to_id[token]
        except KeyError:
            raise KeyError(f"token not in vocabulary: {token}") from None

    def token_of(self, token_id: int) -> Token:
        return self._to_token[token_id]

    def encode_ids(self, tokens: list[Token]) -> list[int]:
        return [self.id_of(t) for t in tokens]

    def decode_ids(self, ids: list[int]) -> list[Token]:
        return [self.token_of(i) for i in ids]


@dataclass
class _VoiceEvent:
    kind: str  # "rest", "hold", "onset"
    pitch: int = 0
    velocity: int = 0
    micro: int = 0


@dataclass
class _GridNote:
    pitch: int
    velocity: int
    onset_step: int
    end_step: int  # exclusive
    micro: int
    voice: int = 0


class Tokenizer:
    """Encode MIDI to a token stream and decode it back.

    The structured-token API (:meth:`encode`, :meth:`decode`) is primary;
    :meth:`encode_midi`/:meth:`decode_to_midi` wrap MIDI I/O and
    :meth:`encode_ids`/:meth:`decode_ids` convert to and from integer ids for a
    model.
    """

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()
        self.vocab = Vocabulary(self.config)

    # -- velocity binning -------------------------------------------------
    def _velocity_to_bin(self, velocity: int) -> int:
        velocity = max(1, min(127, velocity))
        return min(self.config.velocity_bins - 1, velocity * self.config.velocity_bins // 128)

    def _bin_to_velocity(self, b: int) -> int:
        b = max(0, min(self.config.velocity_bins - 1, b))
        # Centre of the bin, kept in 1..127.
        width = 128 / self.config.velocity_bins
        return max(1, min(127, int((b + 0.5) * width)))

    # -- microtiming ------------------------------------------------------
    def _micro_to_bin(self, residual_beats: float) -> int:
        # residual is at most half a grid step; map to +/- microtiming_bins.
        half_step = self.config.step_in_beats / 2.0
        if half_step == 0:
            return 0
        bins = self.config.microtiming_bins
        idx = round(residual_beats / half_step * bins)
        return max(-bins, min(bins, idx))

    def _bin_to_micro_beats(self, m: int) -> float:
        half_step = self.config.step_in_beats / 2.0
        return m / self.config.microtiming_bins * half_step

    # -- voice assignment -------------------------------------------------
    def _assign_voices(self, notes: list[Note]) -> list[Note]:
        """Pack notes into monophonic voices by greedy interval partitioning."""
        ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
        voice_free_at: list[float] = []
        assigned: list[Note] = []
        for n in ordered:
            placed = False
            for v, free in enumerate(voice_free_at):
                if n.start >= free - 1e-9:
                    voice_free_at[v] = n.end
                    assigned.append(Note(n.pitch, n.velocity, n.start, n.end, v))
                    placed = True
                    break
            if not placed:
                v = len(voice_free_at)
                voice_free_at.append(n.end)
                assigned.append(Note(n.pitch, n.velocity, n.start, n.end, v))
        if voice_free_at and len(voice_free_at) > self.config.num_voices:
            raise ValueError(
                f"{len(voice_free_at)} simultaneous voices exceed num_voices="
                f"{self.config.num_voices}"
            )
        return assigned

    # -- grid quantisation ------------------------------------------------
    def _to_grid(self, notes: list[Note]) -> tuple[list[_GridNote], int]:
        spb = self.config.steps_per_beat
        grid_notes: list[_GridNote] = []
        total_steps = 0
        for n in notes:
            onset_step = round(n.start * spb)
            residual = n.start - onset_step / spb
            micro = self._micro_to_bin(residual)
            end_step = round(n.end * spb)
            if end_step <= onset_step:
                end_step = onset_step + 1
            grid_notes.append(
                _GridNote(
                    pitch=n.pitch,
                    velocity=n.velocity,
                    onset_step=onset_step,
                    end_step=end_step,
                    micro=micro,
                    voice=n.voice,
                )
            )
            total_steps = max(total_steps, end_step)
        # Pad to a whole number of bars.
        spbar = self.config.steps_per_bar
        if total_steps % spbar != 0:
            total_steps += spbar - (total_steps % spbar)
        return grid_notes, total_steps

    # -- encode -----------------------------------------------------------
    def encode(self, notes: list[Note]) -> list[Token]:
        """Encode notes (in beats) to a structured token stream."""
        notes = self._validate_notes(notes)
        if notes and all(n.voice == 0 for n in notes):
            notes = self._assign_voices(notes)
        grid_notes, total_steps = self._to_grid(notes)

        n_voices = self.config.num_voices
        # Per-voice, per-step event grid.
        grid: list[list[_VoiceEvent]] = [
            [_VoiceEvent("rest") for _ in range(total_steps)] for _ in range(n_voices)
        ]
        for gn in grid_notes:
            if gn.voice >= n_voices:
                raise ValueError(f"voice {gn.voice} exceeds num_voices={n_voices}")
            grid[gn.voice][gn.onset_step] = _VoiceEvent(
                "onset", gn.pitch, self._velocity_to_bin(gn.velocity), gn.micro
            )
            for s in range(gn.onset_step + 1, gn.end_step):
                grid[gn.voice][s] = _VoiceEvent("hold")

        tokens: list[Token] = []
        spbar = self.config.steps_per_bar
        for step in range(total_steps):
            if step % spbar == 0:
                tokens.append(Token(TokenType.BAR))
            tokens.append(Token(TokenType.POSITION, step % spbar))
            for v in range(n_voices):
                tokens.append(Token(TokenType.VOICE, v))
                ev = grid[v][step]
                if ev.kind == "rest":
                    tokens.append(Token(TokenType.REST))
                elif ev.kind == "hold":
                    tokens.append(Token(TokenType.HOLD))
                else:
                    tokens.append(Token(TokenType.NOTE))
                    tokens.append(Token(TokenType.PITCH, ev.pitch))
                    tokens.append(Token(TokenType.VELOCITY, ev.velocity))
                    tokens.append(Token(TokenType.MICRO, ev.micro))
        return tokens

    def _validate_notes(self, notes: list[Note]) -> list[Note]:
        c = self.config
        out: list[Note] = []
        for n in notes:
            if not c.min_pitch <= n.pitch <= c.max_pitch:
                raise ValueError(
                    f"pitch {n.pitch} outside [{c.min_pitch}, {c.max_pitch}]"
                )
            if n.end <= n.start:
                raise ValueError(f"note end {n.end} must exceed start {n.start}")
            out.append(n)
        return out

    # -- decode -----------------------------------------------------------
    def decode(self, tokens: list[Token]) -> list[Note]:
        """Decode a structured token stream back to notes (in beats)."""
        spb = self.config.steps_per_beat
        spbar = self.config.steps_per_bar
        bar_index = -1
        position = 0
        voice = 0
        # Per-voice open note being built.
        open_notes: dict[int, _GridNote] = {}
        notes: list[Note] = []

        def step_of() -> int:
            return bar_index * spbar + position

        def close(v: int, end_step: int) -> None:
            gn = open_notes.pop(v, None)
            if gn is not None:
                gn.end_step = max(gn.end_step, end_step)
                start = gn.onset_step / spb + self._bin_to_micro_beats(gn.micro)
                notes.append(
                    Note(gn.pitch, gn.velocity, start, gn.end_step / spb, v)
                )

        i = 0
        n = len(tokens)
        while i < n:
            tok = tokens[i]
            t = tok.type
            if t in (TokenType.PAD, TokenType.BOS, TokenType.EOS):
                i += 1
            elif t == TokenType.BAR:
                bar_index += 1
                i += 1
            elif t == TokenType.POSITION:
                position = tok.value
                i += 1
            elif t == TokenType.VOICE:
                voice = tok.value
                i += 1
            elif t == TokenType.REST:
                close(voice, step_of())
                i += 1
            elif t == TokenType.HOLD:
                gn = open_notes.get(voice)
                if gn is not None:
                    gn.end_step = step_of() + 1
                i += 1
            elif t == TokenType.NOTE:
                close(voice, step_of())
                pitch = tokens[i + 1].value
                vel_bin = tokens[i + 2].value
                micro = tokens[i + 3].value
                open_notes[voice] = _GridNote(
                    pitch=pitch,
                    velocity=self._bin_to_velocity(vel_bin),
                    onset_step=step_of(),
                    end_step=step_of() + 1,
                    micro=micro,
                    voice=voice,
                )
                i += 4
            else:
                # CHORD / CHORUS carry no M1 note content; skip the marker.
                i += 1
        # Close anything still sounding at the final grid boundary.
        final_step = (max(bar_index, 0)) * spbar + spbar
        for v in list(open_notes):
            close(v, final_step)
        notes.sort(key=lambda x: (x.start, x.pitch))
        return notes

    # -- multi-part (M2) --------------------------------------------------
    def _part_grid(self, notes: list[Note], total_steps: int) -> list[list[_VoiceEvent]]:
        """Build a per-voice, per-step event grid for one part's notes."""
        c = self.config
        notes = self._validate_notes(notes)
        if notes and all(n.voice == 0 for n in notes):
            notes = self._assign_voices(notes)
        grid_notes, _ = self._to_grid(notes)
        grid: list[list[_VoiceEvent]] = [
            [_VoiceEvent("rest") for _ in range(total_steps)] for _ in range(c.num_voices)
        ]
        for gn in grid_notes:
            if gn.voice >= c.num_voices:
                raise ValueError(f"voice {gn.voice} exceeds num_voices={c.num_voices}")
            grid[gn.voice][gn.onset_step] = _VoiceEvent(
                "onset", gn.pitch, self._velocity_to_bin(gn.velocity), gn.micro
            )
            for s in range(gn.onset_step + 1, gn.end_step):
                grid[gn.voice][s] = _VoiceEvent("hold")
        return grid

    def encode_parts(self, score: MultiPartScore) -> list[Token]:
        """Encode a multi-part score to the flat M2 token stream.

        Parts are emitted in the fixed order of ``config.part_names`` at every
        tick, each as a ``PART`` tag followed by its sounding voices (part-local
        ``VOICE`` indices). Only voices with an onset or a sustain are emitted;
        a silent voice, and a part with nothing sounding, produce no tokens.
        ``CHORD`` is emitted at each beat and ``CHORUS`` at each bar for which the
        score supplies a label.
        """
        c = self.config
        if not c.part_names:
            raise ValueError("encode_parts requires a config with part_names set")
        spb = c.steps_per_beat
        spbar = c.steps_per_bar

        for name in score.parts:
            if name not in c.part_names:
                raise ValueError(f"unknown part {name!r}; not in part_names")

        # Extent: the longest part, plus any form position the chart reaches.
        total_steps = 0
        for notes in score.parts.values():
            _, steps = self._to_grid(self._validate_notes(notes))
            total_steps = max(total_steps, steps)
        if score.chords:
            total_steps = max(total_steps, (max(score.chords) + 1) * spb)
        if score.choruses:
            total_steps = max(total_steps, (max(score.choruses) + 1) * spbar)
        if total_steps % spbar != 0:
            total_steps += spbar - (total_steps % spbar)

        part_grids = {
            name: self._part_grid(notes, total_steps)
            for name, notes in score.parts.items()
        }

        tokens: list[Token] = []
        for step in range(total_steps):
            if step % spbar == 0:
                bar_index = step // spbar
                tokens.append(Token(TokenType.BAR))
                if bar_index in score.choruses:
                    tokens.append(Token(TokenType.CHORUS, score.choruses[bar_index]))
            tokens.append(Token(TokenType.POSITION, step % spbar))
            if step % spb == 0:
                beat_index = step // spb
                if beat_index in score.chords:
                    tokens.append(Token(TokenType.CHORD, score.chords[beat_index]))
            for name in c.part_names:
                grid = part_grids.get(name)
                if grid is None:
                    continue
                active = [
                    (v, grid[v][step])
                    for v in range(c.num_voices)
                    if grid[v][step].kind != "rest"
                ]
                if not active:
                    continue
                tokens.append(Token(TokenType.PART, name))
                for v, ev in active:
                    tokens.append(Token(TokenType.VOICE, v))
                    if ev.kind == "hold":
                        tokens.append(Token(TokenType.HOLD))
                    else:
                        tokens.append(Token(TokenType.NOTE))
                        tokens.append(Token(TokenType.PITCH, ev.pitch))
                        tokens.append(Token(TokenType.VELOCITY, ev.velocity))
                        tokens.append(Token(TokenType.MICRO, ev.micro))
        return tokens

    def decode_parts(self, tokens: list[Token]) -> MultiPartScore:
        """Decode an M2 token stream back to a multi-part score.

        A voice's note runs from its ``NOTE`` onset through its ``HOLD`` ticks; a
        tick with no token for a voice is a rest, so an absent voice (or part)
        contributes nothing. ``CHORD`` and ``CHORUS`` tokens are collected back
        into the score's ``chords`` and ``choruses`` maps.
        """
        c = self.config
        spb = c.steps_per_beat
        spbar = c.steps_per_bar
        bar_index = -1
        position = 0
        current_part: str | None = None
        current_voice = 0
        open_notes: dict[tuple[str | None, int], _GridNote] = {}
        parts: dict[str, list[Note]] = {}
        chords: dict[int, str] = {}
        choruses: dict[int, int] = {}

        def step_of() -> int:
            return max(bar_index, 0) * spbar + position

        def close(key: tuple[str | None, int]) -> None:
            gn = open_notes.pop(key, None)
            if gn is None:
                return
            pname, v = key
            start = gn.onset_step / spb + self._bin_to_micro_beats(gn.micro)
            parts.setdefault(pname, []).append(
                Note(gn.pitch, gn.velocity, start, gn.end_step / spb, v)
            )

        i = 0
        n = len(tokens)
        while i < n:
            tok = tokens[i]
            t = tok.type
            if t in (TokenType.PAD, TokenType.BOS, TokenType.EOS):
                i += 1
            elif t == TokenType.BAR:
                bar_index += 1
                i += 1
            elif t == TokenType.CHORUS:
                choruses[max(bar_index, 0)] = tok.value
                i += 1
            elif t == TokenType.POSITION:
                position = tok.value
                i += 1
            elif t == TokenType.CHORD:
                chords[step_of() // spb] = tok.value
                i += 1
            elif t == TokenType.PART:
                current_part = tok.value
                i += 1
            elif t == TokenType.VOICE:
                current_voice = tok.value
                i += 1
            elif t == TokenType.HOLD:
                gn = open_notes.get((current_part, current_voice))
                if gn is not None:
                    gn.end_step = step_of() + 1
                i += 1
            elif t == TokenType.NOTE:
                key = (current_part, current_voice)
                close(key)
                open_notes[key] = _GridNote(
                    pitch=tokens[i + 1].value,
                    velocity=self._bin_to_velocity(tokens[i + 2].value),
                    onset_step=step_of(),
                    end_step=step_of() + 1,
                    micro=tokens[i + 3].value,
                    voice=current_voice,
                )
                i += 4
            elif t == TokenType.REST:
                close((current_part, current_voice))
                i += 1
            else:
                i += 1
        for key in list(open_notes):
            close(key)
        for name in parts:
            parts[name].sort(key=lambda x: (x.start, x.pitch))
        return MultiPartScore(parts=parts, chords=chords, choruses=choruses)
    def encode_ids(self, notes: list[Note]) -> list[int]:
        return self.vocab.encode_ids(self.encode(notes))

    def decode_ids(self, ids: list[int]) -> list[Note]:
        return self.decode(self.vocab.decode_ids(ids))

    def encode_parts_ids(self, score: MultiPartScore) -> list[int]:
        return self.vocab.encode_ids(self.encode_parts(score))

    def decode_parts_ids(self, ids: list[int]) -> MultiPartScore:
        return self.decode_parts(self.vocab.decode_ids(ids))

    # -- MIDI I/O ---------------------------------------------------------
    def read_midi(self, path: str | Path) -> list[Note]:
        """Read a MIDI file into notes in beats across all tracks."""
        midi = mido.MidiFile(str(path))
        ppq = midi.ticks_per_beat
        notes: list[Note] = []
        for track in midi.tracks:
            abs_tick = 0
            sounding: dict[tuple[int, int], tuple[int, int]] = {}
            for msg in track:
                abs_tick += msg.time
                if msg.type == "note_on" and msg.velocity > 0:
                    key = (msg.channel, msg.note)
                    prior = sounding.pop(key, None)
                    if prior is not None:
                        # Same pitch retriggered without an intervening note_off:
                        # close the prior note at this tick.
                        start_tick, vel = prior
                        notes.append(
                            Note(
                                pitch=msg.note,
                                velocity=vel,
                                start=start_tick / ppq,
                                end=max(abs_tick, start_tick + 1) / ppq,
                            )
                        )
                    sounding[key] = (abs_tick, msg.velocity)
                elif msg.type == "note_off" or (
                    msg.type == "note_on" and msg.velocity == 0
                ):
                    key = (msg.channel, msg.note)
                    start = sounding.pop(key, None)
                    if start is not None:
                        start_tick, vel = start
                        notes.append(
                            Note(
                                pitch=msg.note,
                                velocity=vel,
                                start=start_tick / ppq,
                                end=max(abs_tick, start_tick + 1) / ppq,
                            )
                        )
        notes.sort(key=lambda x: (x.start, x.pitch))
        return notes

    def write_midi(self, notes: list[Note], path: str | Path) -> None:
        """Write notes (in beats) to a single-track MIDI file."""
        ppq = self.config.ticks_per_beat
        midi = mido.MidiFile(ticks_per_beat=ppq)
        track = mido.MidiTrack()
        midi.tracks.append(track)
        events: list[tuple[int, int, int, int]] = []  # (tick, is_off, pitch, vel)
        for n in notes:
            start_tick = round(n.start * ppq)
            end_tick = max(start_tick + 1, round(n.end * ppq))
            events.append((start_tick, 0, n.pitch, max(1, min(127, n.velocity))))
            events.append((end_tick, 1, n.pitch, 0))
        # At a shared tick, release (note_off) before any new onset so a note
        # ending exactly as a same-pitch note begins is not cut short.
        events.sort(key=lambda e: (e[0], 0 if e[1] else 1))
        prev = 0
        for tick, is_off, pitch, vel in events:
            delta = tick - prev
            prev = tick
            if is_off:
                track.append(mido.Message("note_off", note=pitch, velocity=0, time=delta))
            else:
                track.append(mido.Message("note_on", note=pitch, velocity=vel, time=delta))
        midi.save(str(path))

    def encode_midi(self, path: str | Path) -> list[Token]:
        return self.encode(self.read_midi(path))

    def decode_to_midi(self, tokens: list[Token], path: str | Path) -> None:
        self.write_midi(self.decode(tokens), path)
