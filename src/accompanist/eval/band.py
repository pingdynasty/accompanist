"""Multi-part (M2) accompanist interface, a stub band, a trained band, and loading.

The M2 evaluation asks a checkpoint to play a whole rhythm section -- bass,
comping piano and drums (and optionally a second melodic voice) -- over a known
chord chart, then measures each part. This module defines the interface the
evaluation drives (:class:`BandAccompanist`), a deterministic stub band that
follows a chart so the metric code can be exercised without a trained M2 model,
a :class:`TrainedBand` that decodes the parts from a trained multi-part
transformer checkpoint, and the loader that dispatches between the two.

The real M2 model is a single multi-part transformer (see the M2 design,
``reports/del5-m2-design.md``). :class:`TrainedBand` wraps one such checkpoint
and decodes bass, piano, drums and a melodic voice autoregressively over the
chart, using the model's rotary sliding-window forward path
(:meth:`accompanist.model.CausalModel.forward_cached`). The stub plays the same
role for gate-safe tests: it reads the chart it is given and emits chord-tone
parts with a swing feel, and it thins its comping when the performer is busy so
the responsiveness metric has something to measure. Both implement the same
:class:`BandAccompanist` call, so the evaluation code is unchanged whichever it
drives.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from accompanist.tokenizer import (
    MultiPartScore,
    Note,
    Token,
    Tokenizer,
    TokenizerConfig,
    TokenType,
    Vocabulary,
)

from .theory import Key, chord_pitch_classes

if TYPE_CHECKING:
    from .m2 import ExpectedChart

__all__ = [
    "BandAccompanist",
    "M2StubBand",
    "TrainedBand",
    "BandCheckpoint",
    "BAND_STUB_FORMAT",
    "BAND_MODEL_FORMAT",
    "DEFAULT_PART_NAMES",
    "PERFORMER_PART",
    "load_band_checkpoint",
    "save_band_stub_checkpoint",
]

BAND_STUB_FORMAT = "accompanist-m2-stub-v1"
# A trained multi-part checkpoint is the torch archive the training runner writes
# (the same format the M1 trained model uses); the M2 tokenizer config it carries
# (``part_names`` set) is what marks it as a band.
BAND_MODEL_FORMAT = "accompanist-model-v1"

# The fixed part order of the M2 layout (performer first; see the design). The
# performer is the input, so a band produces the accompaniment parts after it.
DEFAULT_PART_NAMES: tuple[str, ...] = ("performer", "bass", "piano", "drums", "melodic")
# The input part; the band emits every other part after it.
PERFORMER_PART = "performer"

# The de-degenerated decode rule the M2 (DEL5) scoring uses (see the decoder
# lever in reports/del5-m2-score.md). It is a general rule, not tuned to any
# chart or stimulus: the structural and rhythmic decisions (which parts and
# voices play, hold-vs-note, velocity and microtiming) are sampled from the
# model's own grammar-restricted distribution -- seeded, so a fixed seed
# reproduces the decode exactly -- rather than collapsed to the argmax, which
# drove the degenerate groove; the harmonically decisive pitch is still taken
# greedily so the chart harmony the grammar does not itself constrain is held
# (DEL5 criterion 1 stays a control); and every accompaniment part is kept above
# a minimum onset density so no part (the melodic voice in particular) is left
# near-silent.
DECODE_TEMPERATURE = 1.0
DECODE_TOP_K = 0  # 0 selects from the full grammar-restricted distribution
DECODE_SAMPLE_PITCH = False
DECODE_MIN_ONSETS_PER_BAR = 1.0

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


class TrainedBand:
    """Decodes the band parts from a trained multi-part (M2) transformer.

    The model is a next-token language model over the M2 multi-part stream (see
    the tokenizer's "Milestone 2" layout): at each grid tick the stream carries
    the bar/position scaffold, an anticipatory ``CHORD`` at each beat, a
    ``CHORUS`` at each bar, the performer's ``PART`` block, then the
    accompaniment parts in the fixed order ``bass, piano, drums, melodic`` --
    each a ``PART`` tag followed by its sounding voices (emit-only-sounding, so a
    silent voice or part produces no tokens).

    This adapter reproduces that stream. It fills in deterministically everything
    the chart fixes -- the ``BAR``/``POSITION`` scaffold, the ``CHORD`` for each
    beat and ``CHORUS`` for each bar (the known-future chart conditioning), and
    the given performer's ``PART`` block -- and asks the model only for the
    accompaniment: which parts play at a tick, which voices, and each voice's
    event (hold, or a note's pitch, velocity bin and microtiming). A
    grammar-constrained decode restricts the model's logits to the tokens the
    layout allows at each point, so the generated stream is always well-formed
    and decodes to grid-valid notes. :meth:`accompany_chart` returns only the
    accompaniment parts (the performer is dropped).

    The decode defaults to the de-degenerated rule the M2 (DEL5) scoring uses
    (:data:`DECODE_TEMPERATURE` and the constants beside it): the structural and
    rhythmic choices are sampled from the model's grammar-restricted distribution
    (``greedy=False``, seeded by ``seed`` so a fixed seed reproduces the decode),
    the pitch is still taken greedily unless ``sample_pitch`` is set so the chart
    harmony is held, and ``min_onsets_per_bar`` keeps every accompaniment part
    above a minimum onset density so no part collapses to near-silence. Setting
    ``greedy=True`` selects the original argmax decode for comparison; the floor
    applies in either mode (set ``min_onsets_per_bar=0`` to disable it).

    Decoding runs the model through its cached rotary sliding window
    (:meth:`~accompanist.model.CausalModel.forward_cached`), one token at a time,
    so no untrained absolute position is ever read and the same path the DEL3
    engine will use is exercised here. ``context_window`` bounds the cache to the
    trailing tokens the model is shown; it defaults to the training ``seq_len``
    recorded in the checkpoint. ``max_bars`` caps how many bars are decoded so the
    evaluation stays tractable on a long multi-chorus chart.
    """

    def __init__(
        self,
        net,
        config: TokenizerConfig,
        *,
        key: Key | None = None,
        max_seq_len: int,
        context_window: int | None = None,
        part_names: tuple[str, ...] | None = None,
        max_bars: int = 64,
        greedy: bool = False,
        temperature: float = DECODE_TEMPERATURE,
        top_k: int = DECODE_TOP_K,
        sample_pitch: bool = DECODE_SAMPLE_PITCH,
        min_onsets_per_bar: float = DECODE_MIN_ONSETS_PER_BAR,
        seed: int = 0,
    ) -> None:
        self.net = net
        self.config = config
        self.key = key
        self.max_seq_len = max_seq_len
        window = max_seq_len if context_window is None else int(context_window)
        self.context_window = max(1, min(window, max_seq_len))
        self.part_names = tuple(part_names or config.part_names or DEFAULT_PART_NAMES)
        if not self.part_names:
            raise ValueError("a trained band needs part_names")
        self.accompaniment_parts = tuple(p for p in self.part_names if p != PERFORMER_PART)
        self.max_bars = max(1, int(max_bars))
        self.greedy = greedy
        self.temperature = temperature
        self.top_k = int(top_k)
        self.sample_pitch = bool(sample_pitch)
        self.min_onsets_per_bar = float(min_onsets_per_bar)
        self.seed = seed
        self._vocab = Vocabulary(config)
        self._tokenizer = Tokenizer(config)
        self._ids = _type_to_ids(self._vocab)

    @property
    def floor_gap(self) -> int:
        """Max ticks a part may stay silent before the density floor forces a note.

        One onset per ``min_onsets_per_bar`` of a bar, expressed in grid steps; 0
        when the floor is disabled. Read as a property so changing
        ``min_onsets_per_bar`` after construction (as the eval entry point may)
        takes effect.
        """
        import math

        if self.min_onsets_per_bar <= 0:
            return 0
        return max(1, math.ceil(self.config.steps_per_bar / self.min_onsets_per_bar))

    def accompany_chart(
        self,
        chart: ExpectedChart,
        config: TokenizerConfig,
        performer: list[Note] | None = None,
    ) -> MultiPartScore:
        tokens = self._decode_stream(chart, performer or [])
        score = self._tokenizer.decode_parts(tokens)
        parts = {
            name: [self._clamp_onset(n) for n in notes]
            for name, notes in score.parts.items()
            if name != PERFORMER_PART
        }
        return MultiPartScore(parts=parts, chords=score.chords, choruses=score.choruses)

    @staticmethod
    def _clamp_onset(note: Note) -> Note:
        """Keep onsets non-negative.

        A sampled early-anticipation microtiming on the very first grid tick can
        push a note's realized start below zero; a real-time accompanist cannot
        play before the start, so such an onset is pinned to time zero (its end,
        at least one step later, is unaffected).
        """
        if note.start < 0.0:
            return replace(note, start=0.0)
        return note

    def _decode_stream(self, chart: ExpectedChart, performer: list[Note]) -> list[Token]:
        import torch

        c = self.config
        spb = c.steps_per_beat
        spbar = c.steps_per_bar
        num_voices = c.num_voices
        num_bars = max(1, min(self.max_bars, chart.total_bars))
        vocab = self._vocab
        ids = self._ids
        chord_label_set = set(c.chord_labels)
        performer_blocks = self._performer_blocks(performer)

        cache = self.net.new_cache(window=self.context_window)
        tokens: list[Token] = []
        state = {"logits": None}
        sampling = not self.greedy
        generator = None
        if sampling:
            generator = torch.Generator().manual_seed(self.seed)

        def feed(token_id: int) -> None:
            arr = torch.tensor([[token_id]], dtype=torch.long)
            logits, _ = self.net.forward_cached(arr, cache)
            state["logits"] = logits[0, -1, :]

        def emit(token: Token) -> None:
            tokens.append(token)
            feed(vocab.id_of(token))

        def pick(allowed: list[int], sample: bool) -> int:
            """Choose an id from the current logits without emitting it.

            ``sample`` false takes the argmax (greedy); true samples from the
            temperature-scaled, optionally top-k-restricted softmax of the allowed
            logits, using the seeded generator so the choice is reproducible.
            """
            logits = state["logits"]
            allowed_tensor = torch.tensor(allowed, dtype=torch.long)
            sub = logits.index_select(0, allowed_tensor)
            if not sample:
                return allowed[int(torch.argmax(sub))]
            temp = max(self.temperature, 1e-6)
            if self.top_k and 0 < self.top_k < len(allowed):
                top_values, top_idx = torch.topk(sub, self.top_k)
                probs = torch.softmax(top_values / temp, dim=-1)
                choice = int(top_idx[int(torch.multinomial(probs, 1, generator=generator))])
                return allowed[choice]
            probs = torch.softmax(sub / temp, dim=-1)
            return allowed[int(torch.multinomial(probs, 1, generator=generator))]

        def commit(token_id: int) -> None:
            tokens.append(vocab.token_of(token_id))
            feed(token_id)

        def choose(allowed: list[int], sample: bool) -> int:
            token_id = pick(allowed, sample)
            commit(token_id)
            return token_id

        def emit_event(force_note: bool) -> bool:
            """Emit one voice's event; force a note when the density floor bites.

            Returns whether a note (an onset) was emitted, so the caller can keep
            the per-part density floor. The harmonic pitch is greedy unless
            ``sample_pitch`` is set; velocity and microtiming follow the decode
            mode.
            """
            if force_note:
                commit(ids["note"])
                is_note = True
            else:
                is_note = choose([ids["hold"], ids["note"]], sampling) == ids["note"]
            if is_note:
                choose(ids[TokenType.PITCH], sampling and self.sample_pitch)
                choose(ids[TokenType.VELOCITY], sampling)
                choose(ids[TokenType.MICRO], sampling)
            return is_note

        last_onset: dict[str, int | None] = {p: None for p in self.accompaniment_parts}

        self.net.eval()
        with torch.no_grad():
            emit(Token(TokenType.BOS))
            for bar in range(num_bars):
                emit(Token(TokenType.BAR))
                chorus = chart.chorus_for_bar(bar)
                if 0 <= chorus < c.max_choruses:
                    emit(Token(TokenType.CHORUS, chorus))
                for p in range(spbar):
                    emit(Token(TokenType.POSITION, p))
                    step = bar * spbar + p
                    if step % spb == 0:
                        label = chart.label_for_bar(bar)
                        if label in chord_label_set:
                            emit(Token(TokenType.CHORD, label))
                    block = performer_blocks.get(step)
                    if block:
                        for tok in block:
                            emit(tok)
                    end_id = self._end_signal_id(bar, p, num_bars, spbar)
                    self._decode_band_region(
                        step,
                        num_voices,
                        end_id,
                        vocab,
                        sampling,
                        pick,
                        commit,
                        choose,
                        emit_event,
                        last_onset,
                    )
        return tokens

    def _decode_band_region(
        self,
        step,
        num_voices,
        end_id,
        vocab,
        sampling,
        pick,
        commit,
        choose,
        emit_event,
        last_onset,
    ) -> None:
        """Let the model generate one tick's accompaniment PART blocks.

        The model chooses, token by token under the layout grammar, which of the
        remaining accompaniment parts play (in the fixed order), which voices each
        plays, and each voice's event; the ``end_id`` option ends the tick and is
        not itself emitted (the next scaffold token, which equals it, follows).

        The per-part minimum-density floor keeps a part that has been silent for a
        whole bar from being skipped again: while such a part is still unplayed at
        this tick, ending the tick is disallowed and the part's first event is
        forced to a note, so no part (the melodic voice, last in the order, in
        particular) collapses to near-silence. A token budget bounds a
        pathological run so decoding always terminates.
        """
        part_id = {
            name: vocab.id_of(Token(TokenType.PART, name))
            for name in self.accompaniment_parts
        }
        voice_id = {v: vocab.id_of(Token(TokenType.VOICE, v)) for v in range(num_voices)}
        id_to_part = {pid: name for name, pid in part_id.items()}
        remaining = list(self.accompaniment_parts)
        current_part: str | None = None
        voices_used: set[int] = set()
        budget = (len(self.accompaniment_parts) + 1) * num_voices * 6 + 8
        gap = self.floor_gap

        def overdue(name: str) -> bool:
            if not gap:
                return False
            last = last_onset[name]
            return last is None or step - last >= gap

        def start_part(name: str) -> None:
            nonlocal current_part, voices_used, remaining
            remaining = remaining[remaining.index(name) + 1 :]
            current_part = name
            voices_used = set()
            # A part is emit-only-sounding, so it always has at least one voice.
            vpick = choose([voice_id[v] for v in range(num_voices)], sampling)
            voices_used.add(vocab.token_of(vpick).value)
            if emit_event(overdue(name)):
                last_onset[name] = step

        for _ in range(budget):
            pending = any(overdue(n) for n in remaining)
            if current_part is None:
                allowed = [part_id[n] for n in remaining]
                if not pending:
                    allowed = allowed + [end_id]
            else:
                allowed = [voice_id[v] for v in range(num_voices) if v not in voices_used]
                allowed += [part_id[n] for n in remaining]
                if not pending:
                    allowed.append(end_id)
            chosen = pick(allowed, sampling)
            if chosen == end_id:
                return
            commit(chosen)
            if chosen in id_to_part:
                start_part(id_to_part[chosen])
            else:
                voices_used.add(vocab.token_of(chosen).value)
                if emit_event(False) and current_part is not None:
                    last_onset[current_part] = step

    def _end_signal_id(self, bar: int, position: int, num_bars: int, spbar: int) -> int:
        """Id of the structural token that ends this tick's band region.

        The next scaffold token the decoder is about to force: the next
        ``POSITION`` within the bar, the next ``BAR``, or ``EOS`` at the end. The
        model selects it to signal "no more parts at this tick"; it is the same
        token the stream really continues with, so choosing it is in distribution.
        """
        if position < spbar - 1:
            tok = Token(TokenType.POSITION, position + 1)
        elif bar < num_bars - 1:
            tok = Token(TokenType.BAR)
        else:
            tok = Token(TokenType.EOS)
        return self._vocab.id_of(tok)

    def _performer_blocks(self, performer: list[Note]) -> dict[int, list[Token]]:
        """Map each grid step to the performer's ``PART`` block in the M2 layout.

        The performer is encoded as a one-part score with the same tokenizer, and
        its per-tick ``PART(performer) VOICE ... event`` block is read off so the
        decoder can force it into the stream before the model plays the band --
        the "accompaniment follows the performer" ordering the model was trained
        on. A step with no sounding performer voice has no entry (a rest).
        """
        if not performer or PERFORMER_PART not in self.part_names:
            return {}
        score = MultiPartScore(parts={PERFORMER_PART: list(performer)})
        stream = self._tokenizer.encode_parts(score)
        spbar = self.config.steps_per_bar
        blocks: dict[int, list[Token]] = {}
        bar_index = -1
        position = 0
        i = 0
        n = len(stream)
        while i < n:
            tok = stream[i]
            t = tok.type
            if t is TokenType.BAR:
                bar_index += 1
                i += 1
            elif t is TokenType.POSITION:
                position = tok.value
                i += 1
            elif t is TokenType.PART and tok.value == PERFORMER_PART:
                block = [tok]
                j = i + 1
                while j < n and stream[j].type not in (
                    TokenType.PART,
                    TokenType.POSITION,
                    TokenType.BAR,
                ):
                    block.append(stream[j])
                    j += 1
                step = max(bar_index, 0) * spbar + position
                blocks[step] = block
                i = j
            else:
                i += 1
        return blocks


def _type_to_ids(vocab: Vocabulary) -> dict:
    """Map each parameterised token type to its ids, plus the event-choice ids."""
    mapping: dict = {}
    for i in range(len(vocab)):
        tok = vocab.token_of(i)
        mapping.setdefault(tok.type, []).append(i)
    mapping["hold"] = vocab.id_of(Token(TokenType.HOLD))
    mapping["note"] = vocab.id_of(Token(TokenType.NOTE))
    return mapping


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
    """Load a multi-part (M2) checkpoint, dispatching on its format.

    A directory holds a JSON ``meta.json`` (the stub band,
    :data:`BAND_STUB_FORMAT`). A single file is a trained-model torch archive
    (:data:`BAND_MODEL_FORMAT`) written by the training runner whose tokenizer
    config carries ``part_names``; it loads as a :class:`TrainedBand`. Dispatching
    mirrors the M1 :func:`accompanist.eval.model.load_checkpoint`.
    """
    path = Path(path)
    if path.is_dir():
        meta_path = path / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"no checkpoint metadata at {meta_path}")
        return _load_stub_band(json.loads(meta_path.read_text()), path)
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    try:
        meta = json.loads(path.read_text())
    except (UnicodeDecodeError, ValueError):
        return _load_trained_band(path)
    return _load_stub_band(meta, path.parent, meta_path=path)


def _load_stub_band(
    meta: dict, base_dir: Path, meta_path: Path | None = None
) -> BandCheckpoint:
    fmt = meta.get("format")
    if fmt != BAND_STUB_FORMAT:
        raise NotImplementedError(
            f"unsupported M2 checkpoint format {fmt!r}; a directory checkpoint must be "
            f"{BAND_STUB_FORMAT!r}. A trained band is a torch file in {BAND_MODEL_FORMAT!r}."
        )
    config = _config_from_meta(meta)
    key = Key(**meta["key"]) if meta.get("key") else None
    model = M2StubBand(
        swing_offset=meta.get("swing_offset", 0.08),
        part_names=config.part_names or DEFAULT_PART_NAMES,
    )
    return BandCheckpoint(model=model, config=config, key=key, meta=meta, path=base_dir)


def _load_trained_band(path: Path) -> BandCheckpoint:
    """Load a trained multi-part band from a torch checkpoint (BAND_MODEL_FORMAT)."""
    import torch

    from accompanist.dataset import tokenizer_config_from_dict
    from accompanist.model import CausalModel, ModelConfig

    data = torch.load(str(path), map_location="cpu", weights_only=False)
    fmt = data.get("format")
    if fmt != BAND_MODEL_FORMAT:
        raise NotImplementedError(
            f"unsupported M2 checkpoint format {fmt!r}; a trained band is a torch "
            f"file in {BAND_MODEL_FORMAT!r}."
        )
    config = tokenizer_config_from_dict(data["tokenizer"])
    config = replace(
        config,
        part_names=tuple(config.part_names),
        chord_labels=tuple(config.chord_labels),
    )
    if not config.part_names:
        raise ValueError(
            "trained M2 band checkpoint has no part_names; it is a single-part "
            "(M1) model, not a band."
        )
    model_config = ModelConfig(**data["model"])
    net = CausalModel(model_config)
    net.load_state_dict(data["state_dict"])
    net.eval()
    key = Key(**data["key"]) if data.get("key") else None
    recorded = data.get("train_seq_len")
    context_window = int(recorded) if recorded else None
    model = TrainedBand(
        net,
        config,
        key=key,
        max_seq_len=model_config.max_seq_len,
        context_window=context_window,
        part_names=config.part_names,
    )
    meta = {k: v for k, v in data.items() if k not in ("state_dict", "optimizer")}
    meta.pop("torch_rng", None)
    meta.pop("python_rng", None)
    return BandCheckpoint(model=model, config=config, key=key, meta=meta, path=path.parent)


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
