"""Aebersold tier-0 audio transcription pipeline (DEL1 / DEL5).

This turns a split-stereo Jamey Aebersold play-along recording into the project
multi-part token format: beats and downbeats from the full mix (Beat This!),
a monophonic bass line from the left channel (torchcrepe, after a drum/transient
pre-filter), a polyphonic piano part from the right channel (basic-pitch), a
chord chart aligned to the detected bars, and the whole thing emitted as a
:class:`~accompanist.tokenizer.MultiPartScore`
over the band tokenizer vocabulary (see :mod:`accompanist.duet`).

Layering
--------
The audio toolchain (librosa, soundfile, torch, torchcrepe, beat_this,
basic_pitch) is heavy, pulls in native code and, for the models, large weight
files. None of it is imported at module load: every model call is a thin wrapper
that imports its backend lazily and accepts an injected callable, so the pure
signal/alignment/token code below is import-clean and testable in the gate on a
tiny synthetic fixture, with no network, no ``$DATA_DIR`` audio and no model
weights. The heavy run happens in ``scripts/transcribe_aebersold.py`` outside the
gate.

All models run on CPU here (``device='cpu'``), deliberately: a parallel task may
hold the MPS device for a training run and must not contend for unified memory.

LICENCE / privacy
-----------------
The Aebersold recordings are private research only, all rights reserved. This
module reads them but writes nothing itself; the pipeline script writes only
under ``$DATA_DIR/aebersold/derived/`` and never commits audio or anything
derived from it (transcriptions, tokens, features). Any report that uses these
numbers must say Aebersold data was used and must carry no audio bytes or
transcribed note content.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from accompanist.charts import NOTE_NAMES
from accompanist.duet import (
    band_tokenizer_config,
    clamp_pitches,
    fit_polyphony,
)
from accompanist.tokenizer import MultiPartScore, Note, TokenizerConfig

__all__ = [
    "CREPE_SR",
    "AebersoldTrack",
    "Tier0Track",
    "TNote",
    "load_tracks",
    "load_tier0_tracks",
    "load_tier1_tracks",
    "audio_path",
    "split_channels",
    "run_torchcrepe",
    "f0_to_notes",
    "hpss_harmonic",
    "prefilter_bass_channel",
    "transcribe_bass",
    "piano_events_to_notes",
    "transcribe_piano",
    "read_midi_notes_seconds",
    "detect_beats",
    "tempo_curve",
    "tempo_drift",
    "seconds_to_beats",
    "chord_to_pitch_classes",
    "to_band_chord_label",
    "chart_bar_labels",
    "chart_bar_cells",
    "anchor_chart_phase",
    "align_chart",
    "build_score",
    "onset_match",
    "best_offset",
    "bass_onset_metrics",
    "chord_tone_rate",
    "AnchorConfidence",
    "anchor_chart_phase_detail",
    "quality_gate",
    "QUALITY_MIN_RATE",
    "QUALITY_REVIEW_RATE",
    "QUALITY_MIN_JUDGED",
    "QUALITY_MAX_DRIFT",
]

# torchcrepe expects 16 kHz mono audio.
CREPE_SR = 16000


# ---------------------------------------------------------------------------
# A transcribed note, in seconds (the audio clock), before any beat mapping.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TNote:
    """One transcribed note on the audio clock.

    ``pitch`` is a MIDI note number, ``onset`` and ``offset`` are in seconds and
    ``velocity`` is 1-127. ``confidence`` is the model's confidence where it
    exposes one (torchcrepe periodicity, basic-pitch amplitude), else 1.0.
    """

    pitch: int
    onset: float
    offset: float
    velocity: int = 80
    confidence: float = 1.0


# ---------------------------------------------------------------------------
# Manifest / tier selection.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AebersoldTrack:
    """A manifest track (tier 0 or tier 1) as the manifest describes it."""

    file: str
    volume: int
    volume_title: str
    stereo_layout: str
    seconds: float
    why: tuple[str, ...]
    tiers: tuple[int, ...]
    filobass_id: str | None

    @property
    def is_split(self) -> bool:
        return self.stereo_layout == "split"

    @property
    def coverage_kind(self) -> str | None:
        for tag in self.why:
            if tag.startswith("coverage"):
                return tag.split("(")[0].split(":", 1)[-1].strip()
        return None


# Historical name for the track record, kept so existing callers keep working.
Tier0Track = AebersoldTrack


def _filobass_id(why: Sequence[str]) -> str | None:
    for tag in why:
        if tag.startswith("filobass:"):
            return tag.split(":", 1)[1]
    return None


def load_tracks(data_dir: str | Path, tier: int | None = None) -> list[AebersoldTrack]:
    """Manifest tracks, in manifest order, optionally filtered to one ``tier``.

    ``tier=None`` returns every track; an integer returns only the tracks the
    manifest marks with that tier (0 = the pipeline-validation set, 1 = the M2
    built-chart volumes).
    """
    manifest = json.loads(
        (Path(data_dir) / "aebersold" / "manifest.json").read_text()
    )
    out: list[AebersoldTrack] = []
    for t in manifest["tracks"]:
        tiers = t.get("tiers", [])
        if tier is not None and tier not in tiers:
            continue
        why = tuple(t.get("why", []))
        out.append(
            AebersoldTrack(
                file=t["file"],
                volume=t["volume"],
                volume_title=t.get("volume_title", ""),
                stereo_layout=t.get("stereo_layout", ""),
                seconds=float(t.get("seconds", 0.0)),
                why=why,
                tiers=tuple(tiers),
                filobass_id=_filobass_id(why),
            )
        )
    return out


def load_tier0_tracks(data_dir: str | Path) -> list[AebersoldTrack]:
    """Every track the manifest marks tier 0, in manifest order."""
    return load_tracks(data_dir, 0)


def load_tier1_tracks(data_dir: str | Path) -> list[AebersoldTrack]:
    """Every track the manifest marks tier 1, in manifest order.

    Tier 1 is the 129 split tracks of the M2 built-chart volumes (blues major
    and minor, ii-V, cycles, rhythm changes, modal); the chart for each is built
    from its volume form and key by ``scripts/build_aebersold_charts.py``.
    """
    return load_tracks(data_dir, 1)


def audio_path(data_dir: str | Path, track: AebersoldTrack) -> Path:
    return Path(data_dir) / "aebersold" / track.file


def track_stem(track: AebersoldTrack) -> str:
    """A filesystem-safe stem matching ``build_aebersold_charts`` chart names."""
    import re

    stem = f"vol{track.volume:03d}_{Path(track.file).stem}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)


# ---------------------------------------------------------------------------
# Channel layout.
# ---------------------------------------------------------------------------
def split_channels(audio: np.ndarray, layout: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(bass_channel, piano_channel, separated)`` for a decoded track.

    ``audio`` is ``(channels, samples)`` as ``librosa.load(mono=False)`` yields,
    or a 1-D mono array. On a ``split`` track the left channel is bass+drums and
    the right is piano+drums, so they are returned separately and ``separated`` is
    True. On any other layout (``mixed`` or mono) the parts are not channel
    separated, so both sides get the mono mix and ``separated`` is False; the
    caller records that bass/piano came from the same signal.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr, arr, False
    if arr.shape[0] < 2:
        mono = arr[0]
        return mono, mono, False
    left, right = arr[0], arr[1]
    if layout == "split":
        return left, right, True
    mono = arr.mean(axis=0)
    return mono, mono, False


# ---------------------------------------------------------------------------
# Bass: monophonic pitch (torchcrepe) -> notes.
# ---------------------------------------------------------------------------
def run_torchcrepe(
    audio: np.ndarray,
    sr: int,
    *,
    fmin: float = 41.0,
    fmax: float = 400.0,
    model: str = "tiny",
    hop_length: int = 160,
    batch_size: int = 512,
    predict_fn: Callable | None = None,
    resample_fn: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run torchcrepe on CPU and return ``(f0_hz, periodicity, times_s)``.

    Audio is resampled to :data:`CREPE_SR` first. ``predict_fn`` and
    ``resample_fn`` are injection points for the gate; the defaults import
    torchcrepe and librosa lazily.
    """
    if resample_fn is None:
        import librosa

        resample_fn = librosa.resample
    if sr != CREPE_SR:
        audio = resample_fn(np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=CREPE_SR)
    else:
        audio = np.asarray(audio, dtype=np.float32)

    if predict_fn is None:
        import torch
        import torchcrepe

        def predict_fn(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tensor = torch.tensor(a, dtype=torch.float32).unsqueeze(0)
            f0, pd = torchcrepe.predict(
                tensor,
                CREPE_SR,
                hop_length=hop_length,
                fmin=fmin,
                fmax=fmax,
                model=model,
                batch_size=batch_size,
                device="cpu",
                return_periodicity=True,
            )
            return f0[0].cpu().numpy(), pd[0].cpu().numpy()

    f0, periodicity = predict_fn(audio)
    f0 = np.asarray(f0, dtype=np.float64)
    periodicity = np.asarray(periodicity, dtype=np.float64)
    times = np.arange(len(f0)) * (hop_length / CREPE_SR)
    return f0, periodicity, times


def f0_to_notes(
    f0_hz: np.ndarray,
    periodicity: np.ndarray,
    times_s: np.ndarray,
    *,
    confidence_threshold: float = 0.5,
    min_duration_s: float = 0.05,
    max_gap_s: float = 0.03,
    semitone_jump: float = 0.8,
) -> list[TNote]:
    """Segment a monophonic f0 track into notes.

    A note runs while periodicity stays above ``confidence_threshold`` and the
    rounded MIDI pitch does not change by more than ``semitone_jump`` from the
    note's reference pitch; short gaps up to ``max_gap_s`` are bridged. Segments
    shorter than ``min_duration_s`` are dropped. The emitted pitch is the median
    (rounded) MIDI pitch of the segment and the velocity scales with its mean
    periodicity.
    """
    f0_hz = np.asarray(f0_hz, dtype=np.float64)
    periodicity = np.asarray(periodicity, dtype=np.float64)
    times_s = np.asarray(times_s, dtype=np.float64)
    n = len(f0_hz)
    if n == 0:
        return []

    with np.errstate(divide="ignore", invalid="ignore"):
        midi = 69.0 + 12.0 * np.log2(np.where(f0_hz > 0, f0_hz, np.nan) / 440.0)

    voiced = (periodicity >= confidence_threshold) & np.isfinite(midi)
    hop = float(np.median(np.diff(times_s))) if n > 1 else 0.01
    max_gap_frames = max(0, int(round(max_gap_s / hop)))

    notes: list[TNote] = []
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        ref = midi[i]
        start = i
        pitches = [midi[i]]
        confs = [periodicity[i]]
        gap = 0
        j = i + 1
        last_voiced = i
        while j < n:
            if voiced[j] and abs(midi[j] - ref) <= semitone_jump:
                pitches.append(midi[j])
                confs.append(periodicity[j])
                ref = 0.5 * ref + 0.5 * midi[j]
                last_voiced = j
                gap = 0
            else:
                gap += 1
                if gap > max_gap_frames:
                    break
            j += 1
        onset = float(times_s[start])
        offset = float(times_s[last_voiced] + hop)
        if offset - onset >= min_duration_s:
            pitch = int(round(float(np.median(pitches))))
            vel = int(max(1, min(127, round(float(np.mean(confs)) * 127))))
            notes.append(TNote(pitch=pitch, onset=onset, offset=offset, velocity=vel,
                               confidence=float(np.mean(confs))))
        i = max(last_voiced + 1, start + 1)
    return notes


# ---------------------------------------------------------------------------
# Bass channel pre-filter: suppress drum/transient bleed before pitch tracking.
# ---------------------------------------------------------------------------
# On a split Aebersold track the bass channel is bass + drums, so kick and snare
# transients leak into the monophonic pitch tracker (torchcrepe) and pull it off
# the bass note or suppress it entirely -- the dominant cause of low bass
# chord-tone agreement in the tier-1 quality gate. Harmonic/percussive source
# separation by median filtering (Fitzgerald 2010) splits a magnitude
# spectrogram into a horizontal (sustained, pitched) part and a vertical
# (broadband, transient) part: a time-axis median passes steady tones and a
# frequency-axis median passes transient bursts. The bass is the harmonic part,
# so keeping it and masking out the percussive part leaves the pitch tracker a
# clean sustained line. This is the bass analogue of the piano drum-bleed filter
# (issue55): same separation, but the harmonic part is kept for pitch rather than
# the percussive part discarded for chords. It is pure NumPy (SciPy only for a
# fast median, with a NumPy fallback), deterministic and CPU-only.


def _hann_window(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def _stft(y: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    """Short-time Fourier transform, ``(n_frames, n_bins)``, centred (reflect pad)."""
    y = np.asarray(y, dtype=np.float64)
    win = _hann_window(n_fft)
    pad = n_fft // 2
    yp = np.pad(y, pad, mode="reflect") if len(y) > pad else np.pad(y, (pad, pad))
    if len(yp) < n_fft:
        yp = np.pad(yp, (0, n_fft - len(yp)))
    n_frames = 1 + (len(yp) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return np.fft.rfft(yp[idx] * win[None, :], axis=1)


def _istft(S: np.ndarray, n_fft: int, hop_length: int, length: int) -> np.ndarray:
    """Inverse of :func:`_stft` by windowed overlap-add, trimmed to ``length``."""
    win = _hann_window(n_fft)
    frames = np.fft.irfft(S, n=n_fft, axis=1)
    n_frames = frames.shape[0]
    expected = n_fft + hop_length * (n_frames - 1)
    out = np.zeros(expected)
    wsum = np.zeros(expected)
    w2 = win * win
    for i in range(n_frames):
        s = i * hop_length
        out[s:s + n_fft] += frames[i] * win
        wsum[s:s + n_fft] += w2
    nz = wsum > 1e-8
    out[nz] /= wsum[nz]
    pad = n_fft // 2
    out = out[pad:pad + length]
    if len(out) < length:
        out = np.pad(out, (0, length - len(out)))
    return out


def _median_filter_axis(x: np.ndarray, size: int, axis: int) -> np.ndarray:
    """1-D median filter of length ``size`` along ``axis`` (reflect boundary)."""
    if size <= 1:
        return x
    try:
        from scipy.ndimage import median_filter

        footprint = [1] * x.ndim
        footprint[axis] = size
        return median_filter(x, size=tuple(footprint), mode="reflect")
    except Exception:  # noqa: BLE001 -- SciPy missing: slower NumPy fallback.
        pad = [(0, 0)] * x.ndim
        pad[axis] = (size // 2, size - size // 2 - 1)
        xp = np.pad(x, pad, mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(xp, size, axis=axis)
        return np.median(windows, axis=-1)


def hpss_harmonic(
    audio: np.ndarray,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    kernel: int = 31,
    power: float = 2.0,
    stft_fn: Callable | None = None,
    istft_fn: Callable | None = None,
) -> np.ndarray:
    """Return the harmonic (sustained, pitched) component of ``audio``.

    A soft Wiener mask from a time-axis median (harmonic enhancer) and a
    frequency-axis median (percussive enhancer) of the magnitude spectrogram
    keeps the pitched energy and attenuates broadband transients. ``kernel`` is
    the median length on both axes; ``power`` sharpens the mask. ``stft_fn`` /
    ``istft_fn`` are injection points for tests. Deterministic, CPU-only.
    """
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size < 2:
        return audio.astype(np.float32)
    stft = stft_fn or _stft
    istft = istft_fn or _istft
    spec = stft(audio, n_fft, hop_length)
    mag = np.abs(spec)
    harmonic = _median_filter_axis(mag, kernel, axis=0)
    percussive = _median_filter_axis(mag, kernel, axis=1)
    hp = harmonic ** power
    pp = percussive ** power
    mask = hp / (hp + pp + 1e-10)
    return istft(spec * mask, n_fft, hop_length, audio.shape[0]).astype(np.float32)


def prefilter_bass_channel(
    audio: np.ndarray,
    sr: int,
    *,
    n_fft: int = 2048,
    hop_length: int = 256,
    kernel: int = 31,
    power: float = 2.0,
    **kwargs,
) -> np.ndarray:
    """Suppress drum/transient bleed on the bass channel before pitch tracking.

    Keeps the harmonic component (:func:`hpss_harmonic`) so kick/snare transients
    no longer pull torchcrepe off the sustained bass note. The defaults assume a
    16 kHz signal (torchcrepe's rate): a 2048-sample window (good low-frequency
    resolution for the bass register) hopped every 256 samples, with a 31-frame
    (~0.5 s) median on time and a 31-bin median on frequency. ``sr`` is accepted
    for a consistent ``(audio, sr)`` signature and is otherwise unused here.
    Deterministic and CPU-only.
    """
    del sr  # the frame parameters, not an absolute rate, set the separation.
    return hpss_harmonic(
        audio, n_fft=n_fft, hop_length=hop_length, kernel=kernel, power=power, **kwargs
    )


def transcribe_bass(
    audio: np.ndarray,
    sr: int,
    *,
    prefilter: bool = False,
    prefilter_fn: Callable | None = None,
    **kwargs,
) -> list[TNote]:
    """Transcribe a monophonic bass line from a mono signal.

    With ``prefilter`` the bass channel passes through a drum/transient
    suppressor (:func:`prefilter_bass_channel`, or an injected ``prefilter_fn``)
    before torchcrepe, so percussive bleed no longer corrupts the pitch track.
    """
    run_kwargs = {
        k: kwargs.pop(k)
        for k in ("fmin", "fmax", "model", "hop_length", "batch_size", "predict_fn", "resample_fn")
        if k in kwargs
    }
    if prefilter:
        pf = prefilter_fn or prefilter_bass_channel
        audio = pf(audio, sr)
    f0, pd, times = run_torchcrepe(audio, sr, **run_kwargs)
    return f0_to_notes(f0, pd, times, **kwargs)


# ---------------------------------------------------------------------------
# Piano: polyphonic transcription (basic-pitch) -> notes.
# ---------------------------------------------------------------------------
def piano_events_to_notes(events: Sequence) -> list[TNote]:
    """Convert basic-pitch note events to :class:`TNote` records.

    Each event is ``(start_s, end_s, pitch_midi, amplitude, pitch_bends)`` as
    ``basic_pitch.inference.predict`` returns.
    """
    notes: list[TNote] = []
    for ev in events:
        start, end, pitch = float(ev[0]), float(ev[1]), int(ev[2])
        amp = float(ev[3]) if len(ev) > 3 else 0.6
        vel = int(max(1, min(127, round(amp * 127))))
        if end <= start:
            end = start + 1e-3
        notes.append(TNote(pitch=pitch, onset=start, offset=end, velocity=vel,
                           confidence=min(1.0, max(0.0, amp))))
    notes.sort(key=lambda x: (x.onset, x.pitch))
    return notes


def transcribe_piano(
    wav_path: str | Path,
    *,
    model=None,
    predict_fn: Callable | None = None,
) -> list[TNote]:
    """Transcribe polyphonic piano from a wav file via basic-pitch (ONNX, CPU).

    ``predict_fn`` lets the gate inject a stub; the default imports basic-pitch
    and loads its ICASSP-2022 ONNX model (no TensorFlow).
    """
    if predict_fn is None:
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch.inference import Model, predict

        if model is None:
            model = Model(build_icassp_2022_model_path(FilenameSuffix.onnx))

        def predict_fn(path: str):
            _, _, events = predict(str(path), model)
            return events

    return piano_events_to_notes(predict_fn(str(wav_path)))


# ---------------------------------------------------------------------------
# Beats / downbeats / tempo (Beat This!).
# ---------------------------------------------------------------------------
def read_midi_notes_seconds(path: str | Path) -> list[TNote]:
    """Read a MIDI file into notes on the absolute-seconds clock.

    Uses the file's own tempo map (so a file whose tempo is set to make MIDI
    time equal audio time, as FiloBass's fully-aligned bass MIDI is, yields real
    seconds). Needs only mido, so it is gate-safe.
    """
    import mido

    mid = mido.MidiFile(str(path))
    tempo = 500000
    abs_time = 0.0
    open_notes: dict[tuple[int, int], tuple[float, int]] = {}
    notes: list[TNote] = []
    for msg in mido.merge_tracks(mid.tracks):
        abs_time += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            open_notes[(msg.channel, msg.note)] = (abs_time, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            start = open_notes.pop((msg.channel, msg.note), None)
            if start is not None:
                notes.append(
                    TNote(pitch=msg.note, onset=start[0],
                          offset=max(abs_time, start[0] + 1e-3), velocity=start[1])
                )
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


def detect_beats(
    path: str | Path,
    *,
    file2beats: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(beats_s, downbeats_s)`` from Beat This! File2Beats on CPU.

    ``dbn=False`` (the fast post-processor), per task scope. ``file2beats`` is an
    injection point for the gate.
    """
    if file2beats is None:
        from beat_this.inference import File2Beats

        file2beats = File2Beats(device="cpu", dbn=False)
    beats, downbeats = file2beats(str(path))
    return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)


def tempo_curve(beats_s: Sequence[float]) -> list[tuple[float, float]]:
    """Instantaneous tempo as ``(time_s, bpm)`` points, one per beat interval."""
    beats = np.asarray(beats_s, dtype=np.float64)
    if len(beats) < 2:
        return []
    out: list[tuple[float, float]] = []
    for a, b in zip(beats[:-1], beats[1:], strict=False):
        dt = b - a
        if dt > 1e-6:
            out.append((float(a), 60.0 / dt))
    return out


def tempo_drift(beats_s: Sequence[float]) -> dict:
    """Mean tempo, spread and a linear drift (bpm per minute) from the beats."""
    curve = tempo_curve(beats_s)
    if not curve:
        return {"mean_bpm": None, "median_bpm": None, "iqr_bpm": None,
                "drift_bpm_per_min": None, "n_beats": len(beats_s)}
    t = np.array([c[0] for c in curve])
    bpm = np.array([c[1] for c in curve])
    # Robust slope from a least-squares fit of bpm against time in minutes.
    slope = None
    if len(t) >= 2 and np.ptp(t) > 1e-6:
        slope = float(np.polyfit(t / 60.0, bpm, 1)[0])
    q75, q25 = np.percentile(bpm, [75, 25])
    return {
        "mean_bpm": float(np.mean(bpm)),
        "median_bpm": float(np.median(bpm)),
        "iqr_bpm": float(q75 - q25),
        "drift_bpm_per_min": slope,
        "n_beats": int(len(beats_s)),
    }


def seconds_to_beats(times_s, beats_s: Sequence[float]) -> np.ndarray:
    """Map audio seconds to continuous beat positions using the detected beats.

    Beat ``k`` sits at ``beats_s[k]``; times between beats interpolate linearly,
    and times outside the beat grid extrapolate with the nearest beat interval.
    Accepts a scalar or an array and returns an array.
    """
    beats = np.asarray(beats_s, dtype=np.float64)
    scalar_input = np.isscalar(times_s) or (np.ndim(times_s) == 0)
    times = np.atleast_1d(np.asarray(times_s, dtype=np.float64))
    if len(beats) < 2:
        step = 0.5
        origin = beats[0] if len(beats) == 1 else 0.0
        out = (times - origin) / step
        return float(out[0]) if scalar_input else out
    idx = np.arange(len(beats), dtype=np.float64)
    first_dt = beats[1] - beats[0]
    last_dt = beats[-1] - beats[-2]
    out = np.interp(times, beats, idx)
    before = times < beats[0]
    after = times > beats[-1]
    if first_dt > 1e-6:
        out[before] = (times[before] - beats[0]) / first_dt
    if last_dt > 1e-6:
        out[after] = (len(beats) - 1) + (times[after] - beats[-1]) / last_dt
    return float(out[0]) if scalar_input else out


# ---------------------------------------------------------------------------
# Chord labels -> pitch classes.
# ---------------------------------------------------------------------------
_ROOT_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4,
    "E#": 5, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
    "A#": 10, "Bb": 10, "B": 11, "Cb": 11, "B#": 0,
}

# Chord-tone intervals above the root. Keys are matched longest-first against a
# quality string so "maj7" wins over "maj" and "m7b5" over "m7".
_QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj7": (0, 4, 7, 11), "maj9": (0, 4, 7, 11, 2), "maj13": (0, 4, 7, 11, 9),
    "maj": (0, 4, 7), "m7b5": (0, 3, 6, 10), "m7": (0, 3, 7, 10),
    "m9": (0, 3, 7, 10, 2), "m11": (0, 3, 7, 10, 5), "m6": (0, 3, 7, 9),
    "mmaj7": (0, 3, 7, 11), "min": (0, 3, 7), "dim7": (0, 3, 6, 9),
    "dim": (0, 3, 6), "aug": (0, 4, 8), "sus4": (0, 5, 7), "sus2": (0, 2, 7),
    "sus": (0, 5, 7), "6": (0, 4, 7, 9), "69": (0, 4, 7, 9, 2),
    "7b9": (0, 4, 7, 10, 1), "7#9": (0, 4, 7, 10, 3), "7#11": (0, 4, 7, 10, 6),
    "7b5": (0, 4, 6, 10), "7#5": (0, 4, 8, 10), "7alt": (0, 4, 10),
    "9": (0, 4, 7, 10, 2), "11": (0, 4, 7, 10, 5), "13": (0, 4, 7, 10, 9),
    "7": (0, 4, 7, 10), "5": (0, 7),
}


def chord_to_pitch_classes(label: str | None) -> frozenset[int] | None:
    """Pitch-class set of a chord label (``"Bb7"``, ``"Ebm7"``, ...), or None.

    The root is the leading note name (sharp or flat); the rest is the quality,
    matched against the longest known suffix. ``"m"`` alone and a bare root are
    both handled. An empty or unparseable label returns ``None``.
    """
    if not label:
        return None
    text = label.strip()
    root = None
    for length in (2, 1):
        if text[:length] in _ROOT_PC:
            root = _ROOT_PC[text[:length]]
            quality = text[length:]
            break
    if root is None:
        return None
    # Drop a slash bass; it does not change the chord's tones for this purpose.
    quality = quality.split("/", 1)[0].strip()
    if quality in ("m", "-"):
        intervals: tuple[int, ...] = (0, 3, 7)
    elif quality == "":
        intervals = (0, 4, 7)
    else:
        intervals = None
        for key in sorted(_QUALITY_INTERVALS, key=len, reverse=True):
            if quality.startswith(key):
                intervals = _QUALITY_INTERVALS[key]
                break
        if intervals is None:
            # Minor if it opens with a lone "m"/"-", else a plain triad.
            intervals = (0, 3, 7) if quality[:1] in ("m", "-") else (0, 4, 7)
    return frozenset((root + iv) % 12 for iv in intervals)


# Chord qualities the band ``CHORD`` vocabulary carries (see duet._CHORD_QUALITIES).
_BAND_QUALITIES = {
    "", "6", "7", "m", "m6", "m7", "m7b5", "maj7", "dim", "dim7", "aug", "sus4",
}


def to_band_chord_label(label: str | None) -> str | None:
    """Reduce an arbitrary chord label to one in the band ``CHORD`` vocabulary.

    The band tokenizer only carries a fixed set of qualities (see
    :func:`accompanist.duet.band_chord_labels`), so a chart chord with an
    extended quality (``"C7b9"``, ``"Fmaj9"``, ``"Bb13"``) must be mapped to the
    nearest representable one before it becomes a ``CHORD`` token. The root is
    re-spelled with the flat names the vocabulary uses. Returns ``None`` for an
    unparseable label so the caller can drop it.
    """
    if not label:
        return None
    text = label.strip()
    root_pc = None
    for length in (2, 1):
        if text[:length] in _ROOT_PC:
            root_pc = _ROOT_PC[text[:length]]
            quality = text[length:]
            break
    if root_pc is None:
        return None
    quality = quality.split("/", 1)[0].strip()
    band_q = _reduce_quality(quality)
    return f"{NOTE_NAMES[root_pc]}{band_q}"


def _reduce_quality(q: str) -> str:
    if q in _BAND_QUALITIES:
        return q
    if q == "" or q in ("M", "maj"):
        return "" if q == "" else "maj7"
    if q.startswith("maj") or q.startswith("M"):
        return "maj7"
    if "m7b5" in q or "min7b5" in q or q.startswith("ø") or "half" in q:
        return "m7b5"
    if q.startswith("dim7") or q in ("o7", "°7"):
        return "dim7"
    if q.startswith("dim") or q.startswith("o") or q.startswith("°"):
        return "dim"
    if q.startswith("aug") or q.startswith("+"):
        return "aug"
    if q.startswith("sus"):
        return "sus4"
    if q[:1] in ("m", "-"):
        if q[:2] in ("m6", "-6"):
            return "m6"
        return "m7"
    if q[:1] == "6":
        return "6"
    # Everything else (dominant extensions, altered, 9/11/13) collapses to 7.
    return "7"


# ---------------------------------------------------------------------------
# Chart -> bar alignment.
# ---------------------------------------------------------------------------
def _as_cell(entry: object) -> list[str] | None:
    """Normalise one chart bar entry to a list of sub-bar chord labels.

    A bar entry is either a single chord label (one chord for the whole bar) or
    a list of chord labels that subdivide the bar evenly (the sub-bar harmonic
    rhythm the complex built forms need). ``None`` or an empty entry means the
    bar cannot be labelled.
    """
    if entry is None:
        return None
    if isinstance(entry, (list, tuple)):
        cell = [str(c) for c in entry if c]
        return cell or None
    text = str(entry)
    return [text] if text else None


def chart_bar_cells(chart_doc: dict, n_bars: int) -> list[list[str] | None]:
    """Per-bar sub-bar chord cells from a derived chart JSON document.

    Like :func:`chart_bar_labels` but each detected bar is a *cell*: a list of
    one or more chord labels evenly subdividing the bar. A single-chord bar is a
    one-element cell; a bar whose built form changes harmony mid-bar (a
    turnaround, a ii-V inside the bar) is a two-or-more-element cell. The chart's
    one-chorus progression is repeated across the choruses; cycling play-alongs
    advance one key per chorus. A bar the chart cannot label is ``None``.
    """
    chart = chart_doc.get("chart")
    if not isinstance(chart, dict):
        return [None] * n_bars

    # FiloBass charts store the full per-measure progression plus a period. The
    # built forms, not FiloBass, are what this upgrade re-times, so a FiloBass
    # measure keeps its downbeat chord (one cell per bar) as before.
    if "measures" in chart:
        measures = [m[0] if m else None for m in chart["measures"]]
        period = chart_doc.get("bars_per_chorus") or len(measures)
        one_chorus = measures[:period] if period else measures
        if not one_chorus:
            return [None] * n_bars
        return [_as_cell(one_chorus[b % len(one_chorus)]) for b in range(n_bars)]

    # Coverage / volume-form charts: a single-key bar list or a 12-key cycling
    # form. A bar entry may be a single label or a list of sub-bar labels.
    if chart.get("cycling") or "keys" in chart:
        keys = chart.get("keys", {})
        key_order = list(keys.keys())
        if not key_order:
            return [None] * n_bars
        per_key = {k: list(v) for k, v in keys.items()}
        bpc = len(per_key[key_order[0]])
        cells: list[list[str] | None] = []
        for b in range(n_bars):
            chorus = b // bpc if bpc else 0
            key = key_order[chorus % len(key_order)]
            cells.append(_as_cell(per_key[key][b % bpc]))
        return cells

    bars = chart.get("bars")
    if bars:
        return [_as_cell(bars[b % len(bars)]) for b in range(n_bars)]
    return [None] * n_bars


def chart_bar_labels(chart_doc: dict, n_bars: int) -> list[str | None]:
    """A per-bar chord-label sequence from a derived chart JSON document.

    The returned list has ``n_bars`` entries, one representative label per
    detected bar (the chord sounding on the bar's downbeat), formed by repeating
    the chart's one-chorus progression. A bar the chart cannot label is ``None``.
    Sub-bar harmony (a bar with more than one chord) is carried by
    :func:`chart_bar_cells`; this keeps one label per bar for callers that want a
    flat chord-per-bar view.
    """
    return [cell[0] if cell else None for cell in chart_bar_cells(chart_doc, n_bars)]


def anchor_chart_phase(
    chart_doc: dict,
    downbeats_s: Sequence[float],
    beats_s: Sequence[float],
    bass: Sequence[TNote],
    piano: Sequence[TNote] | None = None,
    *,
    max_intro_bars: int = 4,
    min_improvement: float = 0.02,
    beats_per_bar: int = 4,
) -> int:
    """Index of the detected downbeat where chorus 1 begins (count-in/intro skip).

    Aebersold tracks open with a drummer's count-in (usually one or two bars)
    before the rhythm section states chorus 1, so detected downbeat 0 sits ahead
    of the chart and the chart is a bar or two out of phase. The bass states the
    chord root on each bar, so the correct anchor is the small bar shift whose
    chart chords best agree with the transcribed bass. Each candidate anchor in
    ``0..max_intro_bars`` aligns the chart (:func:`align_chart`) and is scored by
    the bass chord-tone rate (:func:`chord_tone_rate`); a non-zero shift is taken
    only when it beats no shift by at least ``min_improvement``, and ties go to
    the smallest shift, so a track with no clear count-in keeps anchor 0.

    Falls back to the piano when no bass was transcribed. Returns 0 for a chart
    with no chorus length (nothing to phase-align against), fewer than two
    downbeats, or no harmonic evidence. See :func:`anchor_chart_phase_detail` for
    the chosen anchor's confidence signal.
    """
    return anchor_chart_phase_detail(
        chart_doc, downbeats_s, beats_s, bass, piano,
        max_intro_bars=max_intro_bars, min_improvement=min_improvement,
        beats_per_bar=beats_per_bar,
    ).anchor


@dataclass(frozen=True)
class AnchorConfidence:
    """The chosen count-in/intro anchor and how confidently it was chosen.

    ``anchor`` is the detected-downbeat index where chorus 1 begins (the return
    of :func:`anchor_chart_phase`). ``rate`` is the harmony part's chord-tone
    agreement with the aligned chart at that anchor (``None`` when nothing could
    be judged); ``base_rate`` is the agreement at anchor 0. ``margin`` is how
    clearly the chosen anchor beats the best competing candidate shift (``rate``
    minus the best other candidate's rate; ``None`` when there is only one
    candidate). ``judged`` counts the harmony onsets a chord could judge at the
    chosen anchor, and ``source`` is the part the anchor was scored on
    (``"bass"``, ``"piano"`` or ``"none"``). A high ``rate`` means the
    transcription agrees with the chart (good transcription, correct phase); a
    low ``rate`` means weak transcription or a mis-built/mis-phased chart.
    """

    anchor: int
    rate: float | None
    base_rate: float | None
    margin: float | None
    judged: int
    source: str


def anchor_chart_phase_detail(
    chart_doc: dict,
    downbeats_s: Sequence[float],
    beats_s: Sequence[float],
    bass: Sequence[TNote],
    piano: Sequence[TNote] | None = None,
    *,
    max_intro_bars: int = 4,
    min_improvement: float = 0.02,
    beats_per_bar: int = 4,
) -> AnchorConfidence:
    """Choose the count-in/intro anchor and report its confidence.

    Same selection rule as :func:`anchor_chart_phase` (the small bar shift whose
    chart best agrees with the transcribed bass, piano as the fallback), but
    returns an :class:`AnchorConfidence` carrying the chord-tone agreement at the
    chosen anchor, the agreement at no shift, the margin over the best competing
    shift and the number of onsets judged. This is the per-track
    anchor-confidence signal the tier-1 quality gate reads.
    """
    bpc = chart_doc.get("bars_per_chorus")
    downbeats = np.asarray(downbeats_s, dtype=np.float64)
    n = len(downbeats)
    use_bass = bool(bass)
    harmony = list(bass) if use_bass else list(piano or [])
    source = "bass" if use_bass else ("piano" if harmony else "none")
    if not bpc or n < 2 or not harmony:
        return AnchorConfidence(
            anchor=0, rate=None, base_rate=None, margin=None, judged=0, source=source
        )

    def score(anchor: int) -> tuple[float, int]:
        al = align_chart(chart_doc, downbeats, beats_s,
                         beats_per_bar=beats_per_bar, anchor_bar=anchor)
        ct = chord_tone_rate(harmony, beats_s, al)
        rate = ct["rate"] if ct["rate"] is not None else 0.0
        return rate, ct["judged"]

    kmax = min(int(max_intro_bars), n - 1)
    rates: dict[int, float] = {}
    judged: dict[int, int] = {}
    for anchor in range(0, kmax + 1):
        rates[anchor], judged[anchor] = score(anchor)
    base = rates[0]
    best_anchor, best_rate = 0, base
    for anchor in range(1, kmax + 1):
        r = rates[anchor]
        if r > best_rate + 1e-9 and r >= base + min_improvement:
            best_anchor, best_rate = anchor, r

    others = [r for a, r in rates.items() if a != best_anchor]
    margin = (best_rate - max(others)) if others else None
    return AnchorConfidence(
        anchor=best_anchor,
        rate=best_rate,
        base_rate=base,
        margin=margin,
        judged=judged[best_anchor],
        source=source,
    )


@dataclass
class ChartAlignment:
    """A chart aligned to detected bars.

    ``anchor_bar`` is the index of the detected downbeat taken as the first bar
    of chorus 1: detected downbeats before it are the count-in/intro and carry
    no chart label (see :func:`anchor_chart_phase`).
    """

    bar_labels: list[str | None]
    bars_per_chorus: int | None
    n_bars: int
    downbeat_beats: list[int]
    choruses: dict[int, int] = field(default_factory=dict)
    anchor_bar: int = 0
    bar_cells: list[list[str] | None] = field(default_factory=list)
    beats_per_bar: int = 4

    def chord_at_beat(self, beat: float) -> frozenset[int] | None:
        bpb = self.beats_per_bar or 4
        bar = int(beat // bpb)
        cells = self.bar_cells or [
            [label] if label else None for label in self.bar_labels
        ]
        if not (0 <= bar < len(cells)):
            return None
        cell = cells[bar]
        if not cell:
            return None
        # Sub-bar harmonic rhythm: the bar's chords divide it evenly, so the
        # chord in force at this beat is picked by the fractional position
        # through the bar (0 for the downbeat chord, up to the last sub-bar one).
        frac = (beat / bpb) - bar
        if frac < 0.0:
            frac = 0.0
        idx = min(int(frac * len(cell)), len(cell) - 1)
        return chord_to_pitch_classes(cell[idx])


def align_chart(
    chart_doc: dict,
    downbeats_s: Sequence[float],
    beats_s: Sequence[float],
    *,
    beats_per_bar: int = 4,
    anchor_bar: int = 0,
) -> ChartAlignment:
    """Align a derived chart to the detected downbeats.

    Chorus 1 opens at the detected downbeat ``anchor_bar`` (the first musically
    strong downbeat from :func:`anchor_chart_phase`, default 0), so the
    count-in/intro downbeats before it carry no chart label. From the anchor on,
    each detected downbeat opens a bar and the chart's one-chorus progression is
    repeated across the bars and labelled per bar. The returned alignment also
    carries the integer beat index of each downbeat and a chorus number per bar
    (counted from the anchor), ready for the tokenizer's ``CHORD`` / ``CHORUS``
    tokens. A bar whose built form changes harmony mid-bar carries a multi-chord
    cell (see :func:`chart_bar_cells`), so the alignment keeps both the per-bar
    downbeat label and the full sub-bar cells.
    """
    downbeats = np.asarray(downbeats_s, dtype=np.float64)
    n_bars = len(downbeats)
    anchor = max(0, min(int(anchor_bar), n_bars))
    form_cells = chart_bar_cells(chart_doc, n_bars - anchor)
    bar_cells: list[list[str] | None] = [None] * anchor + form_cells
    bar_labels: list[str | None] = [cell[0] if cell else None for cell in bar_cells]
    bpc = chart_doc.get("bars_per_chorus")
    downbeat_beats = [int(round(x)) for x in seconds_to_beats(downbeats, beats_s)] if n_bars else []
    choruses: dict[int, int] = {}
    if bpc:
        for b in range(anchor, n_bars):
            choruses[b] = (b - anchor) // bpc
    return ChartAlignment(
        bar_labels=bar_labels,
        bars_per_chorus=bpc,
        n_bars=n_bars,
        downbeat_beats=downbeat_beats,
        choruses=choruses,
        anchor_bar=anchor,
        bar_cells=bar_cells,
        beats_per_bar=beats_per_bar,
    )


# ---------------------------------------------------------------------------
# Token emission (project multi-part / band format).
# ---------------------------------------------------------------------------
def _tnotes_to_beat_notes(
    tnotes: Sequence[TNote],
    beats_s: Sequence[float],
    config: TokenizerConfig,
) -> list[Note]:
    """Convert transcribed notes (seconds) to tokenizer notes (beats)."""
    if not tnotes:
        return []
    onsets = seconds_to_beats([n.onset for n in tnotes], beats_s)
    offsets = seconds_to_beats([n.offset for n in tnotes], beats_s)
    notes: list[Note] = []
    for tn, start, end in zip(tnotes, onsets, offsets, strict=False):
        if end <= start:
            end = start + config.step_in_beats
        notes.append(Note(pitch=tn.pitch, velocity=tn.velocity, start=float(start), end=float(end)))
    return clamp_pitches(notes, config)


def build_score(
    bass: Sequence[TNote],
    piano: Sequence[TNote],
    beats_s: Sequence[float],
    alignment: ChartAlignment,
    *,
    config: TokenizerConfig | None = None,
) -> tuple[MultiPartScore, TokenizerConfig]:
    """Build a band :class:`MultiPartScore` from the transcribed parts and chart.

    Returns the score and the tokenizer config it was built for. Bass is kept
    monophonic; piano polyphony is capped to the band's voice budget. Chords are
    placed at each bar's downbeat beat and choruses per bar.
    """
    config = config or band_tokenizer_config()
    bass_notes = _tnotes_to_beat_notes(bass, beats_s, config)
    piano_notes = _tnotes_to_beat_notes(piano, beats_s, config)
    piano_notes = fit_polyphony(piano_notes, config.num_voices)

    parts: dict[str, list[Note]] = {}
    if "bass" in config.part_names and bass_notes:
        parts["bass"] = bass_notes
    if "piano" in config.part_names and piano_notes:
        parts["piano"] = piano_notes

    chords: dict[int, str] = {}
    bpb = alignment.beats_per_bar or 4
    cells = alignment.bar_cells or [
        [label] if label else None for label in alignment.bar_labels
    ]
    for bar, cell in enumerate(cells):
        if not cell or bar >= len(alignment.downbeat_beats):
            continue
        base = alignment.downbeat_beats[bar]
        k = len(cell)
        for j, label in enumerate(cell):
            band_label = to_band_chord_label(label)
            if band_label is None:
                continue
            # Sub-bar chords divide the bar evenly; place each at its beat so a
            # mid-bar chord change emits its own CHORD token.
            beat = base + int(round(j * bpb / k))
            if 0 <= beat:
                chords[beat] = band_label

    choruses: dict[int, int] = {}
    max_chorus = config.max_choruses - 1 if config.max_choruses else None
    for bar, chorus in alignment.choruses.items():
        if bar < len(alignment.downbeat_beats):
            bar_index = alignment.downbeat_beats[bar] // 4
            value = chorus if max_chorus is None else min(chorus, max_chorus)
            choruses[bar_index] = value

    return MultiPartScore(parts=parts, chords=chords, choruses=choruses), config


# ---------------------------------------------------------------------------
# Measurements.
# ---------------------------------------------------------------------------
def onset_match(
    pred_onsets: Sequence[float],
    ref_onsets: Sequence[float],
    *,
    tolerance: float = 0.05,
) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of predicted to reference onsets.

    Returns pairs ``(pred_index, ref_index)`` whose times fall within
    ``tolerance`` seconds, nearest first, each onset used at most once. Candidate
    pairs are gathered with a sorted-array window so the cost scales with the
    onsets actually close in time, not the full product.
    """
    import bisect

    ref_sorted = sorted(range(len(ref_onsets)), key=lambda i: ref_onsets[i])
    ref_times = [ref_onsets[i] for i in ref_sorted]
    pairs: list[tuple[float, int, int]] = []
    for pi, p in enumerate(pred_onsets):
        lo = bisect.bisect_left(ref_times, p - tolerance)
        hi = bisect.bisect_right(ref_times, p + tolerance)
        for k in range(lo, hi):
            pairs.append((abs(p - ref_times[k]), pi, ref_sorted[k]))
    pairs.sort()
    used_p: set[int] = set()
    used_r: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _, pi, ri in pairs:
        if pi in used_p or ri in used_r:
            continue
        used_p.add(pi)
        used_r.add(ri)
        matched.append((pi, ri))
    return matched


def best_offset(
    pred_onsets: Sequence[float],
    ref_onsets: Sequence[float],
    *,
    search: Sequence[float],
    tolerance: float = 0.05,
) -> tuple[float, int]:
    """Offset (added to reference onsets) that maximises matched onsets.

    Returns ``(offset, n_matched)``. ``search`` is the grid of candidate offsets
    in seconds. Used to line up a FiloBass ground-truth line, which lives on its
    own edited/stem clock, against a transcription of the original recording.
    """
    pred = np.asarray(pred_onsets, dtype=np.float64)
    best = (0.0, -1)
    for off in search:
        shifted = np.asarray(ref_onsets, dtype=np.float64) + off
        n = len(onset_match(pred, shifted, tolerance=tolerance))
        if n > best[1]:
            best = (float(off), n)
    return best


def _f1(n_match: int, n_pred: int, n_ref: int) -> tuple[float, float, float]:
    precision = n_match / n_pred if n_pred else 0.0
    recall = n_match / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def bass_onset_metrics(
    pred: Sequence[TNote],
    ref: Sequence[TNote],
    *,
    offset: float = 0.0,
    tolerance: float = 0.05,
    restrict_to_overlap: bool = True,
) -> dict:
    """Bass onset F1 and pitch accuracy of ``pred`` against ``ref`` at ``offset``.

    ``offset`` is added to every reference onset before matching. When
    ``restrict_to_overlap`` is set, precision/recall are computed only over the
    time span both parts cover (the operator's copy is often a shorter excerpt
    than the FiloBass stem), so a partial excerpt is not punished as missed
    notes. Pitch accuracy is measured over matched pairs: exact MIDI, within one
    semitone, and pitch-class (octave-agnostic).
    """
    pred_on = [n.onset for n in pred]
    ref_on = [n.onset + offset for n in ref]
    if restrict_to_overlap and pred_on and ref_on:
        lo = max(min(pred_on), min(ref_on))
        hi = min(max(pred_on), max(ref_on))
        pidx = [i for i, t in enumerate(pred_on) if lo - tolerance <= t <= hi + tolerance]
        ridx = [i for i, t in enumerate(ref_on) if lo - tolerance <= t <= hi + tolerance]
    else:
        pidx = list(range(len(pred_on)))
        ridx = list(range(len(ref_on)))
    sub_pred = [pred_on[i] for i in pidx]
    sub_ref = [ref_on[i] for i in ridx]
    matched = onset_match(sub_pred, sub_ref, tolerance=tolerance)
    precision, recall, f1 = _f1(len(matched), len(sub_pred), len(sub_ref))

    exact = within1 = pc = 0
    for mp, mr in matched:
        pp = pred[pidx[mp]].pitch
        rp = ref[ridx[mr]].pitch
        if pp == rp:
            exact += 1
        if abs(pp - rp) <= 1:
            within1 += 1
        if pp % 12 == rp % 12:
            pc += 1
    n = len(matched)
    return {
        "offset_s": offset,
        "tolerance_s": tolerance,
        "n_pred": len(sub_pred),
        "n_ref": len(sub_ref),
        "n_matched": n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pitch_acc_exact": exact / n if n else None,
        "pitch_acc_within1": within1 / n if n else None,
        "pitch_acc_pitch_class": pc / n if n else None,
    }


def chord_tone_rate(
    notes: Sequence[TNote],
    beats_s: Sequence[float],
    alignment: ChartAlignment,
) -> dict:
    """Fraction of note onsets that are chord tones of the aligned chart chord.

    Onsets falling on a bar the chart cannot label are not judged, matching the
    DEL6 ``chord_tone_rate`` metric (judged over notes a chord can judge).
    """
    if not notes:
        return {"rate": None, "chord_tones": 0, "judged": 0}
    beats = seconds_to_beats([n.onset for n in notes], beats_s)
    judged = tones = 0
    for note, beat in zip(notes, beats, strict=False):
        pcs = alignment.chord_at_beat(float(beat))
        if pcs is None:
            continue
        judged += 1
        if note.pitch % 12 in pcs:
            tones += 1
    return {
        "rate": tones / judged if judged else None,
        "chord_tones": tones,
        "judged": judged,
    }


# ---------------------------------------------------------------------------
# Per-track quality / anchor-confidence gate (issue57).
# ---------------------------------------------------------------------------
# Defaults for the tier-1 dataset gate, proposed from the tier-0 measurements
# and revisited per run (documented in the report). The primary signal is the
# harmony part's chord-tone agreement with the anchored chart
# (:class:`AnchorConfidence.rate`): a well-transcribed, correctly-charted and
# correctly-phased track lands most of its bass/piano onsets on chord tones, so
# low agreement flags a weak transcription or a mis-built/mis-phased chart.
QUALITY_MIN_RATE = 0.50
QUALITY_REVIEW_RATE = 0.60
QUALITY_MIN_JUDGED = 24
QUALITY_MAX_DRIFT = 5.0


def quality_gate(
    confidence: AnchorConfidence,
    *,
    chart_status: str | None,
    token_error: str | None,
    n_bass_notes: int,
    drift_bpm_per_min: float | None = None,
    min_rate: float = QUALITY_MIN_RATE,
    review_rate: float = QUALITY_REVIEW_RATE,
    min_judged: int = QUALITY_MIN_JUDGED,
    max_drift: float = QUALITY_MAX_DRIFT,
) -> dict:
    """Decide whether a transcribed track may enter the tier-1 fine-tune set.

    Returns ``{"status", "include", "reasons", "rate", "margin", "judged",
    "anchor", "source"}``. ``status`` is one of:

    * ``"excluded"`` -- the track must not enter the set: no resolvable chart, a
      tokenisation error, no transcribed bass, too few onsets judged against a
      chord (``judged < min_judged``), or chord-tone agreement below ``min_rate``
      (weak transcription or a mis-phased/mis-built chart).
    * ``"flagged"`` -- kept, but its agreement sits in the review band
      ``[min_rate, review_rate)`` or its tempo drift exceeds ``max_drift`` (a
      likely half/double-time beat slip): usable but lower confidence.
    * ``"included"`` -- clean: a resolved chart, agreement at or above
      ``review_rate`` and no drift flag.

    ``reasons`` lists the triggered conditions. The thresholds are parameters so
    the build script can pass the values finalised from the run's distribution.
    """
    reasons: list[str] = []
    rate = confidence.rate
    if chart_status != "resolved":
        reasons.append(f"chart_status={chart_status!r}")
    if token_error:
        reasons.append("token_error")
    if n_bass_notes <= 0:
        reasons.append("no_bass")
    if rate is None:
        reasons.append("no_chord_agreement")
    elif rate < min_rate:
        reasons.append(f"rate<{min_rate:.2f}")
    if confidence.judged < min_judged:
        reasons.append(f"judged<{min_judged}")

    if reasons:
        return _gate_result("excluded", False, reasons, confidence)

    flags: list[str] = []
    if rate is not None and rate < review_rate:
        flags.append(f"rate<{review_rate:.2f}")
    if drift_bpm_per_min is not None and abs(drift_bpm_per_min) > max_drift:
        flags.append(f"drift>{max_drift:.1f}")
    if flags:
        return _gate_result("flagged", True, flags, confidence)
    return _gate_result("included", True, [], confidence)


def _gate_result(
    status: str, include: bool, reasons: list[str], confidence: AnchorConfidence
) -> dict:
    return {
        "status": status,
        "include": include,
        "reasons": reasons,
        "rate": confidence.rate,
        "margin": confidence.margin,
        "judged": confidence.judged,
        "anchor": confidence.anchor,
        "source": confidence.source,
    }
