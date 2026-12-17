"""Extract note onsets from a token stream for the metrics to work on.

The metrics never parse tokens themselves. They consume :class:`OnsetEvent`
records produced here, so the stream is walked once and the grid bookkeeping
(bar, position, voice, microtiming) lives in one place that mirrors the
tokenizer's own decode.
"""

from __future__ import annotations

from dataclasses import dataclass

from accompanist.tokenizer import TokenizerConfig, TokenType

__all__ = ["OnsetEvent", "iter_onsets"]


@dataclass(frozen=True)
class OnsetEvent:
    """A single note onset located on the grid.

    Times are derived from the tokenizer config, so a metric reads musical time
    (beats) without knowing the grid resolution.
    """

    step: int  # absolute grid step from the first bar
    bar: int
    position: int  # grid position within the bar
    voice: int
    pitch: int
    velocity_bin: int
    micro: int  # signed microtiming bin
    beat: float  # quantised onset time in beats, before microtiming
    micro_beats: float  # microtiming offset in beats (signed)

    @property
    def onset_beat(self) -> float:
        """Onset time in beats including the microtiming offset."""
        return self.beat + self.micro_beats


def _micro_to_beats(micro: int, config: TokenizerConfig) -> float:
    half_step = config.step_in_beats / 2.0
    return micro / config.microtiming_bins * half_step


def iter_onsets(tokens, config: TokenizerConfig):
    """Yield an :class:`OnsetEvent` for every NOTE onset in ``tokens``.

    HOLD and REST carry no onset and are skipped; PITCH/VELOCITY/MICRO are read
    as the compound payload of the NOTE that precedes them.
    """
    spb = config.steps_per_beat
    spbar = config.steps_per_bar
    bar_index = -1
    position = 0
    voice = 0
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        t = tok.type
        if t == TokenType.BAR:
            bar_index += 1
            i += 1
        elif t == TokenType.POSITION:
            position = tok.value
            i += 1
        elif t == TokenType.VOICE:
            voice = tok.value
            i += 1
        elif t == TokenType.NOTE:
            pitch = tokens[i + 1].value
            velocity_bin = tokens[i + 2].value
            micro = tokens[i + 3].value
            step = max(bar_index, 0) * spbar + position
            yield OnsetEvent(
                step=step,
                bar=max(bar_index, 0),
                position=position,
                voice=voice,
                pitch=pitch,
                velocity_bin=velocity_bin,
                micro=micro,
                beat=step / spb,
                micro_beats=_micro_to_beats(micro, config),
            )
            i += 4
        else:
            # BAR already handled; markers (REST, HOLD, PAD, BOS, EOS) and any
            # reserved M2 tokens carry no onset.
            i += 1
