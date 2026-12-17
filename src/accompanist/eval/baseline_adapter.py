"""Adapt the rule-based baseline to the evaluation :class:`Accompanist` interface.

The evaluation drives any accompanist through ``accompany(performer, config)``,
but the DEL4 rule-based baseline is a scheduler :class:`Responder`. This adapter
runs that responder on a simulated clock for the span of the performer part and
returns the output as notes, so the same metrics -- in particular responsiveness
(DEL6) -- can be reported for the baseline itself, as DEL4 requires. The performer
is fed to the scheduler, so a responder that listened would see it; the rule-based
baseline is metronomic and ignores it, which is the behaviour the metric reports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from accompanist.baseline import Key as BaselineKey
from accompanist.baseline import RuleBasedAccompanist
from accompanist.engine.clock import SimulatedClock
from accompanist.engine.scheduler import Scheduler
from accompanist.tokenizer import Note, TokenizerConfig

from .theory import Key

__all__ = ["BaselineAccompanist"]


@dataclass
class BaselineAccompanist:
    """Run the rule-based baseline as an evaluation accompanist.

    ``key`` is the evaluation key; it is converted to the baseline's key. ``swing``
    is passed through to the baseline responder. ``default_bars`` sizes the output
    when the performer is silent.
    """

    key: Key
    swing: float = 0.5
    default_bars: int = 2

    def _baseline_key(self) -> BaselineKey:
        return BaselineKey(self.key.tonic, self.key.mode)

    def _num_bars(self, performer: list[Note], config: TokenizerConfig) -> int:
        beats_per_bar = config.beats_per_bar
        if performer:
            span = max(n.end for n in performer)
            n_beats = max(beats_per_bar, int(math.ceil(span)))
        else:
            n_beats = self.default_bars * beats_per_bar
        return max(1, math.ceil(n_beats / beats_per_bar))

    def accompany(self, performer: list[Note], config: TokenizerConfig) -> list[Note]:
        num_bars = self._num_bars(performer, config)
        clock = SimulatedClock(config.steps_per_beat)
        scheduler = Scheduler(config=config, clock=clock)
        responder = RuleBasedAccompanist(key=self._baseline_key(), swing=self.swing)
        num_ticks = num_bars * config.steps_per_bar
        result = scheduler.run(list(performer), responder, num_ticks=num_ticks)
        return result.to_notes()
