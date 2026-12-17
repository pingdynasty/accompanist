"""Model-free evaluation suite for the MIDI accompanist (DEL6).

The suite scores a checkpoint on metrics that need no model: in-key rate,
chord-tone rate and groove/timing statistics (including a swing-ratio measure).
It runs the model on scripted performer inputs, tokenizes the output with the
project tokenizer, and writes a report comparing the run with a baseline and
with previous runs. Model-dependent metrics (prediction accuracy / NLL,
responsiveness) plug in later through :func:`accompanist.eval.metrics.model_free_metrics`'s
sibling entry point without reshaping the suite.
"""

from .baseline_adapter import BaselineAccompanist
from .metrics import (
    MetricResult,
    chord_tone_rate,
    groove_statistics,
    in_key_rate,
    model_free_metrics,
)
from .model import (
    Checkpoint,
    StubAccompanist,
    TrainedAccompanist,
    load_checkpoint,
    save_stub_checkpoint,
)
from .reference import (
    DEFAULT_REFERENCE_PATH,
    load_reference,
    reference_baseline,
    source_statistics,
    summarize,
)
from .responsiveness import (
    RESPONSIVENESS_STIMULI,
    max_reaction_lag_beats,
    reaction_lag,
    responsiveness,
)
from .runner import EvaluationResult, evaluate_checkpoint
from .sequences import OnsetEvent, iter_onsets
from .theory import Key

__all__ = [
    "MetricResult",
    "in_key_rate",
    "chord_tone_rate",
    "groove_statistics",
    "model_free_metrics",
    "OnsetEvent",
    "iter_onsets",
    "Key",
    "Checkpoint",
    "StubAccompanist",
    "TrainedAccompanist",
    "load_checkpoint",
    "save_stub_checkpoint",
    "EvaluationResult",
    "evaluate_checkpoint",
    "DEFAULT_REFERENCE_PATH",
    "load_reference",
    "reference_baseline",
    "source_statistics",
    "summarize",
    "RESPONSIVENESS_STIMULI",
    "max_reaction_lag_beats",
    "reaction_lag",
    "responsiveness",
    "BaselineAccompanist",
]
