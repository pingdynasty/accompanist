"""Training configuration loaded from a TOML file.

A config names the model to train and the generic run knobs (number of steps,
seed, checkpoint cadence). Keys the runner does not know go into ``extra`` so a
specific trainer can read its own options without the runner caring about them.
The real model's configs ship with the model; only a tiny CPU dummy config lives
in the repo today.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

__all__ = ["TrainConfig"]


@dataclass
class TrainConfig:
    model: str = "dummy"
    steps: int = 10
    seed: int = 0
    checkpoint_every_steps: int | None = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> TrainConfig:
        known = {f.name for f in fields(cls) if f.name != "extra"}
        kwargs = {k: v for k, v in data.items() if k in known}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(extra=extra, **kwargs)

    @classmethod
    def from_file(cls, path: str | Path) -> TrainConfig:
        data = tomllib.loads(Path(path).read_text())
        return cls.from_dict(data)
