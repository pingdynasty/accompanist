"""Build the tiny MMA backing fixture used by the backing-renderer tests.

This renders a two-bar C7 | F7 chart with MMA's Swing groove into
``mma_backing_sample.mid`` beside this script: a full multi-instrument backing
(drum, chord and bass tracks) small enough to commit. The tests read this
pre-rendered file so they never invoke MMA; this maker is the only step that
does, and it is not run by the gate.

Run from this directory, with MMA on PATH, to regenerate the fixture:

    python make_mma_backing_fixture.py
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).parent / "mma_backing_sample.mid"

MMA_TEXT = """Tempo 120
Groove Swing

1 C7
2 F7
"""


def build(path: Path = OUT) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        mma_file = Path(tmp) / "fixture.mma"
        mma_file.write_text(MMA_TEXT)
        subprocess.run(
            ["mma", "-f", str(path), str(mma_file)],
            check=True,
            capture_output=True,
            text=True,
        )
    return path


if __name__ == "__main__":
    print("wrote", build())
