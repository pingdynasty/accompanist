"""Build the tiny multi-part MMA backing fixture used by the extractor tests.

This renders a two-bar Cm7 | F7 chart with MMA's ModernJazz groove into
``mma_multipart_sample.mid`` beside this script. ModernJazz lays down a full
jazz combo -- a walking bass, piano and guitar comping, and drums -- so the
file exercises :func:`accompanist.mma_render.extract_parts` pulling bass, comping
piano and drums into separate note streams, with drums on their percussion
channel. The fixture is small enough to commit; the tests read this pre-rendered
file so they never invoke MMA, this maker being the only step that does, and it
is not run by the gate.

Run from this directory, with MMA on PATH, to regenerate the fixture:

    python make_mma_multipart_fixture.py
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).parent / "mma_multipart_sample.mid"

MMA_TEXT = """Tempo 140
Groove ModernJazz

1 Cm7
2 F7
"""


def build(path: Path = OUT) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        mma_file = Path(tmp) / "fixture.mma"
        mma_file.write_text(MMA_TEXT)
        # Run from the temp dir with a relative input name so MMA names the
        # file/tempo track "fixture", not a machine-specific absolute path.
        subprocess.run(
            ["mma", "-f", str(path), "fixture.mma"],
            cwd=tmp,
            check=True,
            capture_output=True,
            text=True,
        )
    return path


if __name__ == "__main__":
    print("wrote", build())
