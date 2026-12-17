"""Smoke evaluation for the validation gate.

Runs the real evaluation suite on the tiny fixture checkpoint in the repo and
checks it produced metrics and a report. Finishes in well under two minutes on
CPU, with no GPU, no MIDI hardware and no network: it writes to a temp dir, not
to ``$RUNS_DIR``.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.eval import evaluate_checkpoint  # noqa: E402

FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "stub_checkpoint"


def main() -> int:
    if not (FIXTURE / "meta.json").exists():
        print(f"eval-smoke: missing fixture checkpoint at {FIXTURE}")
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        result = evaluate_checkpoint(
            checkpoint_path=FIXTURE,
            out_dir=tmp_path / "eval",
            history_path=tmp_path / "eval" / "history.jsonl",
        )
        if not result.report_path.exists():
            print("eval-smoke: no report written")
            return 1
        headline = ("in_key_rate", "chord_tone_rate", "swing_ratio", "note_density")
        missing = [m for m in headline if m not in result.results]
        if missing:
            print(f"eval-smoke: metrics missing from suite: {missing}")
            return 1
        in_key = result.results["in_key_rate"]
        if not in_key.applicable or in_key.value is None:
            print("eval-smoke: in_key_rate did not compute on the fixture")
            return 1

    print("eval-smoke: evaluation suite ran on the fixture checkpoint; metrics:")
    for name in sorted(result.results):
        res = result.results[name]
        value = "n/a" if not res.applicable or res.value is None else f"{res.value:.4f}"
        print(f"  {name}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
