"""Smoke evaluation for the validation gate (M1 DEL6 and M2 DEL5).

Runs the real evaluation suites on the tiny fixture checkpoints in the repo and
checks they produced metrics and a report. Finishes in well under two minutes on
CPU, with no GPU, no MIDI hardware and no network: it writes to a temp dir, not
to ``$RUNS_DIR``.

The M1 part runs the DEL6 model-free suite on the stub checkpoint. The M2 part
runs the DEL5 three-group evaluation on the stub band checkpoint over a tiny
chart grid (a couple of progression types, one key, one chorus) so it stays fast
while exercising all three groups.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.eval import evaluate_checkpoint, evaluate_m2_checkpoint  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
M1_FIXTURE = FIXTURES / "stub_checkpoint"
M2_FIXTURE = FIXTURES / "m2_eval" / "stub_band_checkpoint"


def _smoke_m1(tmp_path: Path) -> int:
    if not (M1_FIXTURE / "meta.json").exists():
        print(f"eval-smoke: missing M1 fixture checkpoint at {M1_FIXTURE}")
        return 1
    result = evaluate_checkpoint(
        checkpoint_path=M1_FIXTURE,
        out_dir=tmp_path / "m1",
        history_path=tmp_path / "m1" / "history.jsonl",
    )
    if not result.report_path.exists():
        print("eval-smoke: no M1 report written")
        return 1
    headline = ("in_key_rate", "chord_tone_rate", "swing_ratio", "note_density")
    missing = [m for m in headline if m not in result.results]
    if missing:
        print(f"eval-smoke: M1 metrics missing from suite: {missing}")
        return 1
    in_key = result.results["in_key_rate"]
    if not in_key.applicable or in_key.value is None:
        print("eval-smoke: in_key_rate did not compute on the fixture")
        return 1
    print("eval-smoke: M1 suite ran on the stub checkpoint; metrics:")
    for name in sorted(result.results):
        res = result.results[name]
        value = "n/a" if not res.applicable or res.value is None else f"{res.value:.4f}"
        print(f"  {name}: {value}")
    return 0


def _smoke_m2(tmp_path: Path) -> int:
    if not (M2_FIXTURE / "meta.json").exists():
        print(f"eval-smoke: missing M2 fixture checkpoint at {M2_FIXTURE}")
        return 1
    result = evaluate_m2_checkpoint(
        checkpoint_path=M2_FIXTURE,
        out_dir=tmp_path / "m2",
        history_path=tmp_path / "m2" / "history.jsonl",
        chart_names=["blues_major", "ii_V_I"],
        key_pcs=[0],
        choruses=1,
    )
    if not result.report_path.exists():
        print("eval-smoke: no M2 report written")
        return 1
    report = result.report_path.read_text()
    for heading in ("Group 1", "Group 2", "Group 3"):
        if heading not in report:
            print(f"eval-smoke: M2 report missing {heading}")
            return 1
    if result.form.chord_position_error_rate is None:
        print("eval-smoke: M2 form/chord-position did not compute on the fixture")
        return 1
    if not result.parts:
        print("eval-smoke: M2 produced no band parts")
        return 1
    print("eval-smoke: M2 three-group evaluation ran on the stub band checkpoint:")
    print(f"  form.chord_position_error_rate: {result.form.chord_position_error_rate:.4f}")
    print(f"  form.chord_tone_agreement: {result.form.chord_tone_agreement:.4f}")
    rf = result.responsiveness.get("responded_fraction")
    print(f"  responsiveness.responded_fraction: {'n/a' if rf is None else f'{rf:.4f}'}")
    print(f"  parts scored: {sorted(result.parts)}")
    return 0


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rc = _smoke_m1(tmp_path)
        if rc != 0:
            return rc
        rc = _smoke_m2(tmp_path)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
