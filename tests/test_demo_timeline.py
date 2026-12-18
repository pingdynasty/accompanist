"""The offline demo writes a per-tick timeline when, and only when, asked.

Runs the headless demo on the simulated clock (no MIDI hardware, no LIVE_MIDI)
and checks that passing a log path writes a versioned timeline beside the output,
while leaving the recorded notes identical to a run with no log path.
"""

import json

from accompanist.baseline import Key
from accompanist.demo import DemoSettings, run_offline
from accompanist.engine.timeline import TIMELINE_VERSION


def _settings():
    return DemoSettings(key=Key.parse("C major"), bpm=120.0, num_bars=2)


def test_offline_run_without_log_path_writes_nothing(tmp_path):
    before = set(tmp_path.iterdir())
    run_offline(_settings(), performer="scale")
    assert set(tmp_path.iterdir()) == before


def test_offline_run_logs_timeline_when_path_given(tmp_path):
    log_path = tmp_path / "session.timeline.jsonl"
    settings = _settings()
    run_offline(settings, performer="scale", log_path=log_path)

    lines = log_path.read_text().splitlines()
    header = json.loads(lines[0])
    assert header["timeline_version"] == TIMELINE_VERSION
    assert header["key"] == {"tonic": settings.key.tonic, "mode": settings.key.mode}

    records = [json.loads(line) for line in lines[1:]]
    expected_ticks = settings.num_bars * 4 * 4  # steps_per_bar for the default grid
    assert len(records) == expected_ticks
    assert all(rec["kind"] == "tick" for rec in records)
    assert records[0]["frame"]["tempo"]["value"] == 120.0


def test_logging_does_not_change_the_recording(tmp_path):
    settings = _settings()
    quiet = run_offline(settings, performer="scale")
    logged = run_offline(
        settings, performer="scale", log_path=tmp_path / "s.timeline.jsonl"
    )
    assert logged.accompaniment == quiet.accompaniment
    assert logged.performer == quiet.performer
