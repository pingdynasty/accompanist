"""Tests that the live MIDI path stays off unless explicitly enabled.

The gates run headless with no MIDI hardware, so these tests assert that the live
path refuses to touch MIDI unless ``LIVE_MIDI=1`` is set and that importing the
engine never loads python-rtmidi or opens a port.
"""

import os
import pathlib
import subprocess
import sys

import pytest

from accompanist.engine import live


def test_live_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LIVE_MIDI", raising=False)
    assert live.live_enabled() is False
    with pytest.raises(RuntimeError):
        live.require_live()


def test_live_enabled_flag(monkeypatch):
    monkeypatch.setenv("LIVE_MIDI", "1")
    assert live.live_enabled() is True
    live.require_live()  # does not raise


def test_constructing_ports_without_flag_refuses(monkeypatch):
    monkeypatch.delenv("LIVE_MIDI", raising=False)
    with pytest.raises(RuntimeError):
        live.LivePorts()


def test_run_live_without_flag_refuses(monkeypatch):
    monkeypatch.delenv("LIVE_MIDI", raising=False)
    with pytest.raises(RuntimeError):
        live.run_live(live.require_live)  # never reaches the responder


def test_importing_engine_does_not_load_rtmidi():
    # A fresh interpreter importing the engine must not pull in rtmidi, so a
    # headless gate never opens a MIDI port just by importing.
    src = pathlib.Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    code = (
        "import sys; import accompanist.engine; "
        "assert 'rtmidi' not in sys.modules, sys.modules.keys()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr
