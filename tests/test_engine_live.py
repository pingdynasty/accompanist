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


class FakePort:
    """A stand-in for an rtmidi MidiIn/MidiOut that opens no real device."""

    def __init__(self, ports):
        self._ports = list(ports)
        self.opened_index = None
        self.opened_virtual = None

    def get_ports(self):
        return list(self._ports)

    def open_port(self, index):
        self.opened_index = index

    def open_virtual_port(self, name):
        self.opened_virtual = name


# --- match_port: exact, substring, and multiple-match errors --------------


def test_match_port_exact_wins_over_substring():
    available = ["Piano", "Grand Piano", "Pianoforte"]
    assert live.match_port(available, "Piano") == 0


def test_match_port_case_insensitive_substring():
    available = ["IAC Driver Bus 1", "Keystation 61"]
    assert live.match_port(available, "keystation") == 1


def test_match_port_no_match_returns_none():
    assert live.match_port(["A", "B"], "nope") is None


def test_match_port_multiple_substring_matches_errors_and_lists():
    available = ["MIDI In 1", "MIDI In 2"]
    with pytest.raises(live.LivePortError) as excinfo:
        live.match_port(available, "midi in")
    msg = str(excinfo.value)
    assert "MIDI In 1" in msg and "MIDI In 2" in msg


def test_match_port_multiple_exact_matches_errors():
    with pytest.raises(live.LivePortError):
        live.match_port(["Dup", "Dup"], "Dup")


# --- _open_port: default, name, and virtual paths (no real port) ----------


def test_open_port_default_picks_first_existing():
    port = FakePort(["First", "Second"])
    opened = live._open_port(port, live.PortRequest(), "virt default", "input")
    assert port.opened_index == 0
    assert port.opened_virtual is None
    assert opened.name == "First"
    assert opened.created is False


def test_open_port_default_empty_list_errors_and_lists_nothing_opened():
    port = FakePort([])
    with pytest.raises(live.LivePortError) as excinfo:
        live._open_port(port, live.PortRequest(), "virt default", "input")
    assert "no MIDI input ports" in str(excinfo.value)
    assert port.opened_index is None
    assert port.opened_virtual is None


def test_open_port_name_exact_match_opens_it():
    port = FakePort(["Keystation", "IAC Bus 1"])
    opened = live._open_port(
        port, live.PortRequest(name="Keystation"), "virt default", "input"
    )
    assert port.opened_index == 0
    assert port.opened_virtual is None
    assert opened.name == "Keystation"
    assert opened.created is False


def test_open_port_name_substring_match_opens_it():
    port = FakePort(["IAC Bus 1", "Keystation 61 MK3"])
    opened = live._open_port(
        port, live.PortRequest(name="keystation"), "virt default", "output"
    )
    assert port.opened_index == 1
    assert opened.name == "Keystation 61 MK3"
    assert opened.created is False


def test_open_port_name_multiple_matches_errors_without_opening():
    port = FakePort(["Synth A", "Synth B"])
    with pytest.raises(live.LivePortError):
        live._open_port(port, live.PortRequest(name="synth"), "virt default", "output")
    assert port.opened_index is None
    assert port.opened_virtual is None


def test_open_port_unknown_name_falls_back_to_virtual():
    port = FakePort(["IAC Bus 1"])
    opened = live._open_port(
        port, live.PortRequest(name="my duet in"), "virt default", "input"
    )
    assert port.opened_virtual == "my duet in"
    assert port.opened_index is None
    assert opened.name == "my duet in"
    assert opened.created is True


def test_open_port_virtual_request_uses_default_name_opens_no_real_port():
    port = FakePort(["Real Device"])
    opened = live._open_port(
        port, live.PortRequest(virtual=True), "accompanist out", "output"
    )
    assert port.opened_virtual == "accompanist out"
    assert port.opened_index is None
    assert opened.name == "accompanist out"
    assert opened.created is True


def test_opened_port_describe():
    existing = live.OpenedPort("Keystation", created=False)
    created = live.OpenedPort("my in", created=True)
    assert existing.describe("input") == "opened existing input port 'Keystation'"
    assert created.describe("output") == "created virtual output port 'my in'"


def test_liveports_default_requests_are_virtual(monkeypatch):
    monkeypatch.setenv("LIVE_MIDI", "1")
    ports = live.LivePorts()
    assert ports.in_request.virtual is True
    assert ports.out_request.virtual is True
