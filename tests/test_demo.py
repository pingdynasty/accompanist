"""End-to-end offline test of the M1 duet demo (DEL7).

Drives a whole session on a SimulatedClock with a scripted performer, with no
LIVE_MIDI, no real ports and no network, and checks the count-in happened, the
accompaniment was produced, and a valid multitrack MIDI recording (performer and
accompaniment on separate tracks) was written, with key, tempo and feel saved.
"""

import os

import mido

from accompanist.baseline import Key
from accompanist.demo import (
    VOICES,
    DemoSettings,
    key_display_name,
    run_session,
    write_recording,
)
from accompanist.engine.responder import SilentResponder
from accompanist.tokenizer import TokenizerConfig


def _track_name(track):
    for msg in track:
        if msg.type == "track_name":
            return msg.name
    return None


def _onsets(track):
    return [m for m in track if m.type == "note_on" and m.velocity > 0]


def _settings(**overrides):
    base = dict(
        key=Key.parse("C major"),
        bpm=120.0,
        swing=0.5,
        voice="bass",
        num_bars=2,
        count_in_bars=1,
    )
    base.update(overrides)
    return DemoSettings(**base)


def test_offline_session_runs_end_to_end(tmp_path):
    # The whole deliverable: no live MIDI, no real ports, no network.
    assert os.environ.get("LIVE_MIDI") != "1"
    settings = _settings()
    config = TokenizerConfig()

    recording = run_session(settings, performer="scale")

    # Count-in happened: one click per beat for the count-in bars, all before the
    # performance begins.
    beats_per_bar = recording.config.beats_per_bar
    assert len(recording.count_in) == settings.count_in_bars * beats_per_bar
    assert max(n.end for n in recording.count_in) <= recording.count_in_beats + 1e-9

    # Performer and accompaniment both start after the count-in.
    assert recording.performer
    assert recording.accompaniment
    assert min(n.start for n in recording.performer) >= recording.count_in_beats - 1e-9
    assert min(n.start for n in recording.accompaniment) >= recording.count_in_beats - 1e-9

    # The baseline's accompaniment stays in the chosen key.
    allowed = settings.key.pitch_classes()
    for n in recording.accompaniment:
        assert n.pitch % 12 in allowed

    # A valid multitrack MIDI recording was written.
    midi_path = tmp_path / "session.mid"
    write_recording(recording, midi_path)
    assert midi_path.exists()

    midi = mido.MidiFile(str(midi_path))
    assert midi.type == 1
    names = [_track_name(t) for t in midi.tracks]
    assert "performer" in names
    assert "accompaniment" in names

    performer_track = midi.tracks[names.index("performer")]
    accomp_track = midi.tracks[names.index("accompaniment")]
    assert len(_onsets(performer_track)) == len(recording.performer)
    assert len(_onsets(accomp_track)) == len(recording.accompaniment)

    # Tempo and time signature are in the file.
    tempos = [m for t in midi.tracks for m in t if m.type == "set_tempo"]
    assert tempos and tempos[0].tempo == mido.bpm2tempo(settings.bpm)
    sigs = [m for t in midi.tracks for m in t if m.type == "time_signature"]
    assert sigs and sigs[0].numerator == config.beats_per_bar


def test_sidecar_records_key_tempo_and_feel(tmp_path):
    import json

    settings = _settings(key=Key.parse("Eb minor"), bpm=96.0, swing=0.75, voice="tenor")
    recording = run_session(settings, performer="arpeggio")

    midi_path = tmp_path / "session.mid"
    write_recording(recording, midi_path)
    sidecar = midi_path.with_suffix(".json")
    assert sidecar.exists()

    data = json.loads(sidecar.read_text())
    assert data["key"]["name"] == key_display_name(settings.key)
    assert data["key"]["mode"] == "minor"
    assert data["bpm"] == 96.0
    assert data["swing"] == 0.75
    assert data["voice"] == "tenor"
    assert data["num_bars"] == settings.num_bars


def test_responder_is_swappable(tmp_path):
    # A different Responder replaces the baseline without touching the session or
    # recording code: a silent responder produces no accompaniment, yet the file
    # is still a valid multitrack recording with an (empty) accompaniment track.
    settings = _settings()
    recording = run_session(settings, performer="scale", responder=SilentResponder())
    assert recording.accompaniment == []
    assert recording.performer

    midi_path = tmp_path / "silent.mid"
    write_recording(recording, midi_path)
    midi = mido.MidiFile(str(midi_path))
    names = [_track_name(t) for t in midi.tracks]
    assert "accompaniment" in names
    accomp_track = midi.tracks[names.index("accompaniment")]
    assert _onsets(accomp_track) == []


def test_voice_choice_changes_register():
    bass = run_session(_settings(voice="bass"), performer="silence")
    alto = run_session(_settings(voice="alto"), performer="silence")
    assert bass.accompaniment and alto.accompaniment
    bass_low, bass_high = VOICES["bass"]
    alto_low, alto_high = VOICES["alto"]
    for n in bass.accompaniment:
        assert bass_low <= n.pitch <= bass_high
    for n in alto.accompaniment:
        assert alto_low <= n.pitch <= alto_high
    # The higher voice really does sit higher.
    assert max(n.pitch for n in alto.accompaniment) > max(n.pitch for n in bass.accompaniment)


def test_scripted_performer_forces_offline_even_with_live_env(monkeypatch):
    # A scripted performer keeps the session headless even if LIVE_MIDI leaks in,
    # so the gate never opens a port.
    monkeypatch.setenv("LIVE_MIDI", "1")
    recording = run_session(_settings(), performer="scale")
    assert recording.accompaniment
    assert recording.performer


def _load_cli():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "play_m1.py"
    spec = importlib.util.spec_from_file_location("play_m1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_main_writes_recording(tmp_path):
    main = _load_cli().main

    out = tmp_path / "cli.mid"
    rc = main(
        [
            "--key", "G major",
            "--tempo", "132",
            "--feel", "0.3",
            "--voice", "tenor",
            "--bars", "2",
            "--count-in", "1",
            "--performer", "scale",
            "--out", str(out),
        ]
    )
    assert rc == 0
    assert out.exists()
    assert out.with_suffix(".json").exists()
    midi = mido.MidiFile(str(out))
    assert midi.type == 1


def test_cli_port_request_building():
    cli = _load_cli()
    # A named port follows the name-matching rule (never a forced virtual port).
    named = cli._port_request("Keystation", virtual=False)
    assert named.name == "Keystation"
    assert named.virtual is False
    # --virtual with no name asks for the engine's own virtual port.
    virt = cli._port_request(None, virtual=True)
    assert virt.name is None
    assert virt.virtual is True
    # A named port overrides --virtual for its own direction.
    assert cli._port_request("Synth", virtual=True).virtual is False
    # No name, no --virtual: the first-existing default (opens a real device).
    default = cli._port_request(None, virtual=False)
    assert default.name is None
    assert default.virtual is False


def test_cli_list_ports_requires_live(monkeypatch, capsys):
    # Without LIVE_MIDI the CLI never enumerates (and never imports rtmidi); it
    # fails with a clear message so a headless gate stays headless.
    monkeypatch.delenv("LIVE_MIDI", raising=False)
    rc = _load_cli().main(["--list-ports"])
    assert rc == 2
    assert "LIVE_MIDI=1" in capsys.readouterr().err
