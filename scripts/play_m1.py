"""Command-line entry point for the M1 duet demo (DEL7).

Choose a key, tempo, feel and the voice the accompanist plays, count in, play a
duet and record it as multitrack MIDI. Run with ``--help`` for all options; the
README "Playable demo" section is the full walkthrough.

Offline (the default) a scripted performer drives the session headlessly. With
``LIVE_MIDI=1`` and no ``--performer`` the session is live: by default it opens
the first available MIDI input and output ports, ``--in-port``/``--out-port``
pick ports by name, and ``--virtual`` opens the engine's own virtual ports
instead. ``--list-ports`` prints the available ports and exits.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from accompanist.baseline import Key  # noqa: E402
from accompanist.demo import (  # noqa: E402
    DEFAULT_PERFORMER,
    DEFAULT_VOICE,
    VOICES,
    DemoSettings,
    key_display_name,
    run_session,
    write_recording,
)
from accompanist.engine.live import (  # noqa: E402
    LivePortError,
    LivePorts,
    PortRequest,
    list_ports,
    live_enabled,
)
from accompanist.engine.performers import PERFORMERS  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="play_m1",
        description="Play and record an M1 duet against the rule-based accompanist.",
    )
    parser.add_argument(
        "--key", default="C major", help='key, e.g. "C major", "Eb minor", "G" (default: C major)'
    )
    parser.add_argument(
        "--tempo", type=float, default=120.0, help="tempo in BPM (default: 120)"
    )
    parser.add_argument(
        "--feel",
        type=float,
        default=0.5,
        help="swing amount in [0, 1], 0 straight to 1 fully swung (default: 0.5)",
    )
    parser.add_argument(
        "--voice",
        choices=sorted(VOICES),
        default=DEFAULT_VOICE,
        help=f"the voice/role the accompanist plays (default: {DEFAULT_VOICE})",
    )
    parser.add_argument(
        "--bars", type=int, default=4, help="bars to play after the count-in (default: 4)"
    )
    parser.add_argument(
        "--count-in", type=int, default=1, help="count-in length in bars (default: 1)"
    )
    parser.add_argument(
        "--performer",
        choices=sorted(PERFORMERS),
        default=None,
        help=(
            "scripted performer to play against offline "
            f"(default: {DEFAULT_PERFORMER}); ignored on the live path"
        ),
    )
    parser.add_argument(
        "--out", default=None, help="output MIDI path (default: ./m1-demo.mid)"
    )
    parser.add_argument(
        "--in-port",
        default=None,
        metavar="NAME",
        help=(
            "live only: MIDI input port to read the performer from. Matches an "
            "existing port by exact name, then case-insensitive substring; if NAME "
            "matches none, a virtual input port called NAME is created. Default: "
            "the first available existing input port"
        ),
    )
    parser.add_argument(
        "--out-port",
        default=None,
        metavar="NAME",
        help=(
            "live only: MIDI output port to send the accompaniment to, matched like "
            "--in-port. Default: the first available existing output port"
        ),
    )
    parser.add_argument(
        "--virtual",
        action="store_true",
        help=(
            "live only: open the engine's own virtual ports ('accompanist performer "
            "in' / 'accompanist out') instead of existing devices; a per-direction "
            "--in-port / --out-port still overrides its side"
        ),
    )
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="live only: print the available MIDI input and output ports and exit",
    )
    parser.add_argument(
        "--log",
        nargs="?",
        const="",
        default=None,
        help=(
            "write the per-tick timeline (heard/done/frame) as JSONL; with no "
            "value, beside the output MIDI as .timeline.jsonl (default: off)"
        ),
    )
    return parser


def _output_path(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    runs_dir = os.environ.get("RUNS_DIR")
    if runs_dir:
        return Path(runs_dir) / "demo" / "m1-demo.mid"
    return Path("m1-demo.mid")


def _port_request(name: str | None, virtual: bool) -> PortRequest:
    """Build a PortRequest for one direction from the CLI flags.

    A named port always follows the name-matching rule. With no name, ``--virtual``
    asks for the engine's default virtual port, otherwise the first existing port.
    """
    if name is not None:
        return PortRequest(name=name)
    if virtual:
        return PortRequest(virtual=True)
    return PortRequest()


def _list_ports() -> int:
    if not live_enabled():
        print(
            "set LIVE_MIDI=1 to list MIDI ports (the live path is off by default)",
            file=sys.stderr,
        )
        return 2
    inputs, outputs = list_ports()
    print("MIDI input ports:")
    for name in inputs:
        print(f"  {name}")
    if not inputs:
        print("  (none)")
    print("MIDI output ports:")
    for name in outputs:
        print(f"  {name}")
    if not outputs:
        print("  (none)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_ports:
        return _list_ports()

    settings = DemoSettings(
        key=Key.parse(args.key),
        bpm=args.tempo,
        swing=args.feel,
        voice=args.voice,
        num_bars=args.bars,
        count_in_bars=args.count_in,
    )
    out = _output_path(args.out)

    if args.log is None:
        log_path: Path | None = None
    elif args.log == "":
        log_path = out.with_suffix(".timeline.jsonl")
    else:
        log_path = Path(args.log)

    live = live_enabled() and args.performer is None
    if live:
        ports = LivePorts(
            _port_request(args.in_port, args.virtual),
            _port_request(args.out_port, args.virtual),
        )
        try:
            ports.open()
        except LivePortError as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(f"LIVE_MIDI: {ports.in_opened.describe('input')}")
        print(f"LIVE_MIDI: {ports.out_opened.describe('output')}")
        print("Play when the count-in ends.")
        try:
            recording = run_session(settings, log_path=log_path, ports=ports)
        finally:
            ports.close()
    else:
        performer = args.performer or DEFAULT_PERFORMER
        if live_enabled():
            print(f"LIVE_MIDI set but --performer {performer!r} given: running offline.")
        recording = run_session(settings, performer=performer, log_path=log_path)

    path = write_recording(recording, out)
    print(
        f"Recorded {key_display_name(settings.key)} at {settings.bpm} BPM, "
        f"feel {settings.swing}, voice {settings.voice}:"
    )
    print(f"  count-in notes:    {len(recording.count_in)}")
    print(f"  performer notes:   {len(recording.performer)}")
    print(f"  accompaniment:     {len(recording.accompaniment)}")
    print(f"  MIDI:              {path}")
    print(f"  sidecar:           {path.with_suffix('.json')}")
    if log_path is not None:
        print(f"  timeline:          {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
