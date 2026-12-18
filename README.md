# accompanist

A real-time improvising accompanist: software that listens to a performer's MIDI
and plays one or more other parts as MIDI, on time and on the beat. It generates
note events, not audio.

Scope, milestones and deliverables are in `GOALS.md` (in the loop repo).
Background, prior art, datasets and evaluation methods are in
[docs/research.md](docs/research.md).

## Development

Python 3.11+. The project uses a venv (PyTorch with MPS, pytest, ruff, mido,
pretty_midi, numpy, pandas) whose `bin` is on `PATH`, plus MMA for rendering
backing tracks.

```sh
make test        # fast unit tests, incl. tokenizer round-trip on fixtures
make lint        # ruff
make eval-smoke  # evaluation smoke test on a tiny fixture checkpoint (CPU, offline)
make eval ARGS="--checkpoint ..."   # full evaluation of a checkpoint (DEL6)
make train ARGS="--config ... --max-minutes ..."   # training run (DEL4+)
```

Gates run on CPU, offline, with no MIDI hardware. Live MIDI paths and the timing
measurement are behind `LIVE_MIDI=1`.

## Data

Datasets live in `$DATA_DIR` (outside this repo) and are never committed. They are
fetched or read only through the scripts under `scripts/` (DEL1), each recording
its source's licence next to the data. Checkpoints and run outputs go to
`$RUNS_DIR`.

## Playable demo

A command-line app plays and records an M1 duet: you choose a key, tempo, feel
(swing) and the voice the accompanist plays; it counts you in, plays against you,
and records the session as a multitrack MIDI file (performer and accompaniment on
their own tracks) with the key, tempo and feel in the file and a JSON sidecar.
The accompanist is the rule-based baseline; it is a pluggable engine Responder,
so a trained M1 checkpoint can replace it later without changing the app.

### Offline (no keyboard)

A scripted performer plays the part, so the whole session runs headless with no
MIDI hardware and no network. This is also what `make demo` runs.

```sh
make demo
# or, with choices:
python scripts/play_m1.py --key "Eb major" --tempo 132 --feel 0.6 \
    --voice tenor --bars 4 --count-in 1 --performer arpeggio --out session.mid
```

- `--key` a key like `C major`, `Eb minor` or just `G` (major is assumed).
- `--tempo` beats per minute.
- `--feel` swing amount in `[0, 1]`: `0` straight, `1` fully swung.
- `--voice` which register the accompanist plays: `bass`, `tenor` or `alto`.
- `--bars` bars to play after the count-in; `--count-in` the count-in length in bars.
- `--performer` the scripted performer to play against offline (e.g. `scale`,
  `arpeggio`, `busy_solo`); see `scripts/play_m1.py --help` for the full list.
- `--out` the output MIDI path. The key, tempo and feel are also written to a
  `.json` sidecar next to it.

### Live (MIDI keyboard)

With `LIVE_MIDI=1` and no `--performer`, the app plays against a real performer
over MIDI ports. By default it opens the **first available existing** input and
output ports, so you can plug in a keyboard and a synth and play without a MIDI
router. Pick ports by name with `--in-port`/`--out-port` (matched by exact name
first, then a case-insensitive substring; an unknown name creates a virtual port
with that name). List what is connected with `--list-ports`. At start the app
prints which port it opened and whether it already existed or was created.

```sh
# List the available MIDI ports.
LIVE_MIDI=1 python scripts/play_m1.py --list-ports

# Play directly from a keyboard into a synth, chosen by name.
LIVE_MIDI=1 python scripts/play_m1.py --key "C major" --tempo 120 --feel 0.5 \
    --voice bass --bars 8 --in-port "Keystation" --out-port "FluidSynth" \
    --out session.mid
```

Play once the count-in ends; the session records for `--bars` bars.

> **Safety:** the default opens the real MIDI devices attached to this machine.
> That is for your own sessions only. Any scripted or automated run must pass
> `--virtual`, which opens the engine's own virtual ports (`accompanist performer
> in` / `accompanist out`) and never touches hardware:

```sh
LIVE_MIDI=1 python scripts/play_m1.py --key "C major" --tempo 120 --feel 0.5 \
    --voice bass --bars 8 --virtual --out session.mid
```

Connect your keyboard to the `accompanist performer in` port and your synth to
the `accompanist out` port.


## Licence

The code is licensed under the GNU General Public License, version 3 or (at your
option) any later version; see `LICENSE`. The licence covers this repository's code
only. Datasets, transcriptions and trained models are not part of the repository,
and each dataset keeps its own terms; several (for example the Aebersold
recordings, JazzSAMBA, MMA Songs and the Jazz Harmony Treebank) are restricted to
non-commercial or private research use, and so are models trained on them.

---

Created by [Martin Klang](https://github.com/pingdynasty). Written by [ten thousand monkeys](https://tenkm.org).
