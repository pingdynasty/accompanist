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
