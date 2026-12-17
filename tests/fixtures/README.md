# Test fixtures

Tiny MIDI files for the tokenizer round-trip tests, at 480 pulses per quarter
note.

- `monophonic.mid` — two bars of a C-major scale, one note per beat, on the grid.
- `polyphonic.mid` — two bars of triads (three simultaneous voices), including a
  pitch that ends and immediately restarts on a bar line.

## Evaluation fixture

- `stub_checkpoint/` — a tiny declarative checkpoint (`meta.json`, format
  `accompanist-stub-v1`) for the evaluation smoke test. It names a key and chord
  and drives the stub accompanist, so `make eval-smoke` exercises the real metric
  code end to end without a trained model, GPU, MIDI or network.

## groove/

A miniature stand-in for the Groove MIDI Dataset, used by the loader tests so
they need no `$DATA_DIR`. It mirrors the real layout: an `info.csv` index and one
drum MIDI per performance, each two bars of 4/4 General MIDI percussion.

- `info.csv` — three rows with the dataset's columns (style, bpm, time signature,
  split, relative `midi_filename`, …).
- three drum MIDIs with distinct styles, tempos and splits: `rock` (120 bpm,
  train), `jazz/swing` (140 bpm, test) and `funk/groove1` (100 bpm, validation).
