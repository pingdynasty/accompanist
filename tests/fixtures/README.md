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

