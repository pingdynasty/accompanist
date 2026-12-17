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

## M1 training fixture

- `m1_dataset/` — a tiny tokenized-id-sequence dataset (`accompanist.dataset`,
  format `accompanist-idseq-v1`): a `meta.json` and a `sequences.jsonl` of four
  note-dense two-bar lines on the default grid, used by the M1 trainer and eval
  tests so they need no `$DATA_DIR`, GPU or network. Regenerate it with
  `python tests/fixtures/make_m1_dataset_fixture.py`.

## M2 band training fixture

- `m2_trainer/` — a tiny split band dataset in the format
  `accompanist.duet.write_band_dataset` emits (`train/`, `validation/`, `test/`,
  each `accompanist-idseq-v1` with `meta.json`, `sequences.jsonl` and a
  `records.jsonl` sidecar, plus a top-level `summary.json`). It is built fully
  offline (no MMA, no network) from eight small synthetic four-bar band scores
  (performer + bass + piano + drums, with per-beat `CHORD` and per-bar `CHORUS`),
  each at three transpositions. Its `meta.json` carries the band tokenizer config
  including `part_names`, so the M2 trainer sizes the vocabulary (317 tokens) over
  the `PART`/`CHORD`/`CHORUS` tokens. The M2 smoke config (`configs/m2_smoke.toml`)
  and the M2 trainer tests point at the `train` split so they need no `$DATA_DIR`,
  GPU or network. Regenerate it with
  `python tests/fixtures/make_m2_trainer_fixture.py`.

## MMA backing fixture

- `mma_backing_sample.mid` — a two-bar `C7 | F7` Swing backing pre-rendered with
  MMA, holding the drum, chord and bass tracks MMA produces. The backing-renderer
  tests read it so they never invoke MMA: they extract the bass part and tokenize
  it offline. Regenerate it (MMA on PATH) with
  `python tests/fixtures/make_mma_backing_fixture.py`.

## groove/

A miniature stand-in for the Groove MIDI Dataset, used by the loader tests so
they need no `$DATA_DIR`. It mirrors the real layout: an `info.csv` index and one
drum MIDI per performance, each two bars of 4/4 General MIDI percussion.

- `info.csv` — three rows with the dataset's columns (style, bpm, time signature,
  split, relative `midi_filename`, …).
- three drum MIDIs with distinct styles, tempos and splits: `rock` (120 bpm,
  train), `jazz/swing` (140 bpm, test) and `funk/groove1` (100 bpm, validation).

## filobass/

A miniature stand-in for the FiloBass dataset, used by the loader tests so they
need no `$DATA_DIR`. It mirrors the real layout: bass transcriptions in
`midi_fully_aligned/`, a score MIDI in `midi_from_score/` carrying the notated
tempo the fully-aligned file omits, and the `notebooks_and_scripts/note_data.csv`
table whose `player` column names the bassist. Regenerate it with
`python make_filobass_fixture.py`.

- `Tune-One` — two bars of a 4/4 bass line (with one double stop) at the nominal
  120 bpm fully-aligned tempo; its score file gives 132 bpm and `note_data.csv`
  names the bassist.
- `Tune-Two` — a second two-bar bass line with no score file and no
  `note_data.csv` row, so it loads with a tokenized sequence but no tempo or
  bassist.

## jazzsamba/

A miniature stand-in for the JazzSAMBA dataset, used by the loader tests so they
need no `$DATA_DIR`. It mirrors the real layout: a `songs.csv` catalog and AMT
stems named `<instrument>.transcribed.derived.mid` under
`async/songs/<basename>/{preferred,alternate}/`. Regenerate it with
`python make_jazzsamba_fixture.py`.

- `00-blue_bossa` — a catalog row with a tempo (160 bpm, 4/4, not swung) and
  `bass` and `trumpet` AMT stems in its preferred take plus a `bass` stem in its
  alternate take. A ground-truth `piano.mid` sits beside the preferred stems and
  an `extras/` saxophone stem beside the song, neither of which the loader reads.
- `01-so_what` — a catalog row leaving its tempo blank (swung), with a
  `saxophone_alto` AMT stem whose five simultaneous notes exceed the voice budget
  so the loader's polyphony fit drops the surplus.

## jht/

A tiny hand-built stand-in for the Jazz Harmony Treebank, used by the chart
loader tests so they need no `$DATA_DIR`. `treebank.json` is a three-tune array
in the corpus's own shape (`title`, `composers`, `year`, `meter`, `key`,
`measures`/`beats`/`chords`, optional `turnaround`):

- `Blue Test` — 4/4 with a bar holding two chords (beats 1 and 3), a skipped bar
  (a sustaining chord, so the token stream still emits an empty bar) and a
  `turnaround` marker.
- `Waltz Test` — 3/4 with chords on beats 1, 2 and 3, and no `turnaround`.
- `Odd Test` — 4/4 with an off-meter beat (beat 5) that the loader clamps to the
  bar's last grid tick.

## mma_songs/

Two tiny, hand-written stand-ins for the MMA Songs archive (not real
copyrighted songs), used by the chart loader tests so they need no `$DATA_DIR`.
Each is an MMA `.mma` file in the archive's own shape:

- `test-standard.mma` — 4/4, exercising a multi-chord bar with a `/` repeat,
  `@beat` placement, the `&` → `b` flat rewrite, a muted `z!` beat, a
  `Begin … End` solo block, a `\`-continued `Set` directive and leading
  `+`/`-` octave and `>N` inversion voicing markers.
- `test-waltz.mma` — 3/4 (a `Time` directive) with chords on beats 1, 2 and 3
  and a `* 2` bar repeat.


