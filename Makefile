.PHONY: test lint format eval-smoke eval train train-wait demo

# The project venv's bin is on PATH (set in the loop's loop.env, which also sets
# DATA_DIR and RUNS_DIR). Gates run on CPU, offline, with no MIDI hardware.

# Fast unit tests, including the tokenizer round-trip on in-repo fixtures.
test:
	pytest

# Static checks.
lint:
	ruff check .

format:
	ruff format .
	ruff check --fix .

# Validation-gate smoke evaluation: the M1 (DEL6) and M2 (DEL5) evaluation suites
# on the tiny fixture checkpoints. Must finish in under two minutes on CPU, with
# no GPU, no MIDI hardware and no network: it writes to a temp dir.
eval-smoke:
	python scripts/eval_smoke.py

# Full evaluation of a checkpoint, writing a report. M1 (DEL6) by default; add
# --m2 for a multi-part M2 band checkpoint (DEL5: form/chord-position, per-part
# harmonic+groove, band responsiveness).
# Example (M1): make eval ARGS="--checkpoint $$RUNS_DIR/<run-id>/ckpt.pt"
# Example (M2): make eval ARGS="--m2 --checkpoint $$RUNS_DIR/<run-id> --choruses 100"
eval:
	python scripts/eval.py $(ARGS)

# Training run with a wall-clock cap, resumable from a checkpoint (DEL4+). Starts
# the run DETACHED and returns at once; the run writes to $$RUNS_DIR/<run-id>/.
# Runs only in Worker tasks, never in a gate.
# Example: make train ARGS="--config configs/m1.toml --run-id m1-001 --max-minutes 110"
train:
	python scripts/train.py $(ARGS)

# Wait on a detached run: exit 0 finished, 1 failed, 3 still running (rerun to
# keep waiting). Waits up to $$TRAIN_WAIT seconds (default 480). Never in a gate.
# Example: make train-wait RUN=m1-001
train-wait:
	python scripts/train.py --wait $(RUN)

# Playable M1 duet demo (DEL7). Offline by default (a scripted performer, no MIDI
# hardware); set LIVE_MIDI=1 and drop --performer to play a real keyboard. See
# the README "Playable demo" section. Example: make demo ARGS="--key 'G major'"
demo:
	python scripts/play_m1.py $(ARGS)
