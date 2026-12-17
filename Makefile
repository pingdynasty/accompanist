.PHONY: test lint format eval-smoke eval train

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

# Validation-gate smoke evaluation: the evaluation suite on a tiny fixture
# checkpoint. Must finish in under two minutes on CPU, with no GPU, no MIDI
# hardware and no network. Placeholder until DEL6 lands.
eval-smoke:
	python scripts/eval_smoke.py

# Full evaluation of a checkpoint, writing a report (DEL6). Not yet implemented.
# Example: make eval ARGS="--checkpoint $$RUNS_DIR/<run-id>/ckpt.pt"
eval:
	python scripts/eval.py $(ARGS)

# Training run with a wall-clock cap, resumable from a checkpoint (DEL4+). Runs
# only in Worker tasks, never in a gate. Writes to $$RUNS_DIR/<run-id>/.
# Example: make train ARGS="--config configs/m1.toml --max-minutes 110"
train:
	python scripts/train.py $(ARGS)
