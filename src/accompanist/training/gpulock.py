"""A cross-process lock so one training run uses the shared GPU at a time.

The lock is a file (``$RUNS_DIR/.gpu.lock``) holding the pid of the live training
process and a command-line fingerprint of the training worker. Acquiring is atomic
(``O_CREAT | O_EXCL``). A lock is stale, and gets taken over, unless its recorded
pid is both alive and still running the training worker: a lock left behind by a
timed-out session has a dead pid, and a rebooted host can reuse that pid for an
unrelated process, so liveness alone is not enough. The fingerprint is a marker
expected in the holder's command line; the live pid holds the lock only when its
current command line still carries that marker.

The process-identity lookup is injectable so tests stay offline and deterministic
and never depend on real pids.
"""

from __future__ import annotations

import errno
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

__all__ = [
    "LOCK_NAME",
    "WORKER_FINGERPRINT",
    "lock_path",
    "process_alive",
    "read_lock",
    "read_record",
    "holder",
    "acquire",
    "update",
    "release",
]

LOCK_NAME = ".gpu.lock"

# The marker the training worker carries in its command line (``python -m
# accompanist.training.worker ...``). A lock claiming this fingerprint is held
# only while its pid's command line still contains it.
WORKER_FINGERPRINT = "accompanist.training.worker"

CommandLine = Callable[[int], str]


def lock_path(runs_dir: str | Path) -> Path:
    return Path(runs_dir) / LOCK_NAME


def process_alive(pid: int) -> bool:
    """Whether a process with this pid currently exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        if exc.errno == errno.EPERM:
            # The process exists but belongs to another user.
            return True
        raise
    return True


def _default_command_line(pid: int) -> str:
    """The command line of ``pid`` via ``ps``, or "" when it cannot be read."""
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, ValueError):
        return ""
    return result.stdout.strip()


def read_record(path: str | Path) -> tuple[int, str] | None:
    """The ``(pid, fingerprint)`` in the lock file, or None when absent/unreadable.

    The fingerprint is empty for a lock written without one.
    """
    try:
        text = Path(path).read_text().strip()
    except FileNotFoundError:
        return None
    if not text:
        return None
    parts = text.split(None, 1)
    try:
        pid = int(parts[0])
    except ValueError:
        return None
    fingerprint = parts[1].strip() if len(parts) > 1 else ""
    return pid, fingerprint


def read_lock(path: str | Path) -> int | None:
    """The pid recorded in the lock file, or None when absent or unreadable."""
    record = read_record(path)
    return record[0] if record else None


def _is_held(record: tuple[int, str], command_line: CommandLine) -> bool:
    """Whether ``record`` names a live process still running the training worker."""
    pid, fingerprint = record
    if not process_alive(pid):
        return False
    if not fingerprint:
        # No fingerprint to verify against: fall back to liveness so a lock we
        # cannot check is not stolen from a possibly-live holder.
        return True
    try:
        cmdline = command_line(pid)
    except Exception:  # noqa: BLE001 - cannot verify identity; assume still held
        return True
    return fingerprint in cmdline


def holder(
    path: str | Path,
    *,
    command_line: CommandLine | None = None,
) -> int | None:
    """The live pid holding the lock, or None when the lock is free or stale."""
    record = read_record(path)
    if record is None:
        return None
    resolve = command_line or _default_command_line
    return record[0] if _is_held(record, resolve) else None


def acquire(
    path: str | Path,
    pid: int,
    fingerprint: str = WORKER_FINGERPRINT,
    *,
    command_line: CommandLine | None = None,
) -> bool:
    """Acquire the lock for ``pid``, returning True on success.

    Refuses while a live process whose command line matches the recorded
    fingerprint holds it; takes over an otherwise stale lock (dead holder, or a
    reused pid now running something else). The take-over is best effort: on the
    shared machine the loop runs at most one training task per cycle, so two
    launchers never contend here in practice.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    resolve = command_line or _default_command_line
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            record = read_record(path)
            if record is not None and _is_held(record, resolve):
                return False
            # Stale lock: drop it and try again.
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as handle:
            handle.write(f"{pid} {fingerprint}\n")
        return True


def update(path: str | Path, pid: int, fingerprint: str = WORKER_FINGERPRINT) -> None:
    """Record ``pid`` as the current holder (used once the run's pid is known)."""
    Path(path).write_text(f"{pid} {fingerprint}\n")


def release(path: str | Path, pid: int) -> None:
    """Release the lock if ``pid`` holds it. A no-op otherwise."""
    if read_lock(path) == pid:
        try:
            Path(path).unlink()
        except FileNotFoundError:
            pass
