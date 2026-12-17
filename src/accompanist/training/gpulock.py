"""A cross-process lock so one training run uses the shared GPU at a time.

The lock is a file (``$RUNS_DIR/.gpu.lock``) holding the pid of the live training
process. Acquiring is atomic (``O_CREAT | O_EXCL``). A lock whose pid is no longer
a running process is stale and gets taken over, which covers a run left behind by
a session that timed out. Pid reuse is possible but unlikely on the single shared
machine, and a run keeps refreshing its own status, so a mistaken takeover would
be visible there.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path

__all__ = [
    "LOCK_NAME",
    "lock_path",
    "process_alive",
    "read_lock",
    "holder",
    "acquire",
    "update",
    "release",
]

LOCK_NAME = ".gpu.lock"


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


def read_lock(path: str | Path) -> int | None:
    """The pid recorded in the lock file, or None when absent or unreadable."""
    try:
        text = Path(path).read_text().strip()
    except FileNotFoundError:
        return None
    if not text:
        return None
    try:
        return int(text.split()[0])
    except ValueError:
        return None


def holder(path: str | Path) -> int | None:
    """The live pid holding the lock, or None when the lock is free or stale."""
    pid = read_lock(path)
    if pid is None:
        return None
    return pid if process_alive(pid) else None


def acquire(path: str | Path, pid: int) -> bool:
    """Acquire the lock for ``pid``, returning True on success.

    Refuses while a live process holds it; takes over a stale lock (dead holder).
    The take-over is best effort: on the shared machine the loop runs at most one
    training task per cycle, so two launchers never contend here in practice.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            current = read_lock(path)
            if current is not None and process_alive(current):
                return False
            # Stale lock: drop it and try again.
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as handle:
            handle.write(f"{pid}\n")
        return True


def update(path: str | Path, pid: int) -> None:
    """Record ``pid`` as the current holder (used once the run's pid is known)."""
    Path(path).write_text(f"{pid}\n")


def release(path: str | Path, pid: int) -> None:
    """Release the lock if ``pid`` holds it. A no-op otherwise."""
    if read_lock(path) == pid:
        try:
            Path(path).unlink()
        except FileNotFoundError:
            pass
