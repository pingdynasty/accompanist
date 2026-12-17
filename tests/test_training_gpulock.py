"""Tests for the GPU lock: acquire, refuse while held, stale-pid takeover."""

import os

from accompanist.training import gpulock


def test_acquire_then_free(tmp_path):
    lock = tmp_path / ".gpu.lock"
    assert gpulock.acquire(lock, os.getpid()) is True
    assert gpulock.read_lock(lock) == os.getpid()
    assert gpulock.holder(lock) == os.getpid()
    gpulock.release(lock, os.getpid())
    assert gpulock.read_lock(lock) is None
    assert gpulock.holder(lock) is None


def test_refuses_while_held_by_live_process(tmp_path):
    lock = tmp_path / ".gpu.lock"
    # A live pid other than ours: the current process holds it.
    assert gpulock.acquire(lock, os.getpid()) is True
    # A second acquirer (any pid) must be refused while the holder is alive.
    assert gpulock.acquire(lock, os.getpid() + 1) is False
    assert gpulock.read_lock(lock) == os.getpid()


def test_takes_over_stale_lock(tmp_path):
    lock = tmp_path / ".gpu.lock"
    dead_pid = _dead_pid()
    gpulock.update(lock, dead_pid)
    assert gpulock.holder(lock) is None, "a dead holder means the lock is free"
    assert gpulock.acquire(lock, os.getpid()) is True
    assert gpulock.read_lock(lock) == os.getpid()


def test_release_only_by_holder(tmp_path):
    lock = tmp_path / ".gpu.lock"
    gpulock.acquire(lock, os.getpid())
    gpulock.release(lock, os.getpid() + 1)  # not the holder: no-op
    assert gpulock.read_lock(lock) == os.getpid()


def test_process_alive(tmp_path):
    assert gpulock.process_alive(os.getpid()) is True
    assert gpulock.process_alive(_dead_pid()) is False
    assert gpulock.process_alive(0) is False


def _dead_pid() -> int:
    """A pid that is (almost certainly) not a running process."""
    pid = 2_000_000
    while gpulock.process_alive(pid):
        pid += 1
    return pid
