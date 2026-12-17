"""Tests for the GPU lock: acquire, refuse, fingerprint-aware stale takeover.

The process-identity lookup is injected so these stay offline and deterministic:
a live pid is modelled with ``os.getpid()`` and a dead one with ``_dead_pid()``,
and the command line each pid reports is supplied by a fake map.
"""

import os

from accompanist.training import gpulock

WORKER = gpulock.WORKER_FINGERPRINT


def _cmdline(mapping):
    """A command-line lookup returning the mapped string, or "" for unknown pids."""
    return lambda pid: mapping.get(pid, "")


def _worker_cmd(run_id="r"):
    return f"/usr/bin/python3 -m {WORKER} --run-id {run_id}"


def test_acquire_then_free(tmp_path):
    lock = tmp_path / ".gpu.lock"
    me = os.getpid()
    cmd = _cmdline({me: _worker_cmd()})
    assert gpulock.acquire(lock, me, command_line=cmd) is True
    assert gpulock.read_lock(lock) == me
    assert gpulock.holder(lock, command_line=cmd) == me
    gpulock.release(lock, me)
    assert gpulock.read_lock(lock) is None
    assert gpulock.holder(lock, command_line=cmd) is None


def test_refuses_while_live_worker_holds(tmp_path):
    lock = tmp_path / ".gpu.lock"
    me = os.getpid()
    # The holder's pid is alive and its command line still carries the worker
    # marker: a genuine live run holds the lock.
    cmd = _cmdline({me: _worker_cmd()})
    assert gpulock.acquire(lock, me, command_line=cmd) is True
    assert gpulock.acquire(lock, me + 1, command_line=cmd) is False
    assert gpulock.read_lock(lock) == me
    assert gpulock.holder(lock, command_line=cmd) == me


def test_takes_over_dead_pid(tmp_path):
    lock = tmp_path / ".gpu.lock"
    dead = _dead_pid()
    gpulock.update(lock, dead)
    cmd = _cmdline({})  # the dead pid reports nothing
    assert gpulock.holder(lock, command_line=cmd) is None, "a dead holder is stale"
    me = os.getpid()
    assert gpulock.acquire(lock, me, command_line=_cmdline({me: _worker_cmd()})) is True
    assert gpulock.read_lock(lock) == me


def test_takes_over_reused_pid(tmp_path):
    lock = tmp_path / ".gpu.lock"
    me = os.getpid()
    # The recorded pid is alive after a reboot but now runs an unrelated process,
    # so its command line no longer carries the worker marker: the lock is stale.
    gpulock.update(lock, me)
    reused = _cmdline({me: "/sbin/launchd"})
    assert gpulock.holder(lock, command_line=reused) is None
    assert gpulock.acquire(lock, me + 1, command_line=reused) is True
    assert gpulock.read_lock(lock) == me + 1


def test_missing_fingerprint_falls_back_to_liveness(tmp_path):
    lock = tmp_path / ".gpu.lock"
    me = os.getpid()
    # A lock written without a fingerprint cannot be verified, so a live pid is
    # treated as holding it (the command-line lookup is never consulted).
    lock.write_text(f"{me}\n")

    def _boom(pid):
        raise AssertionError("command line must not be consulted without a fingerprint")

    assert gpulock.holder(lock, command_line=_boom) == me
    assert gpulock.acquire(lock, me + 1, command_line=_boom) is False


def test_release_only_by_holder(tmp_path):
    lock = tmp_path / ".gpu.lock"
    me = os.getpid()
    gpulock.acquire(lock, me, command_line=_cmdline({me: _worker_cmd()}))
    gpulock.release(lock, me + 1)  # not the holder: no-op
    assert gpulock.read_lock(lock) == me


def test_read_record_parses_pid_and_fingerprint(tmp_path):
    lock = tmp_path / ".gpu.lock"
    gpulock.update(lock, 4321, "accompanist.training.worker")
    assert gpulock.read_record(lock) == (4321, "accompanist.training.worker")
    assert gpulock.read_lock(lock) == 4321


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
