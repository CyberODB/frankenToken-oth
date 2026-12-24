"""CpuMoeExecutor's flag watchdog over its two doorbells (CPU experts, locked-layer fetch), on fake doorbells and a fake clock.

A real stuck doorbell would spin the GPU, so only the decision logic is covered here."""

from types import SimpleNamespace

import pytest

from freetoken.moe import cpu_executor
from freetoken.moe.cpu_executor import CpuMoeExecutor


class Bell:
    def __init__(self, pending=False):
        self.pending, self.served, self.poisoned = pending, 0, 0

    def flag_pending(self):
        return self.pending

    def flag_served(self):
        return self.served

    def poison_flag(self):
        self.poisoned += 1


@pytest.fixture
def rig(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(cpu_executor.time, "monotonic", lambda: clock.now)
    ex = object.__new__(CpuMoeExecutor)
    ex._unhealthy, ex._locked_fetch_ref, ex._ext = False, None, Bell()
    fetch = type("Fetch", (), {})()
    fetch._ext = Bell()
    ex.watch_locked_fetch(fetch)
    suspect = {}

    def run(ticks, each=lambda: None):
        for _ in range(ticks):
            each()
            ex._watchdog_tick(suspect)
            clock.now += 2.0

    return SimpleNamespace(ex=ex, fetch=fetch, run=run)


@pytest.mark.parametrize("which", ["experts", "fetch"])
def test_stuck_doorbell_fails_the_step(rig, which):
    stuck, other = (rig.ex._ext, rig.fetch._ext) if which == "experts" else (rig.fetch._ext, rig.ex._ext)
    stuck.pending = True
    rig.run(5)
    rig.ex.raise_if_unhealthy()  # under 10 s
    rig.run(1)
    assert (stuck.poisoned, other.poisoned) == (1, 0)
    with pytest.raises(RuntimeError, match="watchdog fired"):
        rig.ex.raise_if_unhealthy()
    # the rest of the step is released on every tick, on either doorbell, and the mark stays
    other.pending = True
    rig.run(3)
    assert (stuck.poisoned, other.poisoned) == (4, 3)
    assert rig.ex._unhealthy


def test_slow_but_progressing_fetch_is_left_alone(rig):
    bell = rig.fetch._ext
    bell.pending = True

    def progress():
        bell.served += 1

    rig.run(30, progress)
    assert not rig.ex._unhealthy and bell.poisoned == 0


def test_progress_on_one_doorbell_does_not_hide_the_other(rig):
    rig.ex._ext.pending = rig.fetch._ext.pending = True

    def progress():
        rig.ex._ext.served += 1

    rig.run(6, progress)
    assert rig.ex._unhealthy
    assert (rig.ex._ext.poisoned, rig.fetch._ext.poisoned) == (0, 1)


def test_idle_and_dropped_fetch(rig):
    rig.run(30)
    assert not rig.ex._unhealthy
    rig.fetch._ext.pending = True
    del rig.fetch  # weakref: a dead fetch is no longer watched
    rig.run(30)
    assert not rig.ex._unhealthy
