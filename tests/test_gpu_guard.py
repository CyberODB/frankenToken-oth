"""scripts/gpu-guard.py: when it stops the engine, and when it first asks the router to drop requests."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "gpu-guard.py"
GIB = 1024**3


@pytest.fixture
def guard(monkeypatch, tmp_path):
    monkeypatch.setenv("FT_GUARD_DIR", str(tmp_path))  # the real journal stays out of it
    for name in ("FT_GUARD_SHED", "FT_GUARD_SHED_AT", "FT_GUARD_SHED_COOL_S", "FT_GUARD_SHED_HOLD_S"):
        monkeypatch.delenv(name, raising=False)
    spec = importlib.util.spec_from_file_location("gpu_guard", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _limits(guard, profile="stretch"):
    p = guard.PROFILES[profile]
    return guard.Limits(SimpleNamespace(
        total_gib=16.0, min_free_gib=p["free"], min_ram_gib=p["ram"], soft_ram_gib=p["soft"], page_in=p["page_in"],
        min_commit_gib=p["commit"], samples=p["samples"],
    ))


OK = dict(used=10 * GIB, avail=8.0, cfree=20.0)
LOW_RAM = dict(OK, avail=0.1)
PAGING = dict(OK, avail=0.8, pin=30000.0)
FULL_VRAM = dict(OK, used=15.95 * GIB)


def _run(guard, samples, cancelled=1, start=1000.0):
    """Feed one sample per second. Returns (second of the kill or None, seconds at which the router was asked)."""
    asked = []
    lim = _limits(guard)
    now = [start]

    def post():
        asked.append(int(now[0] - start))
        return cancelled

    shed = guard.Shedder(post=post)
    for i, sample in enumerate(samples):
        now[0] = start + i
        if lim.check(**sample):
            return i, asked
        shed.step(lim, "test", now[0])
    return None, asked


def test_a_breach_must_last_before_it_kills(guard):
    n = guard.PROFILES["stretch"]["samples"]
    assert _run(guard, ([FULL_VRAM] * (n - 1) + [OK]) * 3) == (None, [])
    assert _run(guard, [FULL_VRAM] * n)[0] == n - 1


def test_ram_floors_are_off_while_a_model_loads(guard):
    lim = _limits(guard)
    assert not any(lim.check(**LOW_RAM, phase="load") for _ in range(20))
    assert any(lim.check(**FULL_VRAM, phase="load") for _ in range(20)), "the VRAM floor stays armed"


def test_low_ram_alone_is_not_a_paging_breach(guard):
    assert _run(guard, [dict(PAGING, pin=100.0)] * 30) == (None, [])


def test_paging_asks_the_router_first_and_starts_the_count_again(guard):
    # asked on the 5th sample (second 4); the kill then needs 6 more in a row
    assert _run(guard, [PAGING] * 30) == (10, [4])


def test_the_hard_ram_floor_still_kills_on_time(guard):
    assert _run(guard, [LOW_RAM] * 30) == (5, [4])


@pytest.mark.parametrize("cancelled", [0, -1], ids=["nothing-in-flight", "router-down"])
def test_a_request_drop_that_did_nothing_does_not_delay_the_kill(guard, cancelled):
    assert _run(guard, [PAGING] * 30, cancelled=cancelled) == (5, [4])


def test_full_vram_never_drops_requests(guard):
    assert _run(guard, [FULL_VRAM] * 30) == (5, [])


def test_the_router_is_asked_once_per_cool_down(guard):
    dip = [PAGING] * 5 + [OK] * 5
    assert _run(guard, dip * 8) == (None, [4, 64])


def test_dropping_requests_can_be_turned_off(guard, monkeypatch):
    monkeypatch.setenv("FT_GUARD_SHED", "0")
    assert _run(guard, [PAGING] * 30) == (5, [])


def test_drops_are_journaled(guard, tmp_path):
    _run(guard, [PAGING] * 5)
    [line] = (tmp_path / "journal.jsonl").read_text().splitlines()
    row = json.loads(line)
    assert (row["ev"], row["name"], row["requests"]) == ("shed", "test", 1)
