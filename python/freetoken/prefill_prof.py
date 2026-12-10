"""Prefill chunk profiler (measurement, ROCm fork 2026-12-06, claude-code/claude-opus-5-5). Off by default.

On when FREETOKEN_PREFILL_PROFILE=1 or the file ~/.freetoken/prefill_prof.on exists (checked once per prefill
forward, so it toggles without a restart). When on, every prefill forward logs one line to the serve log: wall
time, and time inside named sections (MoE, full attention, linear attention, the whole-layer pageable expert
copy of unpinned MoE layers). Each section syncs the GPU on entry and exit, so the parts add up to wall time
minus the untimed rest; the syncs cost a little overlap, so wall time with the profiler on runs a bit slower.
Undo: delete the flag file / unset the env. A profiler error logs a warning and serving carries on."""

from __future__ import annotations

import contextlib
import os
import time
from collections import defaultdict

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

_ENV = os.getenv("FREETOKEN_PREFILL_PROFILE", "").strip().lower() in ("1", "true", "yes", "on")
_FLAG = os.path.join(os.path.expanduser("~"), ".freetoken", "prefill_prof.on")


class PrefillProfiler:
    def __init__(self) -> None:
        self.on = False  # True only inside a profiled prefill forward
        self.t = defaultdict(float)
        self.n = defaultdict(int)
        self.bytes = 0
        self.depth = 0

    @contextlib.contextmanager
    def forward(self, batch):
        if batch.is_decode or not (_ENV or os.path.exists(_FLAG)):
            yield
            return
        self.on, self.bytes, self.depth = True, 0, 0
        self.t.clear()
        self.n.clear()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            self.on = False
            try:
                toks = int(getattr(batch, "input_ids", torch.empty(0)).numel())
                parts = " ".join(f"{k} {v:.2f}s/{self.n[k]}" for k, v in sorted(self.t.items(), key=lambda kv: -kv[1]))
                rate = f" ({self.bytes / 2**30:.2f} GiB, {self.bytes / 2**30 / self.t['pageable_copy']:.1f} GiB/s)" if self.t.get("pageable_copy") else ""
                logger.info(f"[prefill-prof] {toks} tok wall {wall:.2f}s | {parts}{rate}")
            except Exception as exc:  # measurement only
                logger.warning(f"[prefill-prof] report failed: {exc}")

    @contextlib.contextmanager
    def section(self, name: str, nbytes: int = 0):
        if not self.on:
            yield
            return
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            self.t[name] += time.perf_counter() - t0
            self.n[name] += 1
            self.bytes += nbytes


def enabled() -> bool:
    return _ENV or os.path.exists(_FLAG)


class Laps:
    """Wall time between named points of one scheduler iteration; ``sync=True`` points wait for the GPU first."""

    def __init__(self) -> None:
        self.t0 = self.last = time.perf_counter()
        self.parts: list[tuple[str, float]] = []

    def lap(self, name: str, sync: bool = True) -> None:
        if sync:
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.parts.append((name, now - self.last))
        self.last = now

    def log(self, what: str) -> None:
        total = self.last - self.t0
        logger.info(f"[prefill-prof] {what} total {total:.2f}s | " + " ".join(f"{k} {v:.2f}s" for k, v in self.parts if v >= 0.005))


prefill_profiler = PrefillProfiler()
