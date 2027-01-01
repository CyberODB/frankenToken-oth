"""In-graph decode timestamps: ``FREETOKEN_GRAPH_STAMPS=N`` logs ms per phase every N decode steps.

A one-thread kernel adds the GPU wall-clock time since the previous stamp to a per-(phase, layer)
slot. Stamps are only recorded while a decode graph is being captured (plus one after sampling,
outside the graph, for graph-replayed steps), so eager prefill and warmup add nothing, and with the
variable unset no stamp is captured at all. ``1`` means every 64 steps.

The time between the after-sampling stamp and the next graph's first stamp is the host gap: GPU time
spent outside the graph (input copies, scheduler, token readback), or idle. Gaps over 200 ms
(between requests) are dropped.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from functools import lru_cache
from typing import Callable, Dict, List, Tuple

import torch

from freetoken.utils import init_logger

from .utils import load_jit

logger = init_logger(__name__)

ENV = "FREETOKEN_GRAPH_STAMPS"
MAX_SLOTS = 2048
MAX_GAP_MS = 200


def _every() -> int:
    try:
        n = int(os.environ.get(ENV, "0") or 0)
    except ValueError:
        return 0
    return 64 if n == 1 else max(n, 0)


EVERY = _every()


@lru_cache(maxsize=None)
def _module():
    return load_jit(
        "graph_stamps",
        cuda_files=["graph_stamps.cuh"],
        cuda_wrappers=[("stamp", "graph_stamp"), ("ticks_per_ms", "graph_stamp_ticks_per_ms")],
    )


class GraphStamps:
    def __init__(self, every: int, device: torch.device):
        self.every = every
        self.device = device
        self.mod = _module()
        self.ticks_per_ms = int(self.mod.ticks_per_ms(device.index or 0))
        if self.ticks_per_ms <= 0:
            raise RuntimeError("graph stamps: wall clock rate unavailable")
        self.max_delta = self.ticks_per_ms * MAX_GAP_MS
        self.state = torch.zeros(1 + 2 * MAX_SLOTS, dtype=torch.int64, device=device)
        self.slots: Dict[Tuple[str, int], int] = {}
        self.order: List[str] = []
        self.steps = 0
        self.counter_fn: Callable[[], torch.Tensor | None] | None = None
        self._last_counters: torch.Tensor | None = None
        logger.info(f"[graph-stamps] on: log every {every} decode steps, clock {self.ticks_per_ms} ticks/ms")

    def _slot(self, phase: str, layer: int) -> int:
        key = (phase, layer)
        s = self.slots.get(key)
        if s is None:
            if len(self.slots) >= MAX_SLOTS:
                return -1
            s = self.slots[key] = len(self.slots)
            if phase not in self.order:
                self.order.append(phase)
        return s

    def _launch(self, slot: int) -> None:
        self.mod.stamp(self.state, MAX_SLOTS, slot, self.max_delta)

    def stamp(self, phase: str, layer: int = -1) -> None:
        """Time since the previous stamp goes to ``phase``. Recorded only during graph capture."""
        if torch.cuda.is_current_stream_capturing():
            self._launch(self._slot(phase, layer))

    def mark(self, phase: str) -> None:
        """Like ``stamp`` for a spot between two graphs; the caller skips it when the step replays no graph."""
        self._launch(self._slot(phase, -1))

    def attach_moe(self, cache) -> None:
        """Route-count source for the "routes per step" line (hybrid offload cache only); idempotent.
        Called from both the plain and the speculative decode paths (2026-11-23: the spec path never set it)."""
        if self.counter_fn is None and cache is not None:
            self.counter_fn = lambda: cache.hybrid_stats[1].view(-1, 4) if cache.decode_target == "hybrid" else None

    def after_sample(self) -> None:
        """Called after sampling a graph-replayed step: stamps sampling, logs every N steps."""
        self._launch(self._slot("sampling (outside graph)", -1))
        self.steps += 1
        if self.steps % self.every == 0:
            self._report()

    def _report(self) -> None:
        st = self.state.cpu()
        self.state[1:].zero_()
        acc = st[1 : 1 + MAX_SLOTS].tolist()
        cnt = st[1 + MAX_SLOTS :].tolist()
        n = self.every
        by_phase: Dict[str, float] = {}
        per_layer: Dict[str, Dict[int, float]] = {}
        for (phase, layer), s in self.slots.items():
            ms = acc[s] / self.ticks_per_ms / n
            by_phase[phase] = by_phase.get(phase, 0.0) + ms
            if layer >= 0:
                per_layer.setdefault(phase, {})[layer] = ms
        total = sum(by_phase.values())
        parts = ", ".join(f"{p} {by_phase[p]:.2f}" for p in self.order if by_phase.get(p, 0) > 0)
        gap_steps = cnt[self.slots[("host gap", -1)]] if ("host gap", -1) in self.slots else 0
        logger.info(
            f"[graph-stamps] {n} steps: {total:.2f} ms/step = {parts} "
            f"(ms/step; host gap seen on {gap_steps}/{n} steps)"
        )
        pre = per_layer.get("rest of layer (norm, attn/GDN, shared, router)")
        if pre:
            logger.info(
                "[graph-stamps] rest-of-layer us by layer: "
                + " ".join(f"{l}:{pre[l] * 1000:.0f}" for l in sorted(pre))
            )
        self._report_counters(n)
        _report_laps(n)

    def _report_counters(self, n: int) -> None:
        if self.counter_fn is None:
            return
        cur = self.counter_fn()
        if cur is None:
            return
        cur = cur.cpu()
        prev, self._last_counters = self._last_counters, cur
        if prev is None:
            return
        # counters zeroed since the last report: count from zero (2026-11-23, undo: graph_stamps.py.bak-20261123-stats)
        d = (cur if prev.shape != cur.shape or bool((cur < prev).any()) else cur - prev).tolist()  # rows: layer; cols: missing, fetched, active, steps
        tot = [0, 0, 0]
        rows = []
        for layer, (miss, fetched, active, steps) in enumerate(d):
            if steps <= 0 or active <= 0:
                continue
            hits, cpu = active - miss, miss - fetched
            tot[0] += hits
            tot[1] += fetched
            tot[2] += cpu
            rows.append(f"{layer}:{100 * hits / active:.0f}%/{fetched / steps:.1f}f/{cpu / steps:.1f}c")
        routes = sum(tot)
        if routes:
            logger.info(
                f"[graph-stamps] routes per step: hits {tot[0] / n:.1f}, PCIe fetch {tot[1] / n:.1f}, "
                f"CPU {tot[2] / n:.1f} (hit rate {100 * tot[0] / routes:.1f}%)"
            )
            logger.info("[graph-stamps] by layer hit%/fetch/cpu: " + " ".join(rows))


_stamps: GraphStamps | None = None


def get() -> GraphStamps | None:
    """The process-wide stamper, or None when ``FREETOKEN_GRAPH_STAMPS`` is unset."""
    global _stamps
    if EVERY <= 0:
        return None
    if _stamps is None and torch.cuda.is_available():
        _stamps = GraphStamps(EVERY, torch.device("cuda", torch.cuda.current_device()))
    return _stamps


_scope = ""  # prefix of every phase stamped inside ``scope``


def stamp(phase: str, layer: int = -1) -> None:
    s = get() if EVERY > 0 else None
    if s is not None:
        s.stamp(_scope + phase, layer)


@contextmanager
def scope(prefix: str):
    """Name the stamps inside with ``prefix``: a draft model's layer ids repeat the target's. Time before the block and
    whatever its last stamp leaves over get their own phases."""
    global _scope
    if EVERY <= 0:
        yield
        return
    outer, _scope = _scope, prefix
    try:
        stamp("gap before")
        yield
        stamp("rest")
    finally:
        _scope = outer


# The engine thread's own time over the same steps: ``lap(name)`` gives the time since the previous lap to ``name``.
# It never waits for the GPU, so a lap around a launch is the launch call, not the work it starts.
_laps: Dict[str, float] = {}
_lap_at: float | None = None


def lap(name: str) -> None:
    global _lap_at
    if EVERY <= 0:
        return
    now = time.perf_counter()
    if _lap_at is not None and (ms := (now - _lap_at) * 1000) <= MAX_GAP_MS:
        _laps[name] = _laps.get(name, 0.0) + ms
    _lap_at = now


def _report_laps(n: int) -> None:
    global _lap_at
    if _laps:
        parts = ", ".join(f"{k} {v / n:.3f}" for k, v in _laps.items())
        logger.info(f"[graph-stamps] cpu {n} steps: {sum(_laps.values()) / n:.2f} ms/step = {parts}")
    _laps.clear()
    _lap_at = None  # the report itself is no part of a step


# FREETOKEN_GRAPH_STAMPS_FINE=1 adds stamps inside the layer (norms, GDN steps, router, shared expert).
# Each one is an extra one-thread kernel, so fine runs are slower; compare them with each other only.
FINE = EVERY > 0 and os.environ.get("FREETOKEN_GRAPH_STAMPS_FINE") == "1"


def fine(phase: str, layer: int = -1) -> None:
    if FINE:
        stamp(phase, layer)
