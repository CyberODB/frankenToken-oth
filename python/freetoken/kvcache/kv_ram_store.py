"""Idle chats' memory in system RAM (ROCm fork 2026-12-23, off unless FREETOKEN_KV_RAM_GB is set).

When the hybrid radix tree evicts a prefix, its paged KV and its GDN state are copied to plain (pageable) RAM. When a
prompt that starts with that prefix comes back, the copy goes into free pages and re-enters the tree, so the prompt is not
read again. Prior art: SGLang HiCache, vLLM's OffloadingConnector, llama.cpp --cache-ram.

One entry is one tree node: the KV of [start, end) plus, when the node was resumable, the GDN state at ``end``. The hash of
the prefix up to ``start`` and up to ``end`` names it, so entries chain back into a whole prefix.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Iterable

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

GIB = 1 << 30
_BATCH_BYTES = 32 << 20  # per copy step: gathering whole segments on the GPU would need their size again in VRAM


def ram_store_bytes() -> int:
    """The cap from FREETOKEN_KV_RAM_GB; 0 (unset) keeps the store off."""
    return int(max(0.0, float(os.environ.get("FREETOKEN_KV_RAM_GB", "0") or 0)) * GIB)


def _free_ram() -> int | None:
    """Available physical RAM, or None where it is not known (then only the cap applies)."""
    if sys.platform != "win32":
        return None

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "total_page", "avail_page", "total_virt", "avail_virt", "ext")
        ]

    s = Status()
    s.length = ctypes.sizeof(s)
    return s.avail if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None


def prefix_digests(keys: torch.Tensor, ends: Iterable[int]) -> dict[int, bytes]:
    """{end: hash of keys[:end]} for ascending ``ends``, in one pass over the keys."""
    raw = memoryview(keys.to(torch.int64).contiguous().numpy()).cast("B")
    h, pos, out = hashlib.blake2b(digest_size=16), 0, {}
    for end in ends:
        h.update(raw[pos * 8 : end * 8])
        pos = end
        out[end] = h.copy().digest()
    return out


def _nbytes(tensors: Iterable[torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def read_pages(pool, pages: torch.Tensor) -> list[torch.Tensor]:
    """The stored rows of ``pages`` (page numbers), one CPU tensor per page-addressed tensor of ``pool``."""
    out = []
    for buf, dim, per_page in pool.page_tensors():
        n = len(pages)
        shape = list(buf.shape)
        shape[dim] = n * per_page
        dst = torch.empty(shape, dtype=buf.dtype)
        for lo, hi, rows in _batches(buf, dim, per_page, pages):
            dst.narrow(dim, lo * per_page, (hi - lo) * per_page).copy_(buf.index_select(dim, rows))
        out.append(dst)
    return out


def write_pages(pool, pages: torch.Tensor, data: list[torch.Tensor], first_page: int) -> None:
    """Put pages [first_page, first_page + len(pages)) of ``data`` (from ``read_pages``) into ``pages``."""
    for (buf, dim, per_page), src in zip(pool.page_tensors(), data, strict=True):
        for lo, hi, rows in _batches(buf, dim, per_page, pages):
            part = src.narrow(dim, (first_page + lo) * per_page, (hi - lo) * per_page)
            buf.index_copy_(dim, rows, part.to(buf.device))
    pool.forget_exact_copies(pages)


def _batches(buf: torch.Tensor, dim: int, per_page: int, pages: torch.Tensor):
    page_bytes = buf.numel() * buf.element_size() // buf.shape[dim] * per_page
    step = max(1, _BATCH_BYTES // max(1, page_bytes))
    offsets = torch.arange(per_page, device=pages.device)
    for lo in range(0, len(pages), step):
        hi = min(lo + step, len(pages))
        yield lo, hi, (pages[lo:hi, None].long() * per_page + offsets).flatten()


@dataclass
class Entry:
    start: int
    end: int
    start_digest: bytes
    end_digest: bytes
    kv: list[list[torch.Tensor]]  # per pool, per page-addressed tensor
    state: dict[str, torch.Tensor] | None
    nbytes: int


class KVRamStore:
    """LRU store of evicted tree nodes with a hard byte cap."""

    def __init__(self, max_bytes: int, page_size: int, pools: Callable[[], list],
                 free_ram: Callable[[], int | None] = _free_ram) -> None:
        self.max_bytes = max_bytes
        # leave this much RAM to Windows and the expert weights: paging those out costs more than a re-read prompt
        self.min_free_bytes = int(float(os.environ.get("FREETOKEN_KV_RAM_MIN_FREE_GB", "3")) * GIB)
        self.page_size = page_size
        self._pools = pools  # resolved per copy: a rebuild may replace the draft's pool
        self._free_ram = free_ram
        self._entries: OrderedDict[bytes, Entry] = OrderedDict()  # by end digest, oldest first
        self._pinned: set[bytes] = set()
        self.used_bytes = 0
        self.saved_tokens = self.restored_tokens = 0

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self.used_bytes = 0

    # ------------------------------------------------------------------ save
    def wants(self, start: int, digest: bytes, has_state: bool) -> bool:
        """Whether a node [start, end) with this end digest is worth copying."""
        held = self._entries.get(digest)
        if held is not None and held.start <= start and (held.state is not None or not has_state):
            self._entries.move_to_end(digest)  # same tokens, same KV: it is already here
            return False
        # KV without a state is only good as the way to a deeper entry
        return has_state or any(e.start_digest == digest for e in self._entries.values())

    def save(self, start: int, end: int, digests: dict[int, bytes], slots: torch.Tensor,
             state: Callable[[], dict[str, torch.Tensor]] | None) -> bool:
        pools = self._pools()
        pages = slots[:: self.page_size] // self.page_size
        need = len(pages) * sum(
            _nbytes([buf]) // buf.shape[dim] * per_page for p in pools for buf, dim, per_page in p.page_tensors())
        snap = state() if state is not None else None
        need += _nbytes(snap.values()) if snap else 0
        old = self._entries.get(digests[end])
        if old is not None:
            if old.end_digest in self._pinned:
                return False
            self._drop(old)
        if not self._make_room(need):
            return False
        entry = Entry(start, end, digests[start], digests[end], [read_pages(p, pages) for p in pools], snap, need)
        self._entries[entry.end_digest] = entry
        self.used_bytes += need
        self.saved_tokens += end - start
        return True

    def _make_room(self, need: int) -> bool:
        if need > self.max_bytes:
            return False
        for key in list(self._entries):
            free = self._free_ram()
            short = free is not None and free - need < self.min_free_bytes
            if self.used_bytes + need <= self.max_bytes and not short:
                return True
            if key not in self._pinned:
                self._drop(self._entries[key])
        free = self._free_ram()
        return self.used_bytes + need <= self.max_bytes and (free is None or free - need >= self.min_free_bytes)

    def _drop(self, entry: Entry) -> None:
        del self._entries[entry.end_digest]
        self.used_bytes -= entry.nbytes

    # ------------------------------------------------------------------ restore
    def plan(self, keys: torch.Tensor, in_tree: int, resumable: int) -> list[Entry]:
        """Entries that make ``keys`` resumable deeper than ``resumable``, in order; [] when none do.

        ``in_tree`` is how far the tree still holds the KV. The last entry carries the state to resume from.
        """
        ends = sorted({e.end for e in self._entries.values() if e.end <= len(keys)})
        if not ends or ends[-1] <= resumable:
            return []
        digests = prefix_digests(keys, ends)
        chain, best, covered = [], [], in_tree
        for end in ends:
            e = self._entries.get(digests[end])
            if e is None or e.start > covered:
                continue
            if end <= in_tree:  # the tree has the KV, only the state is missing
                if e.state is not None and end > resumable:
                    best = [e]
                continue
            if end > covered:
                chain.append(e)
                covered = end
            if e.state is not None:
                best = list(chain)
        return best

    def pin(self, entries: list[Entry]) -> None:
        """Keep ``entries`` while they are copied back: making room for them can spill other chats into this store."""
        self._pinned = {e.end_digest for e in entries}

    def restore(self, entry: Entry, start: int, slots: torch.Tensor) -> None:
        """Copy the KV of [start, entry.end) into ``slots``."""
        pages = slots[:: self.page_size] // self.page_size
        for pool, data in zip(self._pools(), entry.kv, strict=True):
            write_pages(pool, pages, data, (start - entry.start) // self.page_size)
        self.restored_tokens += entry.end - start

    def touch(self, entries: list[Entry]) -> None:
        for e in reversed(entries):  # the way in stays longer than the depths
            if e.end_digest in self._entries:
                self._entries.move_to_end(e.end_digest)


__all__ = ["KVRamStore", "Entry", "prefix_digests", "ram_store_bytes", "read_pages", "write_pages"]
