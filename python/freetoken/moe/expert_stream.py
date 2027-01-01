"""Unpinned MoE layers served from files instead of RAM copies (ROCm Windows fork 2026-12-23, claude-code/claude-opus-5-6).

Two switches, both off by default, both only touch layers that ``--moe-cpu-layers`` leaves unpinned:

* ``FREETOKEN_EXPERT_STREAM=1``: such a layer's gate_up and down banks are read-only views of files, so they need no RAM copy
  and no load time. ``down`` is a byte copy of ffn_down_exps, so it views the GGUF; ``gate_up`` interleaves two tensors, so it views a
  sidecar file that ``python -m freetoken.moe.expert_stream build <model.gguf>`` writes once. No (or a stale) sidecar: gate_up stays a RAM copy.
  A prefill does not touch the views: it reads the rows it needs with threaded file reads into a small pinned ring and sends them on, so a
  long prompt neither page-faults its way through every expert nor grows the working set. Windows keeps what it read as standby cache,
  which counts as available RAM and is dropped when something else needs it. Decode misses still read the views.
* ``FREETOKEN_EXPERT_PREFILL_HITS=1``: a whole-layer prefill copies the experts that already sit in GPU slots from there and moves only the
  others from the host. Works with and without the file views.
* ``FREETOKEN_EXPERT_PREFILL_ROUTED=1``: a prefill of an unpinned layer copies only the experts some token of the chunk picked. Needs several
  slot pools; the rows of the other experts keep stale bytes, which no kernel reads. Off or one pool: the whole layer, as before.
* ``FREETOKEN_EXPERT_READAHEAD=1`` (or the file ``~/.freetoken/expert_readahead.on``, looked up at every layer, so it toggles without a
  restart): on top of the routed prefill, while the GPU computes one layer the next layer's experts are already read into a pinned buffer of
  ``FREETOKEN_EXPERT_READAHEAD_MB`` (192). It is a guess (every expert that is in no slot, the ones the previous prompt chunk picked first):
  once the routing is known, reads that have not started are dropped and whatever is missing is read as before.

Pages decode touches do count as used RAM, so a watcher drops them from the working set (they become standby cache) when available RAM is
under ``FREETOKEN_EXPERT_STREAM_FREE_GB`` (default 3): one view at a time, in turn, until 0.5 GiB above that. ``FREETOKEN_EXPERT_STREAM_THREADS`` (8) and ``FREETOKEN_EXPERT_STREAM_RING_MB`` (128) size the reads.
"""

from __future__ import annotations

import collections
import ctypes
import functools
import json
import os
import sys
import threading
import time

import torch

from freetoken.utils import init_logger
from freetoken.utils.direct_read import read_exact

logger = init_logger(__name__)

_ON = ("1", "true", "yes", "on")
_PIECE = 4 << 20  # one read request
_ALIGN = 1 << 16
_MAGIC = "freetoken-gate-up-v1"

# data_ptr of a file-view bank -> (path, file offset, bytes)
_views: dict[int, tuple[str, int, int]] = {}


def enabled() -> bool:
    return os.environ.get("FREETOKEN_EXPERT_STREAM", "").strip().lower() in _ON


def prefill_hits_enabled() -> bool:
    return os.environ.get("FREETOKEN_EXPERT_PREFILL_HITS", "").strip().lower() in _ON


def prefill_routed_enabled() -> bool:
    return os.environ.get("FREETOKEN_EXPERT_PREFILL_ROUTED", "").strip().lower() in _ON


_AHEAD_FLAG = os.path.join(os.path.expanduser("~"), ".freetoken", "expert_readahead.on")
_AHEAD_MIN_TOKENS = 1024  # shorter chunks pick few experts and leave the GPU phase too short to hide reads behind


def readahead_enabled() -> bool:
    return os.environ.get("FREETOKEN_EXPERT_READAHEAD", "").strip().lower() in _ON or os.path.exists(_AHEAD_FLAG)


def register_view(tensor: torch.Tensor, path: str, offset: int) -> None:
    _views[tensor.data_ptr()] = (path, offset, tensor.numel() * tensor.element_size())


# ---------------------------------------------------------------- sidecar


def sidecar_path(model_path: str) -> str:
    return os.path.splitext(model_path)[0] + ".gate_up.ftbank"


def _source_key(parts) -> list:
    key = []
    for info in parts:
        st = os.stat(info.path)
        key.append([os.path.basename(info.path), st.st_size, st.st_mtime_ns, info.offset, info.nbytes, info.ggml_type, list(info.ne)])
    return key


def build_sidecar(model_path: str, first_layer: int = 0) -> str | None:
    """Write every layer's [E, gate rows | up rows, row] block, page aligned, after a JSON header. None when no layer needs one."""
    import numpy as np

    from freetoken.models.gguf.reader import gguf_tensor_index

    index = gguf_tensor_index(model_path)
    layers, offset = {}, _ALIGN
    n = first_layer
    while f"blk.{n}.ffn_down_exps.weight" in index:
        names = [f"blk.{n}.ffn_{p}_exps.weight" for p in ("gate", "up")]
        if all(x in index for x in names) and index[names[0]].ggml_type == index[names[1]].ggml_type:
            parts = [index[x] for x in names]
            size = sum(p.nbytes for p in parts)
            layers[str(n)] = {"offset": offset, "nbytes": size, "source": _source_key(parts)}
            offset += -(-size // _ALIGN) * _ALIGN
        n += 1
    if not layers:
        return None
    header = json.dumps({"magic": _MAGIC, "layers": layers}).encode()
    assert len(header) < _ALIGN, len(header)
    out = sidecar_path(model_path)
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header.ljust(_ALIGN, b"\0"))
        for i, (blk, entry) in enumerate(layers.items()):
            parts = [index[f"blk.{blk}.ffn_{p}_exps.weight"] for p in ("gate", "up")]
            experts = parts[0].ne[2]
            per = parts[0].nbytes // experts
            block = np.empty((experts, 2, per), dtype=np.uint8)
            for k, info in enumerate(parts):
                block[:, k] = info.data().reshape(experts, per)
            f.seek(entry["offset"])
            f.write(block.data)
            print(f"{i + 1}/{len(layers)} blk.{blk} {entry['nbytes'] / 2**20:.0f} MiB", flush=True)
        f.truncate(offset)
    os.replace(tmp, out)
    return out


@functools.cache
def _open_sidecar(path: str):
    import numpy as np

    if not os.path.isfile(path):
        logger.warning(f"expert stream: {path} not found, gate_up banks stay RAM copies (build it: python -m freetoken.moe.expert_stream build <model.gguf>)")
        return None
    with open(path, "rb") as f:
        try:
            head = json.loads(f.read(_ALIGN).rstrip(b"\0"))
        except ValueError:
            head = {}
    if head.get("magic") != _MAGIC:
        logger.warning(f"expert stream: {path} is not a gate_up sidecar, ignored")
        return None
    return head["layers"], np.memmap(path, dtype=np.uint8, mode="r")


def gate_up_view(model_path: str, blk: int, parts, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
    """The layer's gate_up bank as a file view, or None (no sidecar, or it was built from other files)."""
    if len(parts) == 1:  # the GGUF already stores the fused tensor
        path, offset, data = parts[0].path, parts[0].offset, parts[0].data()
    else:
        path = sidecar_path(model_path)
        opened = _open_sidecar(path)
        entry = opened[0].get(str(blk)) if opened else None
        if entry is None:
            return None
        if entry["source"] != _source_key(parts):
            logger.warning(f"expert stream: {path} does not match blk.{blk} of the model files, that layer stays a RAM copy (rebuild the sidecar)")
            return None
        offset = entry["offset"]
        data = opened[1][offset : offset + entry["nbytes"]]
    view = torch.from_numpy(data).view(dtype).view(shape)
    register_view(view, path, offset)
    return view


# ---------------------------------------------------------------- prefill copy


def _runs(rows) -> list[tuple[int, int]]:
    """Consecutive runs [a, b) of a sorted index array."""
    import numpy as np

    if len(rows) == 0:
        return []
    cut = np.nonzero(np.diff(rows) != 1)[0] + 1
    starts, ends = np.concatenate(([0], cut)), np.concatenate((cut, [len(rows)]))
    return [(int(rows[a]), int(rows[b - 1]) + 1) for a, b in zip(starts, ends)]


class _Ring:
    """Threaded file reads into two pinned halves, one being read while the other one's copy to the GPU runs."""

    def __init__(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from freetoken.kernel.pinned import alloc_pinned_tensor

        half = max(_PIECE, int(float(os.environ.get("FREETOKEN_EXPERT_STREAM_RING_MB", "128")) * 2**20) // 2)
        self.half = half // _PIECE * _PIECE
        self.buf = [alloc_pinned_tensor(self.half, dtype=torch.uint8) for _ in range(2)]
        self.done = [None, None]
        self.turn = 0
        self.read_s = 0.0  # time spent in file reads for the current layer
        self.wait_s = 0.0  # time spent waiting for a half's earlier copy to finish, same layer
        self.slowest_s = 0.0
        threads = max(1, int(os.environ.get("FREETOKEN_EXPERT_STREAM_THREADS", "8")))
        self.threads = threads
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="expert-stream")
        self._local = threading.local()

    def _read(self, path: str, offset: int, addr: int, nbytes: int) -> None:
        read_exact(self._local.__dict__.setdefault("files", {}), path, offset, addr, nbytes)

    def send(self, jobs) -> None:
        """``jobs``: (path, file offset, uint8 device tensor to fill). Returns with the last copies queued on the current stream."""
        batch, used = [], 0
        for path, offset, dst in jobs:
            pos, total = 0, dst.numel()
            while pos < total:
                if used == self.half:
                    self._flush(batch)
                    batch, used = [], 0
                n = min(total - pos, self.half - used)
                batch.append((path, offset + pos, used, dst[pos : pos + n]))
                pos, used = pos + n, used + n
        if batch:
            self._flush(batch)

    def _flush(self, batch) -> None:
        side, self.turn = self.turn, self.turn ^ 1
        t0 = time.perf_counter()
        if self.done[side] is not None:
            self.done[side].synchronize()
        buf = self.buf[side]
        self.wait_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        reads = [
            self._pool.submit(self._read, path, offset + p, buf.data_ptr() + at + p, min(_PIECE, dst.numel() - p))
            for path, offset, at, dst in batch
            for p in range(0, dst.numel(), _PIECE)
        ]
        for r in reads:
            r.result()
        self.read_s += time.perf_counter() - t0
        for _, _, at, dst in batch:
            dst.copy_(buf[at : at + dst.numel()], non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self.done[side] = event


_ring: _Ring | None = None


class _Ahead:
    """One layer's guessed experts, read into a pinned buffer while the GPU still works on the layer before it.

    The buffer holds one block per bank, rows sorted by expert id, so neighbouring experts leave in one copy. ``start`` and ``take``
    run on the scheduler thread; the readers only pop ``todo`` and append to ``ready``, both atomic."""

    def __init__(self, ring: _Ring) -> None:
        from freetoken.kernel.pinned import alloc_pinned_tensor

        self.ring = ring
        self.size = int(float(os.environ.get("FREETOKEN_EXPERT_READAHEAD_MB", "192")) * 2**20)
        self.buf = alloc_pinned_tensor(self.size, dtype=torch.uint8)
        self.copied = None  # event after the last copy out of the buffer
        self.layer = None
        self.picked = {}  # layer -> experts its last long chunk picked (bool row)
        self.todo, self.ready, self.workers = collections.deque(), [], []
        self.wait_s = 0.0
        self.counts = [0, 0, 0, 0]  # guessed, read, used, read on demand; since the last log line

    def _work(self, copied) -> None:
        if copied is not None:
            copied.synchronize()
        while True:
            try:
                expert, rank = self.todo.popleft()
            except IndexError:
                return
            for path, offset, feat, at in self.blocks.values():
                self.ring._read(path, offset + expert * feat, self.buf.data_ptr() + at + rank * feat, feat)
            self.ready.append(expert)

    def stop(self) -> None:
        """Drop the reads that have not started and wait for the others, so nothing writes into the buffer any more."""
        self.todo.clear()
        for w in self.workers:
            try:
                w.result()
            except OSError as e:  # that expert is not in ``ready``, so it is read on demand
                logger.warning(f"expert read-ahead failed (layer {self.layer}): {e}")
        self.workers = []

    def start(self, layer: int, slot_row, blocks: dict) -> None:
        """``slot_row``: the layer's expert -> slot row. ``blocks``: bank -> (path, file offset, bytes per expert)."""
        import numpy as np

        self.stop()
        self.layer, self.ready = layer, []
        absent = np.nonzero(slot_row < 0)[0]
        last = self.picked.get(layer)
        if last is not None:
            absent = np.concatenate((absent[last[absent]], absent[~last[absent]]))
        absent = absent[: self.size // sum(feat for _, _, feat in blocks.values())]
        self.rows = np.sort(absent)
        ranks = np.searchsorted(self.rows, absent)
        self.blocks, at = {}, 0
        for bank, (path, offset, feat) in blocks.items():
            self.blocks[bank] = (path, offset, feat, at)
            at += len(self.rows) * feat
        self.todo.extend(zip(absent.tolist(), ranks.tolist()))
        self.counts[0] += len(absent)
        self.workers = [self.ring._pool.submit(self._work, self.copied) for _ in range(self.ring.threads)]

    def take(self, layer: int, needed):
        """The experts of ``needed`` (sorted ids) that are in the buffer, sorted. Empty when the guess was for another layer."""
        import numpy as np

        t0 = time.perf_counter()
        self.stop()
        self.wait_s = time.perf_counter() - t0
        got = np.intersect1d(needed, np.array(self.ready, dtype=np.int64)) if self.layer == layer else needed[:0]
        for i, n in enumerate((len(self.ready), len(got), len(needed) - len(got)), 1):
            self.counts[i] += n
        self.layer, self.ready = None, []
        return got

    def copy(self, bank: int, flat: torch.Tensor, runs) -> None:
        import numpy as np

        _, _, feat, at = self.blocks[bank]
        for a, b in runs:
            src = at + int(np.searchsorted(self.rows, a)) * feat
            flat[a * feat : b * feat].copy_(self.buf[src : src + (b - a) * feat], non_blocking=True)

    def log(self, tokens: int) -> None:
        guessed, read, used, late = self.counts
        logger.info(f"expert read-ahead, chunk of {tokens} tokens: {guessed} experts guessed, {read} read in time, {used} of those used, {late} read on demand")
        self.counts = [0, 0, 0, 0]


_ahead: _Ahead | None = None


def _file_blocks(cache, layer_id: int) -> dict:
    """bank -> (path, file offset, bytes per expert) for the banks of a layer that a routed prefill reads by expert from a file."""
    from freetoken.moe.offload_cache import _SMALL_BANK_FEAT_BYTES

    blocks = {}
    for bank, ((per_layer, _), feat) in enumerate(zip(cache.banks, cache._row_bytes[cache.layer_layout[layer_id]])):
        source = _views.get(per_layer[layer_id].data_ptr()) if feat >= max(1, _SMALL_BANK_FEAT_BYTES) else None
        if source is not None:
            blocks[bank] = (source[0], source[1], feat)
    return blocks

_UNPICKED = -2  # in the slot row of a layer: no token of this chunk routes there (-1: routed, but in no slot)


def _routed_slots(slot_row: torch.Tensor, topk_ids: torch.Tensor, with_next: bool) -> torch.Tensor:
    """``slot_row`` (expert -> slot or -1) with ``_UNPICKED`` for every expert ``topk_ids`` does not route to.

    A -1 route counts as expert 0, the row the float kernels read for it. ``with_next`` also keeps the expert after each routed one:
    in layouts with padding, MMQ reads past the end of a row into the next."""
    picked = torch.zeros_like(slot_row, dtype=torch.bool)
    picked[topk_ids.reshape(-1).long().clamp_min(0)] = True
    if with_next:
        picked[1:] |= picked[:-1].clone()
    return torch.where(picked, slot_row, _UNPICKED)


def prefill_copy(cache, layer_id: int) -> bool:
    """Fill staging buffer 0 with ``layer_id``'s experts (row == expert id). False: neither switch applies, do the plain copy.

    Call after ``materialize_layer``: with several pools it has dropped every slot the staging buffer overlaps, so a slot that is still
    mapped holds that expert's bytes. With one pool it maps the staging rows themselves, so hits are not usable there, and neither is
    leaving out the experts ``cache.prefill_routes`` (this chunk's routing ids, None = copy all) does not name: a slot would claim them."""
    import numpy as np

    from freetoken.moe.offload_cache import _SMALL_BANK_FEAT_BYTES
    from freetoken.prefill_prof import prefill_profiler

    global _ring, _ahead
    hits_on = prefill_hits_enabled() and len(cache.pool_sizes) > 1 and cache._copy_fused_ok
    sources = [_views.get(per_layer[layer_id].data_ptr()) for per_layer, _ in cache.banks]
    routes, cache.prefill_routes = cache.prefill_routes, None
    next_layer, cache.prefill_next = cache.prefill_next, None
    if len(cache.pool_sizes) < 2:
        routes = None
    if not hits_on and not any(sources) and routes is None:
        return False
    E, layout = cache.num_experts, cache.layer_layout[layer_id]
    misses = everything = [(0, E)]
    early, late, next_row, next_blocks = [], misses, None, None  # misses = early (already read ahead) + late
    hits_on = hits_on and cache._gather_feat_bytes[layout] is not None
    if hits_on or routes is not None:
        slots = cache.slot_for_id[layer_id]
        if routes is not None:
            slots = _routed_slots(slots, routes, any(cache._pad_bytes[layout]))
        # only a long routed chunk reads ahead; the next layer's row comes along in the one GPU sync there is anyway
        ahead_on = routes is not None and routes.shape[0] >= _AHEAD_MIN_TOKENS and readahead_enabled()
        if ahead_on and next_layer is not None and next_layer < len(cache.slot_for_id):
            next_blocks = _file_blocks(cache, next_layer)
        if next_blocks:
            slots, next_row = torch.stack([slots, cache.slot_for_id[next_layer]]).cpu().numpy()
        else:
            slots = slots.cpu().numpy()
        wanted = slots != _UNPICKED
        hit = np.nonzero(slots >= 0)[0] if hits_on else np.empty(0, dtype=np.int64)
        needed = np.nonzero(wanted & (slots < 0) if hits_on else wanted)[0]
        misses = late = _runs(needed)
        if ahead_on and _ahead is not None:
            got = _ahead.take(layer_id, needed)
            early, late = _runs(got), _runs(np.setdiff1d(needed, got))
            _ahead.picked[layer_id] = wanted
        if hits_on:
            cache.prefill_hit_rows += len(hit)
            cache.prefill_total_rows += int(wanted.sum())
        if routes is not None:
            cache.count_routed_prefill(routes.shape[0], int(wanted.sum()), int(wanted.sum()) - len(hit))
        if len(hit):
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

            index = torch.from_numpy(np.stack([hit, slots[hit]]).astype(np.int32)).to(cache.device)
            fast_index_copy_multi_jit(
                cache._gather_stage_ptrs[layout][0],
                cache._gather_pool_ptrs[cache.pool_of_layer[layer_id]],
                cache._gather_feat_bytes[layout],
                index[0].contiguous(),
                index[1].contiguous(),
                torch.tensor([len(hit)], dtype=torch.int64, device=cache.device),
                blocks_per_bank=64,
            )
    jobs = []
    for bank, ((per_layer, _), view, source, feat) in enumerate(zip(cache.banks, cache.stage_views(layer_id, 0), sources, cache._row_bytes[layout])):
        if feat == 0:
            continue
        # the GPU-side gather skips small banks, so those always come whole from the host
        runs = everything if feat < _SMALL_BANK_FEAT_BYTES else misses
        prefill_profiler.bytes += feat * sum(b - a for a, b in runs)
        if source is None:
            for a, b in runs:
                view[a:b].copy_(per_layer[layer_id][a:b])
            continue
        path, offset, _ = source
        flat = view.reshape(-1).view(torch.uint8)
        if runs is misses:
            if early:
                _ahead.copy(bank, flat, early)
            runs = late
        jobs += [(path, offset + a * feat, flat[a * feat : b * feat]) for a, b in runs]
    if early:
        _ahead.copied = torch.cuda.Event()
        _ahead.copied.record()
    if (jobs or next_blocks) and _ring is None:
        _ring = _Ring()
    if jobs:
        _ring.read_s = _ring.wait_s = 0.0
        _ring.send(jobs)
        if prefill_profiler.on:  # parts of the pageable_copy section, not extra time: reads from the file, and waits for the bus
            for name, seconds in (("file_read", _ring.read_s), ("ring_wait", _ring.wait_s)):
                prefill_profiler.t[f"pageable_copy/{name}"] += seconds
                prefill_profiler.n[f"pageable_copy/{name}"] += 1
        # the reads finish before their copy is queued, so the GPU idles here rather than waiting inside a kernel
        if _ring.read_s > _ring.slowest_s:
            _ring.slowest_s = _ring.read_s
            if _ring.read_s > 0.25:
                logger.info(f"expert stream: slowest prefill file read so far {_ring.read_s * 1000:.0f} ms (layer {layer_id})")
    if next_blocks:
        if _ahead is None:
            _ahead = _Ahead(_ring)
        if prefill_profiler.on:
            prefill_profiler.t["pageable_copy/ahead_wait"] += _ahead.wait_s
            prefill_profiler.n["pageable_copy/ahead_wait"] += 1
        _ahead.start(next_layer, next_row, next_blocks)
    elif _ahead is not None and any(_ahead.counts) and routes is not None:  # the chunk's last layer
        _ahead.log(routes.shape[0])
    return True


# ---------------------------------------------------------------- working set


_RELEASE_MARGIN = 2**29  # stop this far above the floor, so one release lasts a while
_WATCH_SECONDS = 0.25
_next_view = 0  # where the next release goes on, so every view gets its turn


def _drop_view(addr: int, nbytes: int) -> None:
    """Drop one view's pages from the working set. VirtualUnlock on a range that is not locked does exactly that (and returns 0)."""
    k32 = ctypes.WinDLL("kernel32")
    k32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.VirtualUnlock(addr, nbytes)


def release_views(floor: float) -> int:
    """Under ``floor`` bytes of available RAM, drop views one at a time until it is ``_RELEASE_MARGIN`` above. At most every view once; returns how many."""
    global _next_view
    if _available_bytes() >= floor:
        return 0
    views = list(_views.items())
    for done in range(1, len(views) + 1):
        addr, (_, _, nbytes) = views[_next_view % len(views)]
        _next_view = (_next_view + 1) % len(views)
        _drop_view(addr, nbytes)
        if _available_bytes() >= floor + _RELEASE_MARGIN:
            return done
    return len(views)


def _available_bytes() -> int:
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "total_page", "avail_page", "total_virt", "avail_virt", "ext")
        ]

    s = Status()
    s.length = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.avail


_watching = False


def start_release_watch() -> None:
    global _watching
    if _watching or not _views or sys.platform != "win32":
        return
    _watching = True
    floor = float(os.environ.get("FREETOKEN_EXPERT_STREAM_FREE_GB", "3")) * 2**30

    def watch() -> None:
        dropped, logged = 0, 0.0
        while True:
            time.sleep(_WATCH_SECONDS)
            before = _available_bytes()
            count = release_views(floor)
            dropped += count
            if count and time.monotonic() - logged >= 10:
                logger.info(f"expert views: dropped {count} of {len(_views)} from the working set, available RAM {before / 2**30:.2f} -> {_available_bytes() / 2**30:.2f} GiB (floor {floor / 2**30:.2f}, {dropped} drops since the last line)")
                dropped, logged = 0, time.monotonic()
            if count == len(_views):
                time.sleep(4)  # every view went: give the pages time to come back before the next round

    threading.Thread(target=watch, name="expert-stream-release", daemon=True).start()


def _main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "build":
        raise SystemExit("usage: python -m freetoken.moe.expert_stream build <model.gguf>")
    t0 = time.time()
    out = build_sidecar(sys.argv[2])
    print(f"wrote {out} ({os.path.getsize(out) / 2**30:.2f} GiB) in {time.time() - t0:.0f} s" if out else "nothing to build: no separate gate / up experts of one type")


if __name__ == "__main__":
    _main()
