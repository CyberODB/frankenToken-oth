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

Pages decode touches do count as used RAM, so a watcher drops them from the working set (they become standby cache) when available RAM is
under ``FREETOKEN_EXPERT_STREAM_FREE_GB`` (default 3). ``FREETOKEN_EXPERT_STREAM_THREADS`` (8) and ``FREETOKEN_EXPERT_STREAM_RING_MB`` (128) size the reads.
"""

from __future__ import annotations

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
        self.slowest_s = 0.0
        threads = max(1, int(os.environ.get("FREETOKEN_EXPERT_STREAM_THREADS", "8")))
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
        if self.done[side] is not None:
            self.done[side].synchronize()
        buf = self.buf[side]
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

    global _ring
    hits_on = prefill_hits_enabled() and len(cache.pool_sizes) > 1 and cache._copy_fused_ok
    sources = [_views.get(per_layer[layer_id].data_ptr()) for per_layer, _ in cache.banks]
    routes, cache.prefill_routes = cache.prefill_routes, None
    if len(cache.pool_sizes) < 2:
        routes = None
    if not hits_on and not any(sources) and routes is None:
        return False
    E, layout = cache.num_experts, cache.layer_layout[layer_id]
    misses = everything = [(0, E)]
    hits_on = hits_on and cache._gather_feat_bytes[layout] is not None
    if hits_on or routes is not None:
        slots = cache.slot_for_id[layer_id]
        if routes is not None:
            slots = _routed_slots(slots, routes, any(cache._pad_bytes[layout]))
        slots = slots.cpu().numpy()
        wanted = slots != _UNPICKED
        hit = np.nonzero(slots >= 0)[0] if hits_on else np.empty(0, dtype=np.int64)
        misses = _runs(np.nonzero(wanted & (slots < 0) if hits_on else wanted)[0])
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
    for (per_layer, _), view, source, feat in zip(cache.banks, cache.stage_views(layer_id, 0), sources, cache._row_bytes[layout]):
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
        jobs += [(path, offset + a * feat, flat[a * feat : b * feat]) for a, b in runs]
    if jobs:
        if _ring is None:
            _ring = _Ring()
        _ring.read_s = 0.0
        _ring.send(jobs)
        # the reads finish before their copy is queued, so the GPU idles here rather than waiting inside a kernel
        if _ring.read_s > _ring.slowest_s:
            _ring.slowest_s = _ring.read_s
            if _ring.read_s > 0.25:
                logger.info(f"expert stream: slowest prefill file read so far {_ring.read_s * 1000:.0f} ms (layer {layer_id})")
    return True


# ---------------------------------------------------------------- working set


def release_views() -> None:
    """Drop every view's pages from the working set. VirtualUnlock on a range that is not locked does exactly that (and returns 0)."""
    if sys.platform != "win32":
        return
    k32 = ctypes.WinDLL("kernel32")
    k32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    for addr, (_, _, nbytes) in list(_views.items()):
        k32.VirtualUnlock(addr, nbytes)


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
        while True:
            time.sleep(1)
            if _available_bytes() < floor:
                release_views()
                time.sleep(4)

    threading.Thread(target=watch, name="expert-stream-release", daemon=True).start()


def _main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "build":
        raise SystemExit("usage: python -m freetoken.moe.expert_stream build <model.gguf>")
    t0 = time.time()
    out = build_sidecar(sys.argv[2])
    print(f"wrote {out} ({os.path.getsize(out) / 2**30:.2f} GiB) in {time.time() - t0:.0f} s" if out else "nothing to build: no separate gate / up experts of one type")


if __name__ == "__main__":
    _main()
