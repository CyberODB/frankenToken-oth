"""Routed-expert banks straight from a GGUF's ``blk.N.ffn_{gate,up,down}_exps`` tensors, in their packed ggml rows: pinned host banks for the offload cache, or device banks for resident experts.

Each layer keeps its own ggml types, so each layer gets its own bank shapes: ``gate_up`` [E, 2I, row_bytes] (expert e's gate rows, then its up rows) and ``down`` [E, H, row_bytes]; a layer whose gate_up and down are both float (BF16 / F16 / F32) loads and runs bf16 ([E, 2I, H] and [E, H, I], the fused MoE's dtype), while a mixed float/quant layer keeps the float half in the file's own dtype, as main does.
A GGUF that stores ``ffn_gate_up_exps`` (gemma4) already holds the gate_up rows in that order.
When NVFP4 experts carry per-expert ``.scale`` tensors, every layer also gets ``global`` [E, 4] fp32: the (gate, up, down, 1) weight_scale_2, 1 where a tensor has none.
gpt-oss files carry per-expert gate / up / down biases; every layer then also gets ``gate_up_bias`` [E, 2I] and ``down_bias`` [E, H] bf16 rows, so the bias follows the expert through the slot cache like its weights do."""

from __future__ import annotations

import contextlib
import os

import torch

from freetoken.layers.quantization import QuantKind
from freetoken.layers.quantization.ggml_types import float_dtype, has_expert_scales, mmq_tail_bytes, pad_rows, type_name
from freetoken.utils import init_logger

from .reader import GgufTensorInfo, gguf_tensor_index
from .tensors import float_tensor, weight_scale

logger = init_logger(__name__)


def _expert_rows(info: GgufTensorInfo) -> torch.Tensor:
    """[E, rows, row_bytes] packed ggml rows, or an [E, rows, K] view in the file's float dtype; the
    bank allocation that copies decides bf16 (a whole-layer float layer) or the file's dtype (a mixed one)."""
    k, rows, experts = info.ne
    raw = torch.from_numpy(info.data()).view(experts, rows, info.nbytes // (experts * rows))
    dtype = float_dtype(info.ggml_type)
    return raw if dtype is None else raw.view(dtype)


def _drop_page_cache(info: GgufTensorInfo) -> None:
    if not hasattr(os, "posix_fadvise"):  # Windows
        return
    try:
        fd = os.open(info.path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, info.offset, info.nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


# ROCm Windows fork 2026-11-05: Windows has no O_DIRECT / preadv, so banks filled from the file mmap one page fault at a
# time on one thread. Threaded positional reads straight into the bank instead; FREETOKEN_GGUF_READ_THREADS=0 restores the mmap copy.
_READ_THREADS = int(os.getenv("FREETOKEN_GGUF_READ_THREADS", "8" if os.name == "nt" else "0"))


class _ThreadedReader:
    """A thread pool, each worker with its own unbuffered handle per file; ``read(path, offset, dst)`` fills a contiguous tensor."""

    def __init__(self, workers: int):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        self._local = threading.local()
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="gguf-read")
        self._jobs: list = []

    def _handle(self, path: str):
        files = self._local.__dict__.setdefault("files", {})
        if path not in files:
            files[path] = open(path, "rb", buffering=0)
        return files[path]

    def _read(self, path: str, offset: int, addr: int, nbytes: int) -> None:
        import ctypes

        f = self._handle(path)
        f.seek(offset)
        mv = memoryview((ctypes.c_char * nbytes).from_address(addr)).cast("B")
        done = 0
        while done < nbytes:
            got = f.readinto(mv[done:])
            if not got:
                raise OSError(f"{path}: short read at {offset + done} ({done} of {nbytes} bytes)")
            done += got

    def read(self, path: str, offset: int, dst: torch.Tensor) -> None:
        assert dst.is_contiguous()
        self._jobs.append(self._pool.submit(self._read, path, offset, dst.data_ptr(), dst.numel() * dst.element_size()))

    def wait(self) -> None:
        jobs, self._jobs = self._jobs, []
        for j in jobs:
            j.result()

    def close(self) -> None:
        self.wait()
        self._pool.shutdown()


def _read_rows(reader: _ThreadedReader, info: GgufTensorInfo, dst: torch.Tensor) -> None:
    """Queue reads of ``info``'s [E, rows, row] bytes into ``dst`` (a [E, rows, row] slice of a bank, contiguous per expert)."""
    experts = dst.shape[0]
    per = info.nbytes // experts
    for e in range(experts):
        reader.read(info.path, info.offset + e * per, dst[e])


def _device_bank(shape: tuple[int, ...], ggml_type: int, k: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """An [E, rows, row] device bank; a zero row follows the last one when ggml's MMQ tiles read past it."""
    experts, rows, row = shape
    flat = torch.empty(experts * rows + pad_rows(ggml_type, k), row, dtype=dtype, device=device)
    flat[experts * rows :].zero_()
    return flat[: experts * rows].view(shape)


def resident_expert_bank(info: GgufTensorInfo, device: torch.device) -> torch.Tensor:
    """One stacked ``[E, rows, K]`` expert tensor as a resident device bank, in its packed ggml rows."""
    rows = _expert_rows(info)
    bank = _device_bank(tuple(rows.shape), info.ggml_type, info.ne[0], rows.dtype, device)
    bank.copy_(rows)
    return bank


_Q8_0 = 8  # GGML_TYPE_Q8_0


def _q8_0_row(k: int) -> int:
    return k // 32 * 34


def _q8_0_rows(rows: torch.Tensor, info: GgufTensorInfo) -> torch.Tensor:
    """[E, rows, row_bytes] of one stacked expert tensor, requantized to Q8_0 a few experts at a time."""
    from freetoken.layers.quantization.moe.gguf import _to_q8_0

    out = torch.empty(rows.shape[0], rows.shape[1], _q8_0_row(info.ne[0]), dtype=torch.uint8)
    for e in range(0, rows.shape[0], 16):
        out[e : e + 16].copy_(_to_q8_0(rows[e : e + 16], info.ggml_type, info.ne[0]))
    return out


def _expert_scales(gate_up: list[GgufTensorInfo], down: GgufTensorInfo, experts: int) -> torch.Tensor:
    """[E, 4] fp32 (gate, up, down, 1) weight_scale_2 of one layer's experts."""
    gate, up = gate_up if len(gate_up) == 2 else (gate_up[0], gate_up[0])
    out = torch.ones(experts, 4, dtype=torch.float32)
    for col, info in enumerate((gate, up, down)):
        s = weight_scale(info)
        if s is None:
            continue
        if s.numel() != experts:
            raise NotImplementedError(f"{info.name}: {s.numel()} scales for {experts} experts")
        out[:, col] = s
    return out


def load_gguf_expert_banks(model_path: str, num_layers: int, *, first_layer: int = 0, dummy: bool = False, device: torch.device | None = None):
    """``ExpertBanks`` with one bank per (layer, role): pinned host banks for the offload cache, filled from the file and pinned while later layers load, or resident banks on ``device``."""
    from freetoken.moe import expert_stream
    from freetoken.moe.expert_banks import ExpertBanks
    from freetoken.moe.host_banks import HostBank, PinPipeline, backing_for, map_locked_banks

    index = gguf_tensor_index(model_path)
    scaled = has_expert_scales({name: info.ggml_type for name, info in index.items()})
    # gpt-oss: a bias tensor per expert and role; other families ship none
    biased = f"blk.{first_layer}.ffn_gate_exps.bias" in index
    roles = ("gate_up", "down", "global") if scaled else ("gate_up", "down")
    roles += ("gate_up_bias", "down_bias") if biased else ()
    sources: dict[str, list[torch.Tensor]] = {role: [] for role in roles}
    tails: dict[str, list[int]] = {role: [] for role in roles}
    tags = []
    mapped_bytes = 0
    reader = _ThreadedReader(_READ_THREADS) if _READ_THREADS > 0 and device is None and not dummy else None
    if reader is not None:
        logger.info_rank0(f"GGUF expert banks: threaded file reads ({_READ_THREADS} threads)")
    with PinPipeline() if device is None else contextlib.nullcontext() as pins, contextlib.ExitStack() as stack:
        if reader is not None:
            stack.callback(reader.close)
        for layer in range(num_layers):
            blk = f"blk.{first_layer + layer}"
            down = index[f"{blk}.ffn_down_exps.weight"]
            if f"{blk}.ffn_gate_up_exps.weight" in index:
                gate = index[f"{blk}.ffn_gate_up_exps.weight"]
                parts = [gate]
            else:
                gate, up = index[f"{blk}.ffn_gate_exps.weight"], index[f"{blk}.ffn_up_exps.weight"]
                if gate.ggml_type != up.ggml_type and float_dtype(gate.ggml_type) is not None and float_dtype(up.ggml_type) is not None:
                    raise NotImplementedError(f"{blk}: gate and up experts have different float types")
                parts = [gate, up]
            # gate and up in different ggml types (REAP-pruned files): that layer's gate_up bank is requantized to Q8_0
            promote = len(parts) == 2 and parts[0].ggml_type != parts[1].ggml_type
            gu_type = _Q8_0 if promote else gate.ggml_type
            tags.append(("ggml", type_name(gu_type), type_name(down.ggml_type)))
            tails["gate_up"].append(mmq_tail_bytes(gu_type, gate.ne[0]))
            tails["down"].append(mmq_tail_bytes(down.ggml_type, down.ne[0]))
            if scaled:
                tails["global"].append(0)
            if biased:
                tails["gate_up_bias"].append(0)
                tails["down_bias"].append(0)
            # a whole-layer float layer runs the bf16 fused MoE; a mixed float/quant layer keeps the float half's own dtype
            pure_float = float_dtype(gate.ggml_type) is not None and float_dtype(down.ggml_type) is not None
            rows = [_expert_rows(info) for info in parts]
            if promote and not dummy:
                rows = [_q8_0_rows(r, info) for r, info in zip(rows, parts)]
            elif promote:
                rows = [torch.empty(r.shape[0], r.shape[1], _q8_0_row(info.ne[0]), dtype=torch.uint8) for r, info in zip(rows, parts)]
            d = _expert_rows(down)
            gate_up_shape = (rows[0].shape[0], sum(r.shape[1] for r in rows), rows[0].shape[2])
            experts = rows[0].shape[0]
            gu_dtype, down_dtype = (torch.bfloat16, torch.bfloat16) if pure_float else (rows[0].dtype, d.dtype)
            if device is None:
                backing = backing_for(layer)
                # a locked layer's down bank is a byte copy of ffn_down_exps: view the file instead (gate_up interleaves two tensors, so it stays a copy)
                map_down = not dummy and backing != "cuda" and down_dtype == d.dtype and map_locked_banks(layer)
                down_bank = HostBank.mapped(d) if map_down else HostBank(tuple(d.shape), down_dtype, backing=backing)
                mapped_bytes += down_bank.nbytes if map_down else 0
                # FREETOKEN_EXPERT_STREAM (2026-12-23): gate_up views the sidecar file, which holds it already interleaved
                gate_up_view = None
                if map_down and expert_stream.enabled():
                    expert_stream.register_view(d, down.path, down.offset)
                    if not promote and gu_dtype == rows[0].dtype:
                        gate_up_view = expert_stream.gate_up_view(model_path, first_layer + layer, parts, gate_up_shape, gu_dtype)
                gate_up_bank = HostBank(gate_up_shape, gu_dtype, backing=backing) if gate_up_view is None else HostBank.mapped(gate_up_view)
                mapped_bytes += 0 if gate_up_view is None else gate_up_bank.nbytes
                host = {"gate_up": gate_up_bank, "down": down_bank}
                if scaled:
                    host["global"] = HostBank((experts, 4), torch.float32, backing=backing)
                banks = {role: bank.tensor for role, bank in host.items()}
            else:
                banks = {
                    "gate_up": _device_bank(gate_up_shape, gu_type, gate.ne[0], gu_dtype, device),
                    "down": _device_bank(tuple(d.shape), down.ggml_type, down.ne[0], down_dtype, device),
                }
                if scaled:
                    banks["global"] = torch.empty(experts, 4, dtype=torch.float32, device=device)
            if scaled:
                banks["global"].copy_(_expert_scales(parts, down, experts))
            if biased:
                missing = [f"{blk}.ffn_{p}_exps.bias" for p in ("gate", "up", "down") if f"{blk}.ffn_{p}_exps.bias" not in index]
                if missing:
                    raise NotImplementedError(f"{model_path}: {', '.join(missing)}: the per-expert biases ship on every layer of a gpt-oss file")
                # gpt-oss per-expert biases: gate|up as one [E, 2I] row block, down as [E, H]
                gate_b, up_b, down_b = (
                    float_tensor(index[f"{blk}.ffn_{p}_exps.bias"]).to(torch.bfloat16) for p in ("gate", "up", "down")
                )
                gate_up_bias, down_bias = torch.cat([gate_b, up_b], dim=1), down_b
                for role, rows_bias in (("gate_up_bias", gate_up_bias), ("down_bias", down_bias)):
                    if rows_bias.shape[0] != experts:
                        raise NotImplementedError(f"{blk}.{role}: {tuple(rows_bias.shape)} for {experts} experts")
                    if device is None:
                        host[role] = HostBank(tuple(rows_bias.shape), torch.bfloat16)
                        banks[role] = host[role].tensor
                    else:
                        banks[role] = torch.empty_like(rows_bias, device=device)
                    banks[role].copy_(rows_bias)
            if dummy:
                banks["gate_up"].zero_()
                banks["down"].zero_()
                if biased:
                    banks["gate_up_bias"].zero_()
                    banks["down_bias"].zero_()
            else:
                start = 0
                gate_up_is_view = device is None and host["gate_up"].is_mapped
                for info, r in () if gate_up_is_view else zip(parts, rows):
                    dst = banks["gate_up"][:, start : start + r.shape[1]]
                    if reader is not None and dst.dtype == r.dtype and not promote:
                        _read_rows(reader, info, dst)
                    else:
                        dst.copy_(r)
                    start += r.shape[1]
                down_is_view = device is None and host["down"].is_mapped
                if down_is_view:  # nothing to fill: the bank is the file
                    if reader is not None:
                        reader.wait()
                elif reader is not None and banks["down"].dtype == d.dtype:
                    _read_rows(reader, down, banks["down"])
                    reader.wait()
                else:
                    if reader is not None:
                        reader.wait()
                    banks["down"].copy_(d)
                for info in (*(() if gate_up_is_view else parts), *(() if down_is_view else (down,))):
                    _drop_page_cache(info)
            if device is None:
                pins(layer, host)
            for role, bank in banks.items():
                sources[role].append(bank)
    total = sum(t.numel() * t.element_size() for ts in sources.values() for t in ts)
    logger.info_rank0(f"GGUF expert banks: {num_layers} layers, {total / 2**30:.1f} GiB {'on ' + str(device) if device is not None else 'in host RAM'}")
    if mapped_bytes:
        logger.info_rank0(f"GGUF expert banks: {mapped_bytes / 2**30:.2f} GiB of that are read-only file views (locked layers, FREETOKEN_MAP_LOCKED_BANKS / FREETOKEN_EXPERT_STREAM), not RAM copies")
        expert_stream.start_release_watch()
    # the _bias formats are the gguf layouts plus the per-expert bias bank rows (_BANK_SCHEMAS)
    return ExpertBanks(("gguf_scaled" if scaled else "gguf") + ("_bias" if biased else ""), sources, kind=QuantKind.GGUF, kernel="ggml", layout=None, layer_tags=tags, row_tail_bytes=tails)


__all__ = ["load_gguf_expert_banks", "resident_expert_bank"]
