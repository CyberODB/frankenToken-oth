"""Octave 3-bit KV cache kernels for RDNA4 (gfx1200/gfx1201), vendored from vLLM 904c9d6.

HIP sources live in ``csrc/octave`` (Apache-2.0, copyright contributors to the vLLM project); the
tvm-ffi bindings replace vLLM's torch op registration. Every op takes caller-allocated outputs and
scratch, so it can run inside graph capture. The cache argument is a uint8 view
``(pages, kv_heads, page_size, slot_bytes)``; any strides that are multiples of 4 work, so
FreeToken's ``[pages, page_size, kv_heads, slot]`` pool is passed as ``cache.transpose(1, 2)``.
"""

from __future__ import annotations

import functools
import pathlib
from typing import TYPE_CHECKING

import torch

from .utils import load_aot

if TYPE_CHECKING:
    from tvm_ffi import Module

_ROOT = pathlib.Path(__file__).parent / "csrc" / "octave"

# Format ids the kernels take: V bits, plus 16 for compact K (OctaveFormat.kernel_code).
FORMAT_CODES = {"octave_k3v4": 4, "octave_k3v3": 3, "octave_k3v3_compact": 19}
HEAD_DIM = 256
ROPE_DIM = 64


def load_module(build_directory: str | None = None) -> Module:
    wrappers = _ROOT / "freetoken"
    sources = [wrappers / f"octave_{name}.cu" for name in ("ops", "decode", "geometry", "prefill", "prefix")]
    return load_aot(
        "octave_rdna4",
        cuda_files=[str(s) for s in sources],
        # the kernels were written and checked as C++17 (vLLM builds them that way)
        extra_cuda_cflags=["-std=c++17"],
        extra_include_paths=[str(_ROOT / "octave_rdna4"), str(_ROOT)],
        build_directory=build_directory,
    )


@functools.cache
def module() -> Module:
    return load_module()


@functools.cache
def _sign_words_cpu() -> torch.Tensor:
    from .octave_ref import sign_bits

    return sign_bits(HEAD_DIM)


_sign_cache: dict[torch.device, torch.Tensor] = {}


def sign_words(device: torch.device) -> torch.Tensor:
    """The 8 int32 sign words of the 256-dim rotation, cached per device."""
    device = torch.device(device)
    words = _sign_cache.get(device)
    if words is None:
        words = _sign_cache[device] = _sign_words_cpu().to(device)
    return words


def slot_bytes(cache_dtype: str = "octave_k3v3_compact") -> int:
    return int(module().slot_bytes(FORMAT_CODES[cache_dtype]))


def cache_store(key, value, cache, slot_mapping, signs, fmt: int, use_geometry: bool = True) -> None:
    module().cache_store(key, value, cache, slot_mapping, signs, fmt, use_geometry)


def decode(out, query, cache, table, q_to_req, q_to_klen, scratch, signs, scale, splits, fmt, use_geometry=True) -> None:
    module().decode(out, query, cache, table, q_to_req, q_to_klen, scratch, signs, float(scale), int(splits), fmt, use_geometry)


def prefill(out, query, key, value, cache, table, starts, lengths, scratch, signs, scale, splits, fmt, use_geometry=True) -> None:
    module().prefill(out, query, key, value, cache, table, starts, lengths, scratch, signs, float(scale), int(splits), fmt, use_geometry)


def window_store(key, value, slot_mapping, positions, wtab, wtags, wlocks, stab, stags, slocks) -> None:
    module().window_store(key, value, slot_mapping, positions, wtab, wtags, wlocks, stab, stags, slocks)


def decode_sparse(
    out, query, cache, table, q_to_req, indices, scratch, signs, scale, splits, fmt,
    positions=None, wtab=None, wtags=None, stab=None, stags=None,
) -> None:
    module().decode_sparse(
        out, query, cache, table, q_to_req, indices, scratch, signs, float(scale), int(splits), fmt,
        positions, wtab, wtags, stab, stags,
    )
