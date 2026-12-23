"""Build the JIT kernels a GGUF model on this ROCm setup needs, so the first start doesn't compile them. Run by win-rocm-build.cmd.

ggml and octave are cached by absolute source path, so every checkout needs its own build; the others are cached by content in ~/.cache/freetoken/jit and shared.
"""

import time

import torch  # noqa: F401  (loads the ROCm runtime DLLs first)

from freetoken.kernel import _cpu_moe, ggml, jit, octave
from freetoken.kernel.fast_index_copy import _fast_index_copy_multi_fn
from freetoken.kernel.index import _index_fn
from freetoken.kernel.store import _store_fn

# Row sizes and block counts seen in the cache of the live Qwen4-35B-A3B setup.
BUILDS = {
    "ggml": ggml._module,
    "octave": octave.module,
    "host": jit.host,
    **{f"index {n}": lambda n=n: _index_fn(n) for n in (256, 4096)},
    **{f"store {n}": lambda n=n: _store_fn(n) for n in (1024, 2048)},
    **{
        f"fast_index_copy {b}": lambda b=b: _fast_index_copy_multi_fn(num_threads=1024, blocks_per_bank=b)
        for b in (8, 64)
    },
}

for i, (name, build) in enumerate(BUILDS.items(), 1):
    start = time.time()
    build()
    print(f"{i}/{len(BUILDS)} {name} ok, {time.time() - start:.0f} s", flush=True)
print("cpu_moe", _cpu_moe.__file__)
