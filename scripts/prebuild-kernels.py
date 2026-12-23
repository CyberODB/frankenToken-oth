"""Build the JIT kernels a GGUF model on this ROCm setup needs, so the first start doesn't compile them. Run by win-rocm-build.cmd.

The kernel cache is keyed by absolute source paths: every checkout needs its own build, a copied cache is never used.
"""

import time

import torch  # noqa: F401  (loads the ROCm runtime DLLs first)

from freetoken.kernel import _cpu_moe, ggml, octave, radix
from freetoken.kernel.fast_index_copy import _jit_fast_index_copy_multi_module
from freetoken.kernel.index import _jit_index_module, num_splits_for
from freetoken.kernel.store import _jit_store_module

# Row sizes and block counts seen in the cache of the live Qwen4-35B-A3B setup.
BUILDS = {
    "ggml": ggml._module,
    "octave": octave.module,
    "radix": radix._load_radix_module,
    **{f"index {n}": lambda n=n: _jit_index_module(n, num_splits=num_splits_for(n)) for n in (256, 4096)},
    **{f"store {n}": lambda n=n: _jit_store_module(n) for n in (1024, 2048)},
    **{
        f"fast_index_copy {b}": lambda b=b: _jit_fast_index_copy_multi_module(num_threads=1024, blocks_per_bank=b)
        for b in (8, 64)
    },
}

for i, (name, build) in enumerate(BUILDS.items(), 1):
    start = time.time()
    build()
    print(f"{i}/{len(BUILDS)} {name} ok, {time.time() - start:.0f} s", flush=True)
print("cpu_moe", _cpu_moe.__file__)
