# Three-way comparison: our fork / Maxritz ROCm fork / FlashML mainline v0.2.1

Analysis only, written 2026-11-03. No code changed. Companion to UPSTREAM-MERGE-PROBLEMS.md.

## The three trees

| | what it is | version | history |
|---|---|---|---|
| **A. Mainline** FlashML-org/FreeToken | tags v0.1.2 ... v0.2.1 (2026-10-25), `nightly` | 0.2.1 | its own |
| **B. Maxritz fork** (`origin/main`, `e8545da`) | Windows + ROCm port made on top of the v0.1.2 tree | 0.1.2 | unrelated to A (no common ancestor) |
| **C. Our fork** (`HEAD`) | B plus 2 commits by CyberODB | 0.1.2 | B + 2 |

## C versus B (what we added): small
11 files, about 80 lines of code plus launchers and a 350-line README.
- `daemon/osproc.py` +16, `daemon/pidfile.py` +17/-6: Windows process start/stop and pidfile handling.
- `models/gguf/tokenizer.py` +10/-1: GGUF tokenizer fix.
- `kernel/utils.py` -1/+2, `dist/install.ps1` and `dist/run-server.ps1` -1 each.
- `FreeToken-Desktop-ROCm.cmd`, `FreeToken-ROCm-Shell.cmd`, `Start-Daemon-Logged.cmd`, `bin/ft.cmd`, `README.cyberodb.md`.
- Uncommitted in the worktree: `hip_compat.cuh`, `setup.py`.

## B versus the v0.1.2 base (the real port): large
144 files, +9535 / -178. Classified by what happened to each file in mainline v0.2.1:

| class | files | meaning |
|---|---|---|
| **GONE upstream** | 84 | the file no longer exists in v0.2.1, so the port code has nothing to attach to |
| **Changed on both sides** | 49 | needs a hand merge |
| New in both | 4 | `models/{llama,qwen2,qwen3,qwen3_5_moe}/gguf.py` exist in both trees with different content |
| Unchanged upstream | 7 | drops in unchanged |

The 84 gone files are almost all one thing: **the Triton GGUF stack** (`kernel/triton/gguf_dequant/*`, `gguf_gemm/*`, `kernel/gguf.py`, `layers/gguf.py`, `models/gguf/{dequant,dense}.py`, `moe/fused_q4_0.py`). Mainline replaced it with a native ggml-cuda path (`kernel/csrc/ggml`, `layers/quantization/{linear,moe,embedding}/gguf.py`). Also gone: the `dist/*.ps1` Windows installer scripts, `jit_shim/*`, the port docs, `webui/index.html`, `moe/decode_trace.py` and 5 test files.

## What mainline v0.2.1 already has for ROCm (so we need not port it)
Merged from the v0.1.2 to v0.2.1 commits (`0d652e7` RDNA3/RDNA4 runtime foundation #132, `9b585b7`, `0bca88f` Triton 3.8, `7d6490c`, `cc4aa08`, `32056cf`, ...):
- `setup.py` ROCm build path (`_is_rocm`, `_rocm_paths`, finds the venv SDK via `_rocm_sdk_core`), hipcc device builds.
- `utils/arch.py` and `kernel/backend.py`: ROCm detection, gfx arch from env or device, CUDA-only backends gated off on ROCm.
- `csrc/include/freetoken/hip_compat.h` (replaces our `hip_compat.cuh`), `ggml-cuda/vendors/hip.h`, `cpu_moe/gpu_sync_hip.cpp` (HIP stream ops for CPU/hybrid MoE, with ROCm 10 graph capture, which matches our torch `rocm10.1`).
- `docs/install_amd.md`: gfx1100-1103, gfx1200, gfx1201 on **Linux**, ROCm 7.14 container, torch 2.11 (stale; pyproject says 2.14).
- Windows-aware ggml-cpu build in `setup.py` (`sys.platform == "win32"`).

**Mainline is Linux-only for ROCm.** The ROCm docs say Linux container. Its `_rocm_paths` only looks for `libamdhip64.so*`, and the tree has no Windows HIP launcher, installer or event-loop handling. Mainline's own docs say AMD support is "experimental / WIP" (roadmap issue #541).

## What must still be brought forward (the Windows + ROCm layer), by file group

| # | what | source in B/C | needed on v0.2.1? |
|---|---|---|---|
| 1 | **Triton 3.9 block pointers** (not a port item) | n/a | yes, mainline `fla/*` (9 files) + `minimax_m3_sparse.py` still use `make_block_ptr`; pin Triton 3.8 on Windows or rewrite. Pin applied in venv today. |
| 2 | **Windows IPC**: `ipc://` to loopback TCP ports | `server/args.py` | **yes.** mainline still uses `ipc:///tmp/...` |
| 3 | **Windows event loop**: selector policy (zmq needs `add_reader`) | `utils/mp.py`, `server/api_server.py`, plus uvicorn patch | **yes.** no `SelectorEventLoop` in mainline |
| 4 | **Windows daemon**: process and pidfile handling | `daemon/osproc.py`, `daemon/pidfile.py` (ours) | yes, redo on mainline's daemon (changed a lot) |
| 5 | **Windows HIP toolchain**: finding `amdhip64.dll`, hipcc, clang-cl, vcvars, env vars (`HIP_PATH`, `TVM_FFI_ROCM_ARCH_LIST`, `TRITON_OVERRIDE_ARCH`, ...) | `_toolchain.py`, `setup.py`, `dist/run-server.ps1`, `dist/install.ps1` | yes. mainline `_rocm_paths` is Linux-only (`.so`) |
| 6 | **Third-party package patches** | `dist/patch_upstream.py`: tvm_ffi Windows HIP branch, torch cpp_extension `hipified_path is None`, Triton AMD `launch_pdl`, uvicorn loop | yes, independent of FreeToken version (check each is still needed on current wheels) |
| 7 | **Optional CUDA extensions** (`FREETOKEN_SKIP_CUDA_EXT=1`), pinned-memory fallbacks | `setup.py`, `kernel/pinned.py` | verify; mainline has its own ROCm gating in `setup.py` and `backend.py` |
| 8 | **PTX asm gating** (tanh/ex2 approx) and **WMMA `BLOCK_H` >= 16** | `triton/activation.py`, `triton/attention.py` | check; mainline's `#587` QSA tile fix for RDNA may overlap |
| 9 | **GGUF on Windows ROCm**: does mainline's native ggml-cuda build with hipcc on Windows? | not in B; B used Triton GGUF instead | **the big unknown.** `ggml-cuda/vendors/hip.h` exists, but nothing proves it compiles on Windows (`clang-cl`, JIT DLL linking, `jit_shim/*`) |
| 10 | **GGUF behaviour fixes**: Q4_K/Q6_K requant to Q5_1, tokenizer, qwen35moe loader | `models/qwen3_5_moe/gguf.py`, `models/gguf/tokenizer.py`, `moe/*` | re-check against mainline's `layers/quantization/*/gguf.py` and `models/gguf/*`; mainline may already do it |
| 11 | **Browser chat page** | `webui/index.html` | optional |

## Decision points
1. **GGUF path (item 9) decides the plan.**
   - Either mainline's native ggml-cuda GGUF path builds and runs under Windows hipcc. Then we can drop the 84 Triton-GGUF files and carry a thin Windows layer (items 2 to 8, about 15 files).
   - Or it does not build. Then we need to port B's Triton GGUF stack onto mainline's new GGUF loader layout, which is the expensive route (about 80 files plus the integration points).
   - Cheapest way to find out: build `ggml-cuda` from a v0.2.1 checkout on this PC with the venv hipcc, in a scratch directory.
2. **Torch version.** mainline pins torch 2.14.x (build requires it); we run 2.15.0a0 ROCm nightly (rocm10.1). Widening the range is a one-line pyproject change but unproven against the compiled extensions.
3. **Merge method.** the histories are unrelated, so use a new branch from v0.2.1 and re-apply items 2 to 8 and 10 as a small patch series. That patch series could be sent upstream, since mainline already has ROCm hooks for Linux.

## Rough effort (estimates, not measured)
- Thin Windows layer (items 2 to 8): about 15 files, mostly small diffs. Doable, needs a test load per group.
- GGUF native build check (item 9): a few hours to know; depends on `ggml-cuda` compile errors.
- Full Triton-GGUF re-port, only if item 9 fails: a lot of work (84 files plus loader integration).
