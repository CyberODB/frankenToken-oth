# Merging upstream FlashML-org/FreeToken v0.2.1 into this fork: problems found

Analysis only, written 2026-11-03. Nothing merged, no files changed except this one.
Done so far: `git remote add upstream https://github.com/FlashML-org/FreeToken.git`,
`git fetch upstream --tags` (adds refs only), and a dry run with
`git merge-tree --write-tree --merge-base=v0.1.2 HEAD v0.2.1` (writes no files).

## Facts

| | |
|---|---|
| This fork | version 0.1.2, 3 commits (Maxritz port `e8545da`, your `7da4771` and `15626b9`) |
| Upstream | tags v0.1.3, v0.2.0, v0.2.1 (2026-10-25), `nightly` |
| Shared history | **none.** `git merge-base` finds no common ancestor, so a plain `git merge` needs `--allow-unrelated-histories` and a manual base |
| Files changed fork vs v0.1.2 | 151 |
| Files changed v0.1.2 to v0.2.1 | 695 |
| Files changed on both sides | 59 |
| Dry-run result (base v0.1.2) | 31 content conflicts, 4 add/add, 5 modify/delete = **40 conflicts** |
| Uncommitted work in E:\freetoken-rocm | `hip_compat.cuh`, `setup.py` modified, so commit or stash first |

## Problems

### 1. The Triton crash is not fixed upstream (blocks Groot-19B either way)
- v0.2.1 still uses `tl.make_block_ptr` in 9 `kernel/fla` files (`chunk_delta_h`, `chunk_fwd`, `chunk_o`, `cumsum`, `kda`, `kda_chunk_delta_h`, `l2norm`, `solve_tril`, `wy_fast`) plus `triton/minimax_m3_sparse.py`.
- Installed `triton-windows 3.9.0.post30` removed block pointers, so the first FLA kernel fails with `NotImplementedError`.
- Upstream pins `triton>=3.6,<3.9` on Linux only. Nothing pins Windows, so merging does not help.
- Fix options: install an older `triton-windows` (3.8.0.post29, 3.7.1.post27 and 3.6.0.post26 exist; **not tested**, and the torch ROCm build may need 3.9), or rewrite about 10 kernel files to tensor descriptors or plain pointers.

### 2. Torch version mismatch
- Upstream v0.2.1 requires `torch>=2.14,<2.15` and `torchvision>=0.29,<0.30`, and its build requires torch 2.14.
- The venv has `torch 2.15.0a0+rocm10.1` (gfx1201 wheels from the ROCm index).
- Upstream resolves torch from the CUDA index (`pytorch-cu130`). That cannot work on an RX 9070, so the `pyproject.toml` conflict must keep the fork's ROCm sources and widen the torch range.
- Upstream notes AMD's ROCm 7.14 image supplies Triton 3.7 for gfx1201. That is a Linux image. There is no evidence in the repo that torch 2.14 ROCm wheels exist for Windows.

### 3. GGUF code was reorganised upstream
- Deleted in v0.2.1 but modified here (modify/delete): `kernel/csrc/gguf/dispatch.h`, `kernel/gguf.py`, `layers/gguf.py`, `models/gguf/dequant.py`, `moe/fused_q4_0.py`.
- Upstream now has `layers/quantization/{configs,embedding,linear,moe}/gguf.py` and `models/gguf/{experts,tensors,mmproj,...}`.
- The fork's GGUF work (Q4_K/Q6_K requant, IQ/K-quant Triton dequant under `kernel/triton/gguf_dequant/`, the Qwen3.5-MoE GGUF loader, tokenizer fix `7da4771`) must be re-applied by hand on the new layout. Check whether upstream now covers it.
- Groot-19B is a GGUF `qwen35moe`, so this is the path that matters for the current model.

### 4. Windows and ROCm patches that conflict in the shared files
Content conflicts include `engine/engine.py`, `kernel/_toolchain.py`, `cpu_moe/cpu_moe_ext.cpp`, `utils.cuh`, `fast_index_copy.cuh`, `kernel/utils.py`, `triton/{activation,e4m3_compat,fp8_pertensor_linear,norm}.py`, `layers/moe.py`, `moe/{expert_banks,host_banks,offload_cache,fused_nvfp4}.py`, `models/qwen3_5_moe/{__init__,gguf,moe}.py`, `utils/hf.py`, `setup.py`, `pyproject.toml`, `README.md`. These need a person to merge each, with a test run after each group (HIP compat in `.cuh`, the toolchain and Windows paths, the MoE offload banks).

### 5. Fork-only files that upstream does not have
Kept as is, no conflict but they must still work after a merge: `hip_compat.cuh`, `kernel/csrc/gguf/jit_shim/*`, `dist/*.ps1`, `dist/patch_upstream.py`, `bin/ft.cmd`, the `.cmd` launchers, `WINDOWS-ROCM.md`, `PORT_REQUIREMENTS.md`, `DIAGNOSTICS.md`. The fork's daemon files `daemon/osproc.py` and `daemon/pidfile.py` auto-merged, but upstream's daemon changed a lot, so retest process start and stop on Windows.

### 6. What a merge would and would not fix
- Fixes: the desktop app's "engine too old, needs 0.2.0 or newer" Calibrate message, plus about 180 upstream commits of fixes and new models.
- Does not fix: the Triton 3.9 block-pointer crash (problem 1), and it adds risk from problems 2 to 4.
- The Calibrate message may come from the desktop app and not the engine. `freetoken-desktop.exe` is running. I did not check what version it reports or how it reads the engine version.

## Rough size of the work
- Merge mechanics: 40 conflicts, mostly in files a person has to read. A solid day or more, not a quick job.
- Re-testing: engine load on the RX 9070 after each group (toolchain, GGUF, MoE banks), since "it merged" proves nothing.
- Problem 1 is separate and has to be solved regardless of the merge.

## Suggested order (not started)
1. Fix problem 1 first, by trying an older `triton-windows`. It is cheap to undo and unblocks Groot-19B on the current fork.
2. If you still want 0.2.x features or Calibrate, do the merge on a new branch, cherry-picking from upstream by area rather than a whole merge.
3. Before that, confirm whether the Calibrate version check lives in the desktop app. If so, the engine merge may not be needed for it.
