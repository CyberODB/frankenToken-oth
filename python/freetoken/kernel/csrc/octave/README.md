# Octave RDNA4 3-bit KV kernels (vendored)

HIP kernels for the Octave KV cache formats (`octave_k3v3_compact` and others) on gfx1200/gfx1201,
copied unchanged from vLLM commit 904c9d607ac380798c413f948bc39ac0548798d8
(`csrc/attention/octave_rdna4/` and `csrc/attention/octave_format.cuh`).
Copyright contributors to the vLLM project (Octave KV by the vLLM/AMD ROCm authors), Apache-2.0, see `LICENSE`.

FreeToken changes: the `TORCH_LIBRARY_FRAGMENT(_C)` bindings are replaced by the tvm-ffi
bindings in `freetoken/octave_ops.cu`; each `.hip` file is built as its own translation unit
through a one-line `.cu` wrapper in `freetoken/`. Ported into Maxritz's Windows/ROCm fork of FreeToken.
`octave_rdna4/geometry.hip` also has a kernel of our own, `sparse_direct`: a faster `sparse_wmma` with the same
output bits, for the compact 3-bit format with bf16. It is on by default; `FREETOKEN_OCTAVE_SPARSE_DIRECT=0` goes back
to vLLM's (`file`: vLLM's only while `~/.freetoken/octave_direct.off` exists). `launch_decode_sparse` takes a `direct` flag for it. Everything else in the vendored files is unchanged.
Tests: `tests/kernels/test_octave_rdna4.py`, against the PyTorch reference in `kernel/octave_ref.py`.
