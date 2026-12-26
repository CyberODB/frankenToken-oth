"""Gated DeltaNet prompt kernels with less memory traffic: one walk over the chunks, output included.

Structure from FlashQLA (https://github.com/QwenLM/FlashQLA, MIT); kernels adapted from flash-linear-attention's
(Songlin Yang, Yu Zhang), as chunk.py's are.

chunk.py computes u = A (beta v) and w = A (beta e^g k), stores both, then v_new = u - w h^T. Put together
    v_new = A (beta (v - e^g (k h^T)))
so u, w, v_new and the per-chunk states never have to be stored. Three launches:
    norm_kernel   per (chunk, key head): normalised q and k, q k^T, k k^T, and the running sum of g
    solve_kernel  per (chunk, value head): A, chunk.py's kkt solve with k k^T loaded
    walk_kernel   per (sequence, value head, value slice): state update and output, chunk after chunk

Same maths as chunk.py, not the same bits. On unless FREETOKEN_GDN_FUSED=0, see enabled().

BV=32 with num_stages=1 in the walk is deliberate. BV=64/128 or two stages froze for 0.6-8 s in 10 of 48 bench
processes on gfx1201, cause unknown; this setting did not in 31.
"""
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from freetoken.utils import init_logger

from .index import prepare_chunk_indices
from .op import exp, safe_exp
from .utils import input_guard

logger = init_logger(__name__)

BT = 64
FLAG_FILE = Path.home() / ".freetoken" / "gdn_fused.on"
_announced = False


def enabled() -> bool:
    """FREETOKEN_GDN_FUSED: 0 = off, file = on while FLAG_FILE exists (to compare both in one run), anything else or unset = on."""
    mode = os.environ.get("FREETOKEN_GDN_FUSED", "1").strip().lower()
    return FLAG_FILE.exists() if mode == "file" else mode != "0"


def supports(q: torch.Tensor, v: torch.Tensor) -> bool:
    """One dot per matrix, so K must be 128; other shapes and dtypes stay on chunk.py."""
    return q.shape[-1] == 128 and v.shape[-1] == 128 and v.shape[-2] % q.shape[-2] == 0 and q.dtype == torch.bfloat16


@triton.jit
def norm_kernel(q, k, g, qn, kn, P, KK, gc, cu_seqlens, chunk_indices, H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr,
                BT: tl.constexpr):
    i_c, i_hg = tl.program_id(0), tl.program_id(1)
    i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
    off = (bos * Hg + i_hg) * K
    i = tl.arange(0, BT)
    live = i_t * BT + i < T
    p_q = tl.make_block_ptr(q + off, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
    b_q = tl.where(live[:, None], tl.load(p_q, boundary_check=(0, 1)).to(tl.float32), 0.0)
    b_qn = (b_q / tl.sqrt(tl.sum(b_q * b_q, axis=1) + 1e-6)[:, None]).to(q.dtype.element_ty)
    p_qn = tl.make_block_ptr(qn + off, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
    tl.store(p_qn, b_qn, boundary_check=(0, 1))
    p_k = tl.make_block_ptr(k + off, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
    b_k = tl.where(live[:, None], tl.load(p_k, boundary_check=(0, 1)).to(tl.float32), 0.0)
    b_kn = (b_k / tl.sqrt(tl.sum(b_k * b_k, axis=1) + 1e-6)[:, None]).to(k.dtype.element_ty)
    p_kn = tl.make_block_ptr(kn + off, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
    tl.store(p_kn, b_kn, boundary_check=(0, 1))
    # No gate and no mask here: those differ per value head.
    p_P = tl.make_block_ptr(P + (bos * Hg + i_hg) * BT, (T, BT), (Hg * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    tl.store(p_P, tl.dot(b_qn, tl.trans(b_kn)).to(p_P.dtype.element_ty), boundary_check=(0, 1))
    p_KK = tl.make_block_ptr(KK + (bos * Hg + i_hg) * BT, (T, BT), (Hg * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    tl.store(p_KK, tl.dot(b_kn, tl.trans(b_kn)), boundary_check=(0, 1))
    for j in range(H // Hg):
        off_g = (bos + i_t * BT + i) * H + i_hg * (H // Hg) + j
        b_g = tl.load(g + off_g, mask=live, other=0.0).to(tl.float32)
        tl.store(gc + off_g, tl.sum(tl.where(i[:, None] >= i[None, :], b_g[None, :], 0.0), axis=1), mask=live)


@triton.jit
def block16(p, off, T, row, col, step: tl.constexpr, W: tl.constexpr):
    """16x16 block of a [T, step / W, W] array, zero past the end."""
    p_b = tl.make_block_ptr(p + off, (T, W), (step, 1), (row, col), (16, 16), (1, 0))
    return tl.load(p_b, boundary_check=(0, 1)).to(tl.float32)


@triton.jit
def put16(p, off, T, row, col, b, step: tl.constexpr, W: tl.constexpr):
    p_b = tl.make_block_ptr(p + off, (T, W), (step, 1), (row, col), (16, 16), (1, 0))
    tl.store(p_b, b.to(p.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def vec16(p, off, T, row, H: tl.constexpr):
    p_b = tl.make_block_ptr(p + off, (T,), (H,), (row,), (16,), (0,))
    return tl.load(p_b, boundary_check=(0,)).to(tl.float32)


@triton.jit
def unit_inv16(b_L, n):
    """(I + L)^-1 for a strictly lower 16x16 L with n live rows: chunk.py's forward substitution."""
    i = tl.arange(0, 16)
    b_X = -b_L
    for r in range(2, min(16, n)):
        b_a = tl.where(i < r, tl.sum(tl.where((i == r)[:, None], -b_L, 0.0), 0), 0.0)
        b_a = b_a + tl.sum(b_a[:, None] * b_X, 0)
        b_X = tl.where((i == r)[:, None], b_a, b_X)
    return b_X + (i[:, None] == i[None, :])


@triton.jit
def solve_kernel(KK, g, beta, A, cu_seqlens, chunk_indices, H: tl.constexpr, Hg: tl.constexpr, BT: tl.constexpr):
    i_c, i_h = tl.program_id(0), tl.program_id(1)
    i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
    t0 = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32) * BT
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
    t1, t2, t3 = t0 + 16, t0 + 32, t0 + 48
    oK, oA, oG = (bos * Hg + i_h // (H // Hg)) * BT, (bos * H + i_h) * BT, bos * H + i_h
    i = tl.arange(0, 16)
    low = i[:, None] > i[None, :]
    g0, g1, g2, g3 = vec16(g, oG, T, t0, H), vec16(g, oG, T, t1, H), vec16(g, oG, T, t2, H), vec16(g, oG, T, t3, H)
    b0, b1, b2, b3 = vec16(beta, oG, T, t0, H), vec16(beta, oG, T, t1, H), vec16(beta, oG, T, t2, H), vec16(beta, oG, T, t3, H)

    X00 = unit_inv16(tl.where(low, block16(KK, oK, T, t0, 0, Hg * BT, BT) * safe_exp(g0[:, None] - g0[None, :]), 0.0) * b0[:, None], T - t0)
    X11 = unit_inv16(tl.where(low, block16(KK, oK, T, t1, 16, Hg * BT, BT) * safe_exp(g1[:, None] - g1[None, :]), 0.0) * b1[:, None], T - t1)
    X22 = unit_inv16(tl.where(low, block16(KK, oK, T, t2, 32, Hg * BT, BT) * safe_exp(g2[:, None] - g2[None, :]), 0.0) * b2[:, None], T - t2)
    X33 = unit_inv16(tl.where(low, block16(KK, oK, T, t3, 48, Hg * BT, BT) * safe_exp(g3[:, None] - g3[None, :]), 0.0) * b3[:, None], T - t3)
    L10 = block16(KK, oK, T, t1, 0, Hg * BT, BT) * safe_exp(g1[:, None] - g0[None, :]) * b1[:, None]
    L20 = block16(KK, oK, T, t2, 0, Hg * BT, BT) * safe_exp(g2[:, None] - g0[None, :]) * b2[:, None]
    L21 = block16(KK, oK, T, t2, 16, Hg * BT, BT) * safe_exp(g2[:, None] - g1[None, :]) * b2[:, None]
    L30 = block16(KK, oK, T, t3, 0, Hg * BT, BT) * safe_exp(g3[:, None] - g0[None, :]) * b3[:, None]
    L31 = block16(KK, oK, T, t3, 16, Hg * BT, BT) * safe_exp(g3[:, None] - g1[None, :]) * b3[:, None]
    L32 = block16(KK, oK, T, t3, 32, Hg * BT, BT) * safe_exp(g3[:, None] - g2[None, :]) * b3[:, None]

    X10 = -tl.dot(tl.dot(X11, L10), X00)
    X21 = -tl.dot(tl.dot(X22, L21), X11)
    X32 = -tl.dot(tl.dot(X33, L32), X22)
    X20 = -tl.dot(X22, tl.dot(L20, X00) + tl.dot(L21, X10))
    X31 = -tl.dot(X33, tl.dot(L31, X11) + tl.dot(L32, X21))
    X30 = -tl.dot(X33, tl.dot(L30, X00) + tl.dot(L31, X10) + tl.dot(L32, X20))

    put16(A, oA, T, t0, 0, X00, H * BT, BT)
    put16(A, oA, T, t1, 0, X10, H * BT, BT)
    put16(A, oA, T, t1, 16, X11, H * BT, BT)
    put16(A, oA, T, t2, 0, X20, H * BT, BT)
    put16(A, oA, T, t2, 16, X21, H * BT, BT)
    put16(A, oA, T, t2, 32, X22, H * BT, BT)
    put16(A, oA, T, t3, 0, X30, H * BT, BT)
    put16(A, oA, T, t3, 16, X31, H * BT, BT)
    put16(A, oA, T, t3, 32, X32, H * BT, BT)
    put16(A, oA, T, t3, 48, X33, H * BT, BT)


@triton.jit
def walk_kernel(q, k, v, g, beta, A, P, o, snap, state, state_indices, cu_seqlens, scale, H: tl.constexpr, Hg: tl.constexpr,
                K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    """One value slice of one head, chunk after chunk. Writes the final state in place, so never autotune it with more
    than one setting. The state is kept as [K, BV], the shape both dots want. Blocks are loaded just before their use,
    k twice, to hold less in registers."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
    NT = tl.cdiv(T, BT)
    slot = tl.load(state_indices + i_n).to(tl.int32)
    off_k = (bos * Hg + i_h // (H // Hg)) * K
    off_P = (bos * Hg + i_h // (H // Hg)) * BT
    off_v = (bos * H + i_h) * V
    off_A = (bos * H + i_h) * BT
    off_g = bos * H + i_h
    i = tl.arange(0, BT)

    p_s = tl.make_block_ptr(state + (slot * H + i_h).to(tl.int64) * V * K, (K, V), (1, K), (0, i_v * BV), (K, BV), (0, 1))
    b_h = tl.load(p_s, boundary_check=(0, 1)).to(tl.float32)

    for i_t in range(NT):
        b_hb = b_h.to(k.dtype.element_ty)
        if i_t == NT - 1:
            p_n = tl.make_block_ptr(snap + (i_n * H + i_h).to(tl.int64) * V * K, (K, V), (1, K), (0, i_v * BV), (K, BV), (0, 1))
            tl.store(p_n, b_h.to(p_n.dtype.element_ty), boundary_check=(0, 1))

        p_q = tl.make_block_ptr(q + off_k, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        p_k = tl.make_block_ptr(k + off_k, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        p_v = tl.make_block_ptr(v + off_v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_A = tl.make_block_ptr(A + off_A, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
        p_P = tl.make_block_ptr(P + off_P, (T, BT), (Hg * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
        p_g = tl.make_block_ptr(g + off_g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        p_b = tl.make_block_ptr(beta + off_g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        p_o = tl.make_block_ptr(o + off_v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))

        b_qh = tl.dot(tl.load(p_q, boundary_check=(0, 1)), b_hb)
        b_kh = tl.dot(tl.load(p_k, boundary_check=(0, 1)), b_hb)
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_beta = tl.load(p_b, boundary_check=(0,))
        g_last = tl.load(g + off_g + (min((i_t + 1) * BT, T) - 1) * H)
        b_eg = exp(b_g)
        b_x = ((b_v - b_eg[:, None] * b_kh) * b_beta[:, None]).to(k.dtype.element_ty)
        b_vn = tl.dot(tl.load(p_A, boundary_check=(0, 1)), b_x)

        b_P = tl.load(p_P, boundary_check=(0, 1)).to(tl.float32)
        b_P = tl.where(i[:, None] >= i[None, :], b_P * safe_exp(b_g[:, None] - b_g[None, :]), 0)
        b_o = (b_qh * b_eg[:, None] + tl.dot(b_P.to(k.dtype.element_ty), b_vn.to(k.dtype.element_ty))) * scale
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))

        b_y = (b_vn * safe_exp(g_last - b_g)[:, None]).to(k.dtype.element_ty)
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h = b_h * exp(g_last) + tl.dot(tl.trans(b_k), b_y)

    tl.store(p_s, b_h.to(p_s.dtype.element_ty), boundary_check=(0, 1))


@torch.no_grad()
@input_guard
def fused_gated_delta_rule(q, k, v, g, beta, scale, initial_state, initial_state_indices, cu_seqlens):
    """q, k [1, T, Hg, K] not yet normalised, v [1, T, H, V], g (log gate) and beta [1, T, H]; q, k and v get packed first
    if they are strided views (input_guard). Updates initial_state [slots, H, V, K] in place at initial_state_indices.

    Returns (o, last_in): the output like v, and per sequence the state before its last chunk [n_seqs, H, V, K] in
    float32, which is the boundary the prefix cache snapshots (attention/linear.py, _build_track_metadata)."""
    global _announced
    if not _announced:
        _announced = True
        logger.info("GDN prefill: fused kernels in use (FREETOKEN_GDN_FUSED)")
    _, T, Hg, K = k.shape
    H, V = v.shape[-2:]
    n_seqs, BV = len(cu_seqlens) - 1, 32
    chunks = prepare_chunk_indices(cu_seqlens, BT)

    qn, kn, gc = torch.empty_like(q), torch.empty_like(k), torch.empty_like(g, dtype=torch.float32)
    P = torch.empty(1, T, Hg, BT, device=k.device, dtype=torch.float32)
    KK = torch.empty_like(P)
    norm_kernel[(len(chunks), Hg)](q, k, g, qn, kn, P, KK, gc, cu_seqlens, chunks, H=H, Hg=Hg, K=K, BT=BT, num_warps=4, num_stages=0)

    A = torch.zeros(1, T, H, BT, device=k.device, dtype=k.dtype)
    solve_kernel[(len(chunks), H)](KK, gc, beta, A, cu_seqlens, chunks, H=H, Hg=Hg, BT=BT, num_warps=4)

    o = torch.empty_like(v)
    last_in = torch.empty(n_seqs, H, V, K, device=k.device, dtype=torch.float32)
    walk_kernel[(triton.cdiv(V, BV), n_seqs * H)](
        qn, kn, v, gc, beta, A, P, o, last_in, initial_state, initial_state_indices, cu_seqlens, scale,
        H=H, Hg=Hg, K=K, V=V, BT=BT, BV=BV, num_warps=8, num_stages=1)
    return o, last_in
