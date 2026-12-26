"""Octave RDNA4 3-bit KV kernels (vendored from vLLM 904c9d6) against the PyTorch reference.

Shapes follow Qwen4-35B-A3B's QSA layers: 16 query heads, 2 KV heads, head size 256, 64 rotary dims,
64-token pages. Every op is checked on random data; `decode_sparse` is the one the engine uses.
"""

from __future__ import annotations

import math

import pytest
import torch

if not torch.cuda.is_available() or torch.version.hip is None:
    pytest.skip("Octave RDNA4 kernels need a ROCm GPU", allow_module_level=True)
_ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
if _ARCH not in ("gfx1200", "gfx1201"):
    pytest.skip(f"Octave RDNA4 kernels need gfx1200/gfx1201, got {_ARCH}", allow_module_level=True)

from freetoken.kernel import octave  # noqa: E402
from freetoken.kernel import octave_ref as ref  # noqa: E402

DEV = torch.device("cuda")
FMT_NAME = "octave_k3v3_compact"
FMT = ref.OctaveFormat.from_cache_dtype(FMT_NAME, 256, 64)
CODE = octave.FORMAT_CODES[FMT_NAME]
D, HQ, HKV, PAGE = 256, 16, 2, 64
SCALE = D**-0.5


def _gen(seed):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    return g


def _rand(shape, g, dtype=torch.bfloat16, std=1.0):
    return (torch.randn(shape, generator=g, device=DEV) * std).to(dtype)


def _cache(pages, layout):
    """uint8 cache and its kernel view (pages, kv_heads, page, slot)."""
    s = FMT.slot_bytes
    if layout == "vllm":
        buf = torch.zeros(pages, HKV, PAGE, s, dtype=torch.uint8, device=DEV)
        return buf, buf
    buf = torch.zeros(pages, PAGE, HKV, s, dtype=torch.uint8, device=DEV)  # FreeToken pool layout
    return buf, buf.transpose(1, 2)


def _slots_of(view, slot_ids):
    """(N,) slot ids -> (N, HKV, slot) bytes from a kernel view."""
    return view[slot_ids // PAGE, :, slot_ids % PAGE]


def _all_slots(view):
    p = view.shape[0]
    return view.permute(0, 2, 1, 3).reshape(p * PAGE, HKV, -1)


def _rel(out, want):
    return float((out - want).abs().max() / want.abs().max().clamp_min(1e-6))


def test_slot_bytes():
    assert octave.slot_bytes(FMT_NAME) == FMT.slot_bytes == 196


@pytest.mark.parametrize("layout", ["vllm", "freetoken"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cache_store_matches_reference(layout, dtype):
    g = _gen(1)
    pages, tokens = 6, 300
    k = _rand((tokens, HKV, D), g, dtype, 2.0)
    v = _rand((tokens, HKV, D), g, dtype)
    slots = torch.randperm(pages * PAGE, device=DEV, generator=g)[:tokens]
    buf, view = _cache(pages, layout)
    octave.cache_store(k, v, view, slots, octave.sign_words(DEV), CODE)
    torch.cuda.synchronize()
    got = _slots_of(view, slots)
    want = ref.reference_quantize(k.float(), v.float(), FMT)
    same = float((got == want).float().mean())
    gk, gv = ref.reference_dequantize(got, FMT)
    wk, wv = ref.reference_dequantize(want, FMT)
    print(f"[store {layout} {dtype}] identical bytes {same:.4f}, rel err K {_rel(gk, wk):.2e} V {_rel(gv, wv):.2e}")
    assert same > 0.97
    assert _rel(gk, wk) < 2e-2 and _rel(gv, wv) < 2e-2
    # the 3-bit round trip itself, for the record
    print(f"[store] 3-bit round trip vs input: K {_rel(gk, k.float()):.3f} V {_rel(gv, v.float()):.3f}")
    untouched = torch.ones(pages * PAGE, dtype=torch.bool, device=DEV)
    untouched[slots] = False
    assert int(_all_slots(view)[untouched].count_nonzero()) == 0


def _fill(pages, layout, ctx_lens, g, dtype=torch.bfloat16):
    """Store random K/V for each request into shuffled pages; returns cache view, table, raw K/V per slot."""
    buf, view = _cache(pages, layout)
    cols = max(math.ceil(n / PAGE) for n in ctx_lens) + 1
    table = torch.full((len(ctx_lens), cols), -1, dtype=torch.int32, device=DEV)
    free = torch.randperm(pages, generator=g, device=DEV).tolist()
    raw_k = torch.zeros(pages * PAGE, HKV, D, dtype=dtype, device=DEV)
    raw_v = torch.zeros_like(raw_k)
    for r, n in enumerate(ctx_lens):
        npg = math.ceil(n / PAGE)
        table[r, :npg] = torch.tensor([free.pop() for _ in range(npg)], dtype=torch.int32, device=DEV)
        pos = torch.arange(n, device=DEV)
        slot = table[r, pos // PAGE].long() * PAGE + pos % PAGE
        k = _rand((n, HKV, D), g, dtype, 2.0)
        v = _rand((n, HKV, D), g, dtype)
        octave.cache_store(k, v, view, slot, octave.sign_words(DEV), CODE)
        raw_k[slot], raw_v[slot] = k, v
    torch.cuda.synchronize()
    return view, table, raw_k, raw_v


def _attend(q, k, v):
    """q (Hq, D), k/v (n, Hkv, D) fp32 -> (Hq, D)."""
    k = k.repeat_interleave(HQ // HKV, dim=1)
    v = v.repeat_interleave(HQ // HKV, dim=1)
    p = torch.softmax(torch.einsum("hd,thd->ht", q.float(), k) * SCALE, -1)
    return torch.einsum("ht,thd->hd", p, v)


def _scratch(tokens, splits):
    if splits == 1:
        return None
    return torch.empty(tokens, HQ, splits, D + 2, dtype=torch.float32, device=DEV)


@pytest.mark.parametrize("layout", ["vllm", "freetoken"])
@pytest.mark.parametrize("splits", [1, 8])
def test_decode_matches_reference(layout, splits):
    g = _gen(2)
    ctx = [700, 130]
    view, table, _, _ = _fill(24, layout, ctx, g)
    # two query tokens per request (MTP-style), each with its own causal length
    q_to_req = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=DEV)
    q_to_klen = torch.tensor([699, 700, 129, 130], dtype=torch.int32, device=DEV)
    q = _rand((4, HQ, D), g)
    out = torch.empty(4, HQ, D, dtype=torch.float32, device=DEV)
    octave.decode(out, q, view, table, q_to_req, q_to_klen, _scratch(4, splits), octave.sign_words(DEV), SCALE, splits, CODE)
    torch.cuda.synchronize()
    want = ref.reference_attention(q, view, table, q_to_req, q_to_klen, FMT, SCALE)
    err = _rel(out, want)
    print(f"[decode {layout} splits={splits}] rel err {err:.2e}")
    assert err < 3e-2


@pytest.mark.parametrize("splits", [1, 4])
def test_prefill_matches_reference(splits):
    """A chunk per request after a cached prefix: prefix from the packed cache, chunk K/V unquantized."""
    g = _gen(3)
    prefix, chunk = [200, 64], [40, 25]
    total = [p + c for p, c in zip(prefix, chunk)]
    view, table, raw_k, raw_v = _fill(16, "freetoken", total, g)  # the chunk is in the cache too, as in vLLM
    starts = torch.tensor([0, chunk[0], chunk[0] + chunk[1]], dtype=torch.int32, device=DEV)
    lengths = torch.tensor(total, dtype=torch.int32, device=DEV)
    rows = sum(chunk)
    q = _rand((rows, HQ, D), g)
    ck = torch.empty(rows, HKV, D, dtype=torch.bfloat16, device=DEV)
    cv = torch.empty_like(ck)
    deq_k, deq_v = ref.reference_dequantize(_all_slots(view), FMT)
    want = torch.empty(rows, HQ, D, dtype=torch.float32, device=DEV)
    for r in range(2):
        pos = torch.arange(total[r], device=DEV)
        slot = table[r, pos // PAGE].long() * PAGE + pos % PAGE
        s0 = int(starts[r])
        ck[s0 : s0 + chunk[r]] = raw_k[slot[prefix[r] :]]
        cv[s0 : s0 + chunk[r]] = raw_v[slot[prefix[r] :]]
        for j in range(chunk[r]):
            n = prefix[r] + j + 1
            k = torch.cat((deq_k[slot[: prefix[r]]], raw_k[slot[prefix[r] : n]].float()))
            v = torch.cat((deq_v[slot[: prefix[r]]], raw_v[slot[prefix[r] : n]].float()))
            want[s0 + j] = _attend(q[s0 + j], k, v)
    out = torch.empty(rows, HQ, D, dtype=torch.float32, device=DEV)
    octave.prefill(out, q, ck, cv, view, table, starts, lengths, _scratch(rows, splits), octave.sign_words(DEV), SCALE, splits, CODE)
    torch.cuda.synchronize()
    err = _rel(out, want)
    print(f"[prefill splits={splits}] rel err {err:.2e}")
    assert err < 3e-2


def _sparse_inputs(g, ctx, rows_per_req, topk, holes=0.2):
    """QSA-style indices: per-row logical positions (row-relative causal), -1 holes, a few out-of-range."""
    q_to_req, qpos, idx = [], [], []
    for r, n in enumerate(ctx):
        for j in range(rows_per_req):
            p = n - rows_per_req + j  # this row's own position
            q_to_req.append(r)
            qpos.append(p)
            k = min(topk, p + 1)
            chosen = torch.randperm(p + 1, generator=g, device=DEV)[:k].to(torch.int32)
            row = torch.full((topk,), -1, dtype=torch.int32, device=DEV)
            row[:k] = chosen
            drop = torch.rand(topk, generator=g, device=DEV) < holes
            row[drop] = -1
            row[-1] = 10**6  # beyond the page table: must be skipped
            idx.append(row)
    return (
        torch.tensor(q_to_req, dtype=torch.int32, device=DEV),
        torch.tensor(qpos, dtype=torch.int32, device=DEV),
        torch.stack(idx),
    )


def _sparse_reference(q, view, table, q_to_req, indices, exact=None):
    deq_k, deq_v = ref.reference_dequantize(_all_slots(view), FMT)
    pages, cols = view.shape[0], table.shape[1]
    out = torch.zeros(q.shape[0], HQ, D, dtype=torch.float32, device=DEV)
    for i in range(q.shape[0]):
        req = int(q_to_req[i])
        if req < 0 or req >= table.shape[0]:
            continue
        pos = indices[i].long()
        pos = pos[(pos >= 0) & (pos // PAGE < cols)]
        page = table[req, pos // PAGE].long()
        keep = (page >= 0) & (page < pages)
        pos, page = pos[keep], page[keep]
        slot = page * PAGE + pos % PAGE
        k, v = deq_k[slot].clone(), deq_v[slot].clone()
        if exact is not None:
            use = exact(i, pos)
            k[use], v[use] = exact.raw_k[slot[use]].float(), exact.raw_v[slot[use]].float()
        if len(slot):
            out[i] = _attend(q[i], k, v)
    return out


@pytest.mark.parametrize("layout", ["vllm", "freetoken"])
@pytest.mark.parametrize("splits", [1, 4, 16])
def test_decode_sparse_matches_reference(layout, splits):
    g = _gen(4)
    ctx = [900, 300]
    view, table, _, _ = _fill(24, layout, ctx, g)
    table[0, 3] = -1  # a hole in the page table: positions 192..255 of request 0 are skipped
    q_to_req, _, indices = _sparse_inputs(g, ctx, rows_per_req=5, topk=257)
    q = _rand((q_to_req.numel(), HQ, D), g)
    out = torch.empty(q.shape[0], HQ, D, dtype=torch.float32, device=DEV)
    octave.decode_sparse(out, q, view, table, q_to_req, indices, _scratch(q.shape[0], splits), octave.sign_words(DEV), SCALE, splits, CODE)
    torch.cuda.synchronize()
    want = _sparse_reference(q, view, table, q_to_req, indices)
    err = _rel(out, want)
    print(f"[decode_sparse {layout} splits={splits}] rel err {err:.2e}")
    assert err < 3e-2


def test_decode_sparse_qwen4_width_and_padding_rows():
    """Qwen4's selection width (2048 + ratio - 1) over a long context; graph padding rows (request -1) give zeros."""
    g = _gen(5)
    ctx = [6000]
    view, table, _, _ = _fill(100, "freetoken", ctx, g)
    q_to_req, _, indices = _sparse_inputs(g, ctx, rows_per_req=3, topk=2048 + 3, holes=0.05)
    q_to_req = torch.cat((q_to_req, torch.tensor([-1], dtype=torch.int32, device=DEV)))
    indices = torch.cat((indices, indices[:1]))
    q = _rand((q_to_req.numel(), HQ, D), g)
    out = torch.full((q.shape[0], HQ, D), float("nan"), dtype=torch.float32, device=DEV)
    splits = 8
    octave.decode_sparse(out, q, view, table, q_to_req, indices, _scratch(q.shape[0], splits), octave.sign_words(DEV), SCALE, splits, CODE)
    torch.cuda.synchronize()
    want = _sparse_reference(q, view, table, q_to_req, indices)
    err = _rel(out[:-1], want[:-1])
    print(f"[decode_sparse topk=2051 ctx=6000] rel err {err:.2e}; padding row max {float(out[-1].abs().max())}")
    assert err < 3e-2
    assert torch.isfinite(out[-1]).all() and float(out[-1].abs().max()) == 0.0


class _Exact:
    def __init__(self, raw_k, raw_v, qpos):
        self.raw_k, self.raw_v, self.qpos = raw_k, raw_v, qpos

    def __call__(self, i, pos):
        qp = int(self.qpos[i])
        return ((qp - pos < 64) & (qp >= pos)) | (pos < 4)


def test_window_store_and_exact_sparse():
    """Shadow tables keep exact K/V for the last 64 and first 4 positions; decode_sparse uses them on a tag hit."""
    g = _gen(6)
    ctx = [500]
    view, table, raw_k, raw_v = _fill(10, "freetoken", ctx, g)
    pos = torch.arange(ctx[0], dtype=torch.int32, device=DEV)
    slot = table[0, pos.long() // PAGE].long() * PAGE + pos.long() % PAGE
    entries = 1024  # >= slots in use: no evictions, so every stored slot keeps its tag
    wtab = torch.zeros(entries, HKV, 2 * D, dtype=torch.bfloat16, device=DEV)
    stab = torch.zeros_like(wtab)
    wtags = torch.full((entries,), -1, dtype=torch.int32, device=DEV)
    stags = wtags.clone()
    wlocks = torch.zeros(entries, dtype=torch.int32, device=DEV)
    slocks = wlocks.clone()
    octave.window_store(raw_k[slot], raw_v[slot], slot, pos, wtab, wtags, wlocks, stab, stags, slocks)
    torch.cuda.synchronize()
    e = slot % entries
    assert torch.equal(wtags[e].long(), slot)
    assert torch.equal(wtab[e[7], :, :D], raw_k[slot[7]]) and torch.equal(wtab[e[7], :, D:], raw_v[slot[7]])
    assert torch.equal(stags[slot[:4] % entries].long(), slot[:4]) and int((stags >= 0).sum()) == 4

    q_to_req, qpos, indices = _sparse_inputs(g, ctx, rows_per_req=4, topk=200)
    q = _rand((q_to_req.numel(), HQ, D), g)
    out = torch.empty(q.shape[0], HQ, D, dtype=torch.float32, device=DEV)
    octave.decode_sparse(out, q, view, table, q_to_req, indices, _scratch(q.shape[0], 4), octave.sign_words(DEV), SCALE, 4, CODE, qpos, wtab, wtags, stab, stags)
    torch.cuda.synchronize()
    want = _sparse_reference(q, view, table, q_to_req, indices, exact=_Exact(raw_k, raw_v, qpos))
    plain = _sparse_reference(q, view, table, q_to_req, indices)
    err, err_plain = _rel(out, want), _rel(out, plain)
    print(f"[exact sparse] rel err vs exact ref {err:.2e}, vs packed-only ref {err_plain:.2e}")
    assert err < 3e-2


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])  # fp16 has no direct kernel: it must fall back
@pytest.mark.parametrize("group", [8, 16])
@pytest.mark.parametrize("splits", [1, 4])
def test_direct_sparse_gives_the_same_bits(dtype, group, splits):
    """FreeToken's direct kernel against vLLM's, over holes, bad rows, exact rows and values the matrix path refuses."""
    g = _gen(8)
    ctx = [900, 300]
    view, table, raw_k, raw_v = _fill(24, "freetoken", ctx, g, dtype)
    entries = 2048
    wtab = torch.zeros(entries, HKV, 2 * D, dtype=dtype, device=DEV)
    stab = torch.zeros_like(wtab)
    wtags = torch.full((entries,), -1, dtype=torch.int32, device=DEV)
    stags = wtags.clone()
    locks = torch.zeros(entries, dtype=torch.int32, device=DEV)
    for r, n in enumerate(ctx):
        pos = torch.arange(n, dtype=torch.int32, device=DEV)
        slot = table[r, pos.long() // PAGE].long() * PAGE + pos.long() % PAGE
        octave.window_store(raw_k[slot], raw_v[slot], slot, pos, wtab, wtags, locks, stab, stags, locks.clone())
    wtags[::5] = -1  # rows the table lost: read from the packed cache instead
    table[0, 3] = -1
    q_to_req, qpos, indices = _sparse_inputs(g, ctx, rows_per_req=30, topk=257)
    q_to_req[4], q_to_req[9] = -1, 7  # no such request
    indices[11], indices[12, 40:] = -1, -1  # nothing picked, and an early end
    q = _rand((q_to_req.numel(), HQ, D), g, dtype)
    q[::6] *= 60  # too large for FP16 tiles: goes to the scalar repair
    if group == 16:
        view, wtab, stab = view[:, :1], wtab[:, :1].contiguous(), stab[:, :1].contiguous()
    got = []
    for direct in (False, True):
        out = torch.full((q.shape[0], HQ, D), 7.0, dtype=torch.float32, device=DEV)
        octave.decode_sparse(out, q, view, table, q_to_req, indices, _scratch(q.shape[0], splits), octave.sign_words(DEV), SCALE, splits, CODE,
                             qpos, wtab, wtags, stab, stags, direct=direct)
        torch.cuda.synchronize()
        got.append(out)
    assert float(got[0].abs().max()) > 0
    assert torch.equal(got[0].view(torch.int32), got[1].view(torch.int32))


def test_direct_sparse_is_on_unless_turned_off(monkeypatch, tmp_path):
    off = tmp_path / "octave_direct.off"
    monkeypatch.setattr(octave, "SPARSE_DIRECT_OFF_FILE", off)
    # value, on without the off file, on with it
    for value, without, with_file in ((None, True, True), ("1", True, True), ("0", False, False), ("file", True, False)):
        monkeypatch.delenv(octave.SPARSE_DIRECT_ENV, raising=False)
        if value is not None:
            monkeypatch.setenv(octave.SPARSE_DIRECT_ENV, value)
        octave._sparse_direct_mode.cache_clear()
        assert octave.sparse_direct_enabled() is without
        off.touch()
        assert octave.sparse_direct_enabled() is with_file
        off.unlink()
    octave._sparse_direct_mode.cache_clear()


def test_graph_capture_store_and_sparse():
    """Store + decode_sparse captured in a graph and replayed on new inputs match eager runs."""
    g = _gen(7)
    ctx = [800]
    view, table, _, _ = _fill(16, "freetoken", ctx, g)
    rows, topk, splits = 2, 300, 4
    q_to_req, _, indices = _sparse_inputs(g, ctx, rows_per_req=rows, topk=topk)
    s_q = torch.zeros(rows, HQ, D, dtype=torch.bfloat16, device=DEV)
    s_k = torch.zeros(rows, HKV, D, dtype=torch.bfloat16, device=DEV)
    s_v = torch.zeros_like(s_k)
    s_slot = torch.zeros(rows, dtype=torch.int64, device=DEV)
    s_out = torch.zeros(rows, HQ, D, dtype=torch.float32, device=DEV)
    scratch = _scratch(rows, splits)
    signs = octave.sign_words(DEV)

    def step():
        octave.cache_store(s_k, s_v, view, s_slot, signs, CODE)
        octave.decode_sparse(s_out, s_q, view, table, q_to_req, indices, scratch, signs, SCALE, splits, CODE)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        step()  # warm up (module load) outside capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()

    last = [int(ctx[0]) - 2, int(ctx[0]) - 1]
    slot_ids = torch.tensor([int(table[0, p // PAGE]) * PAGE + p % PAGE for p in last], dtype=torch.int64, device=DEV)
    for trial in range(2):
        q, k, v = _rand((rows, HQ, D), g), _rand((rows, HKV, D), g, std=2.0), _rand((rows, HKV, D), g)
        s_q.copy_(q), s_k.copy_(k), s_v.copy_(v), s_slot.copy_(slot_ids)
        graph.replay()
        torch.cuda.synchronize()
        got = s_out.clone()
        step()  # eager, same inputs
        torch.cuda.synchronize()
        assert torch.equal(got, s_out), f"trial {trial}: graph replay differs from eager"
        assert float(got.abs().max()) > 0
