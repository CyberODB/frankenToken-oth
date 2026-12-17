"""QSAKVCache under --kv-cache-dtype octave (2026-12-06).

Pins what the engine and the startup budget rely on: the exact-table sizing rule (vLLM's 16384 recent
entries, doubled until one forward's stores fit, plus 2048 sinks) and its byte cost, kv_cost pricing the
196 B Octave slot per token-head with the tables as fixed bytes, and, on gfx1200/gfx1201, that the pool's
uint8 slab and its kernel view put each token's bytes where the Octave kernels write them, that store_kv
fills the recent table for every token and the sink table for positions 0-3 only, and that rebuild keeps
the Octave layout.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.attention import AttnType
from freetoken.kvcache.format import OCTAVE
from freetoken.kvcache.qsa_pool import (
    OCTAVE_SINK_ENTRIES,
    QSAKVCache,
    _INDEX_DTYPE_BYTES,
    octave_forward_tokens,
    octave_table_bytes,
    octave_window_entries,
)
from freetoken.models.config import KVCacheGroupSpec

HKV, D, PAGE = 2, 256, 64
LAYER_IDS = (1, 3, 5, 7)


@pytest.fixture(autouse=True)
def _tp(monkeypatch):
    from freetoken.distributed.info import DistributedInfo

    monkeypatch.setattr("freetoken.kvcache.mha_pool.get_tp_info", lambda: DistributedInfo(rank=0, size=1))


def _gpu_ok() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")


needs_rdna4 = pytest.mark.skipif(not _gpu_ok(), reason="Octave kernels need gfx1200/gfx1201")


# ------------------------------------------------------------------ table sizing (CPU)


def test_window_entries_double_until_one_forward_fits():
    assert octave_window_entries(0) == 16384
    assert octave_window_entries(8192) == 16384
    assert octave_window_entries(16384) == 16384
    assert octave_window_entries(16385) == 32768
    assert octave_window_entries(40000) == 65536


def test_forward_tokens_is_prefill_chunk_or_full_decode_batch():
    assert octave_forward_tokens(SimpleNamespace(max_running_req=1, max_forward_len=8192)) == 8192
    # a decode step of a full batch (+1 dummy slot) times rows per request, when that is larger
    assert octave_forward_tokens(SimpleNamespace(max_running_req=63, max_forward_len=0, decode_rows_per_req=4)) == 256


def test_table_bytes_qwen4_arithmetic():
    # Qwen4-35B-A3B: 10 QSA layers, 2 KV heads x 256, bf16; 16384 recent + 2048 sink entries.
    # Each entry: K|V row per head (2 x 2 x 256 x 2 B) + int32 tag + int32 lock.
    assert octave_table_bytes(10, 2, 256, 2, 16384) == 10 * 18432 * (2 * 512 * 2 + 8) == 378_961_920


# ------------------------------------------------------------------ budget (CPU)


def _config(*, max_running_req=1, max_forward_len=8192, kv_format=OCTAVE, decode_rows_per_req=1):
    spec = KVCacheGroupSpec(
        name="full", layer_ids=LAYER_IDS, num_kv_heads=HKV, head_dim=D, sliding_window=None,
        index_head_dim=32, num_index_layers=4, index_ratio=4, attn_type=AttnType.QSA,
    )
    mc = SimpleNamespace(num_layers=8, has_swa_attention=False, has_linear_attention=True, model_is_mrope=False)
    mc.kv_cache_group_specs = lambda: (spec,)
    return SimpleNamespace(
        model_config=mc, page_size=PAGE, dtype=torch.bfloat16, tp_info=SimpleNamespace(size=1),
        max_running_req=max_running_req, max_forward_len=max_forward_len, kv_format=kv_format,
        decode_rows_per_req=decode_rows_per_req,
    )


def test_kv_cost_prices_octave_slot_and_tables():
    from freetoken.kvcache.format import NONE

    oct_page, oct_fixed, _, _ = QSAKVCache.kv_cost(_config())
    bf_page, bf_fixed, _, _ = QSAKVCache.kv_cost(_config(kv_format=NONE))
    layers = len(LAYER_IDS)
    # per token: bf16 K+V (2 heads x 256 x 2 B x 2) vs one 196 B slot per head; the index slab is the same in both
    assert bf_page - oct_page == PAGE * layers * HKV * (2 * D * 2 - OCTAVE.pair_bytes)
    assert oct_fixed - bf_fixed == octave_table_bytes(layers, HKV, D, 2, 16384)


def test_kv_cost_tables_grow_with_the_forward():
    _, small, _, _ = QSAKVCache.kv_cost(_config(max_forward_len=8192))
    _, big, _, _ = QSAKVCache.kv_cost(_config(max_forward_len=20000))
    layers = len(LAYER_IDS)
    assert big - small == octave_table_bytes(layers, HKV, D, 2, 32768) - octave_table_bytes(layers, HKV, D, 2, 16384)


# ------------------------------------------------------------------ pool on the GPU


def _pool(num_pages=4, max_forward_tokens=8192):
    return QSAKVCache(
        num_kv_heads=HKV, num_layers=8, head_dim=D, num_pages=num_pages, page_size=PAGE,
        dtype=torch.bfloat16, device=torch.device("cuda"), index_head_dim=32, num_index_layers=4,
        index_ratio=4, num_req_slots=2, layer_ids=LAYER_IDS, kv_format=OCTAVE,
        max_forward_tokens=max_forward_tokens,
    )


@needs_rdna4
def test_pool_layout_and_tables():
    pool = _pool()
    assert pool._kv_buffer.dtype == torch.uint8
    assert pool._kv_buffer.shape == (1, len(LAYER_IDS), 4, PAGE, HKV, OCTAVE.pair_bytes)
    assert pool.octave_cache(3).shape == (4, HKV, PAGE, OCTAVE.pair_bytes)
    assert pool.octave_window_entries == 16384
    wtab, wtags, wlocks, stab, stags, slocks = pool.octave_tables(5)
    assert wtab.shape == (16384, HKV, 2 * D) and stab.shape == (OCTAVE_SINK_ENTRIES, HKV, 2 * D)
    assert bool((wtags == -1).all()) and bool((stags == -1).all())
    assert int(wlocks.abs().sum()) == 0 and int(slocks.abs().sum()) == 0
    unit, swa = pool.unit_bytes()
    assert swa == 0 and unit * PAGE == QSAKVCache.kv_cost(_config())[0]


@needs_rdna4
def test_store_kv_matches_the_kernel_and_fills_tables():
    from freetoken.kernel import octave

    pool = _pool()
    g = torch.Generator(device="cuda")
    g.manual_seed(7)
    n = 70
    k = torch.randn(n, HKV * D, generator=g, device="cuda").to(torch.bfloat16)
    v = torch.randn(n, HKV * D, generator=g, device="cuda").to(torch.bfloat16)
    slots = torch.randperm(4 * PAGE, generator=g, device="cuda")[:n]
    positions = torch.arange(n, device="cuda")
    pool.store_kv(k, v, slots, layer_id=5, positions=positions)

    # the same tokens through the kernel into a standalone buffer in the pool's (pages, page, heads, slot) layout
    ref = torch.zeros(4, PAGE, HKV, OCTAVE.pair_bytes, dtype=torch.uint8, device="cuda")
    octave.cache_store(
        k.view(n, HKV, D), v.view(n, HKV, D), ref.transpose(1, 2), slots.to(torch.int64),
        octave.sign_words(torch.device("cuda")), octave.FORMAT_CODES["octave_k3v3_compact"],
    )
    assert torch.equal(pool._kv_buffer[0, pool._dense(5)], ref)
    # other layers untouched
    assert int(pool._kv_buffer[0, pool._dense(3)].sum()) == 0

    wtab, wtags, _, stab, stags, _ = pool.octave_tables(5)
    entry = slots & (16384 - 1)
    assert torch.equal(wtags[entry].to(torch.int64), slots)
    kv = torch.cat([k.view(n, HKV, D), v.view(n, HKV, D)], dim=-1)
    assert torch.equal(wtab[entry], kv)
    # sinks: positions 0-3 only
    sink_entry = slots & (OCTAVE_SINK_ENTRIES - 1)
    assert torch.equal(stags[sink_entry[:4]].to(torch.int64), slots[:4])
    assert int((stags != -1).sum()) == 4
    assert torch.equal(stab[sink_entry[:4]], kv[:4])


@needs_rdna4
def test_store_without_positions_skips_tables():
    pool = _pool()
    k = torch.ones(3, HKV * D, device="cuda", dtype=torch.bfloat16)
    pool.store_kv(k, k, torch.tensor([0, 1, 2], device="cuda"), layer_id=1)
    assert int(pool._kv_buffer[0, pool._dense(1)].sum()) > 0
    assert bool((pool.octave_tables(1)[1] == -1).all())


@needs_rdna4
def test_rebuild_keeps_octave_layout():
    pool = _pool(num_pages=4)
    pool.rebuild(8)
    assert pool._kv_buffer.dtype == torch.uint8
    assert pool._kv_buffer.shape == (1, len(LAYER_IDS), 8, PAGE, HKV, OCTAVE.pair_bytes)
    assert pool.octave_window_entries == 16384


@needs_rdna4
def test_octave_rejects_other_head_dims():
    with pytest.raises(ValueError, match="head_dim"):
        QSAKVCache(
            num_kv_heads=HKV, num_layers=8, head_dim=128, num_pages=4, page_size=PAGE,
            dtype=torch.bfloat16, device=torch.device("cuda"), index_head_dim=32, num_index_layers=4,
            index_ratio=4, num_req_slots=2, layer_ids=LAYER_IDS, kv_format=OCTAVE,
        )


# ------------------------------------------------------------------ spec decode (widened ring)


def test_kv_cost_prices_the_widened_ring():
    # decode_rows_per_req 4 = 3 draft tokens: ring 4 -> ring_capacity_for(4, 3) = 8 rows
    _, base, _, _ = QSAKVCache.kv_cost(_config(decode_rows_per_req=1))
    _, spec, _, _ = QSAKVCache.kv_cost(_config(decode_rows_per_req=4))
    slots, row = 2, 32 * 4  # num_req_slots (max_running_req=1) x index_head_dim x num_index_layers
    assert spec - base == slots * row * (QSAKVCache.ring_capacity_for(4, 3) - 4) * _INDEX_DTYPE_BYTES


@needs_rdna4
def test_pool_accepts_the_spec_widened_ring():
    pool = QSAKVCache(
        num_kv_heads=HKV, num_layers=8, head_dim=D, num_pages=4, page_size=PAGE,
        dtype=torch.bfloat16, device=torch.device("cuda"), index_head_dim=32, num_index_layers=4,
        index_ratio=4, num_req_slots=2, layer_ids=LAYER_IDS, kv_format=OCTAVE,
        ring_capacity=QSAKVCache.ring_capacity_for(4, 3), num_speculative_tokens=3,
    )
    assert pool.ring_capacity == QSAKVCache.ring_capacity_for(4, 3) == 8
    assert pool.pending_ring(0).shape == (2, 8, 32)


@needs_rdna4
def test_pool_rejects_a_ring_width_that_is_not_the_spec_depth():
    with pytest.raises(ValueError, match="ring width"):
        QSAKVCache(
            num_kv_heads=HKV, num_layers=8, head_dim=D, num_pages=4, page_size=PAGE,
            dtype=torch.bfloat16, device=torch.device("cuda"), index_head_dim=32, num_index_layers=4,
            index_ratio=4, num_req_slots=2, layer_ids=LAYER_IDS, kv_format=OCTAVE,
            ring_capacity=QSAKVCache.ring_capacity_for(4, 3), num_speculative_tokens=0,
        )
