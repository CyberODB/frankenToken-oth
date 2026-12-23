"""P2b integration: CacheManager hybrid path (match_req -> cache_req donate -> prefix hit).
CPU, real LinearStatePool + page_table, hand-built Reqs. Exercises the two-currency wiring
without the full scheduler/engine."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.core import Req, SamplingParams
from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.models.config import LinearGatedDeltaGroupConfig
from freetoken.scheduler.cache import CacheManager


def _pool(num_slots=16, host_slots=0):
    g = LinearGatedDeltaGroupConfig(
        name="linear", layer_ids=(0,), num_key_heads=2, num_value_heads=4,
        key_head_dim=16, value_head_dim=16, conv_kernel_dim=4, output_gate="silu",
    )
    return LinearStatePool(group=g, num_slots=num_slots, dtype=torch.bfloat16,
                           device=torch.device("cpu"), tp_size=1, host_slots=host_slots)


def _pend(ids):
    # int32 to match production Req.input_ids dtype (fast_compare_key needs consistent dtype)
    t = torch.tensor(ids, dtype=torch.int32)
    return SimpleNamespace(input_ids=t, input_len=len(ids))


def test_hybrid_cache_manager_donate_then_hit():
    pool = _pool()
    page_table = torch.zeros(4, 64, dtype=torch.int32)
    cm = CacheManager(64, 1, page_table, "hybrid_radix", linear_state_pool=pool)
    assert cm.is_hybrid

    # cold match on an empty tree
    mr = cm.match_req(_pend([1, 2, 3, 4, 5]))
    assert mr.cuda_handle.cached_len == 0 and mr.mamba_value is None

    # admit req A: allocate live + ping-pong, stage KV pages, mark a ×N snapshot at boundary 4
    live, pp = pool.alloc(1)[0], tuple(pool.alloc(2))
    page_table[0, :4] = torch.tensor([100, 101, 102, 103], dtype=torch.int32)
    reqA = Req(input_ids=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32), table_idx=0,
               cached_len=4, output_len=1, uid=0, sampling_params=SamplingParams(),
               cache_handle=mr.cuda_handle)
    reqA.linear_slot_idx, reqA.mamba_ping_pong = live, pp
    reqA.mamba_next_track_idx = 1            # flipped from 0 in build_fla_metadata; frozen = pp[0]
    reqA.mamba_last_track_seqlen = 4
    cm.lock(mr.cuda_handle)

    free_before = pool.num_free_slots
    cm.cache_req(reqA, finished=False)       # donate pp[0] at boundary 4; replace it in the pair
    # pp[0] donated to the tree; a fresh replacement was alloc'd -> net free-slot count unchanged
    assert pool.num_free_slots == free_before - 1  # one replacement alloc'd (donated slot now tree-owned)
    assert reqA.mamba_ping_pong[0] != pp[0]        # slot 0 replaced; pp[0] now lives in the tree

    # req B shares the [1,2,3,4] prefix -> HIT: returns the donated snapshot + reused KV
    mrB = cm.match_req(_pend([1, 2, 3, 4, 9]))
    assert mrB.cuda_handle.cached_len == 4
    assert mrB.mamba_value == pp[0]
    assert mrB.cuda_handle.get_matched_indices().tolist() == [100, 101, 102, 103]


def test_hybrid_finish_donates_live_slot():
    pool = _pool()
    page_table = torch.zeros(4, 64, dtype=torch.int32)
    cm = CacheManager(64, 1, page_table, "hybrid_radix", linear_state_pool=pool)

    mr = cm.match_req(_pend([7, 8, 9, 10]))
    live, pp = pool.alloc(1)[0], tuple(pool.alloc(2))
    page_table[1, :3] = torch.tensor([200, 201, 202], dtype=torch.int32)
    req = Req(input_ids=torch.tensor([7, 8, 9, 10], dtype=torch.int32), table_idx=1,
              cached_len=3, output_len=1, uid=1, sampling_params=SamplingParams(),
              cache_handle=mr.cuda_handle)
    req.linear_slot_idx, req.mamba_ping_pong = live, pp
    cm.lock(mr.cuda_handle)

    cm.cache_req(req, finished=True)         # donate the live slot directly (final state)
    # ping-pong pair freed; live slot kept (now owned by the tree)
    mr2 = cm.match_req(_pend([7, 8, 9, 10]))
    assert mr2.cuda_handle.cached_len == 3 and mr2.mamba_value == live


def test_free_req_slots_idempotent():
    """C2: a finish/abort double-free of the same request must NOT push its GDN slots twice."""
    pool = _pool()
    pt = torch.zeros(4, 64, dtype=torch.int32)
    cm = CacheManager(64, 1, pt, "hybrid_radix", linear_state_pool=pool)
    live, pp = pool.alloc(1)[0], tuple(pool.alloc(2))
    req = Req(input_ids=torch.tensor([1, 2, 3], dtype=torch.int32), table_idx=0, cached_len=2,
              output_len=1, uid=0, sampling_params=SamplingParams(), cache_handle=None)
    req.linear_slot_idx, req.mamba_ping_pong = live, pp
    base = pool.num_free_slots
    cm._free_req_slots(req)
    assert pool.num_free_slots == base + 3        # live + 2 ping-pong returned once
    cm._free_req_slots(req)                        # second free (abort/finish race)
    assert pool.num_free_slots == base + 3         # idempotent: nothing pushed twice


def test_rebuild_reclaims_donated_gdn_slots():
    """C5: a runtime cache rebuild must return the discarded tree's GDN snapshot slots (idle)."""
    pool = _pool(num_slots=16)
    pt = torch.zeros(4, 64, dtype=torch.int32)
    cm = CacheManager(64, 1, pt, "hybrid_radix", linear_state_pool=pool)
    mr = cm.match_req(_pend([7, 8, 9, 10]))
    live, pp = pool.alloc(1)[0], tuple(pool.alloc(2))
    pt[1, :3] = torch.tensor([200, 201, 202], dtype=torch.int32)
    req = Req(input_ids=torch.tensor([7, 8, 9, 10], dtype=torch.int32), table_idx=1, cached_len=3,
              output_len=1, uid=1, sampling_params=SamplingParams(), cache_handle=mr.cuda_handle)
    req.linear_slot_idx, req.mamba_ping_pong = live, pp
    cm.lock(mr.cuda_handle)
    cm.cache_req(req, finished=True)              # donates `live` to the tree, frees ping-pong
    assert pool.num_free_slots < pool.num_slots - 1   # a slot is now tree-owned
    cm.rebuild(64, pt)                            # idle rebuild discards the tree
    assert pool.num_free_slots == pool.num_slots - 1  # all GDN slots reclaimed (no leak)


def test_prefill_chunk_ends_on_a_page_boundary():
    """A hybrid chunk must end page-aligned: the snapshot commit skips any other boundary."""
    from freetoken.scheduler.prefill import ChunkedReq, PrefillAdder
    from freetoken.scheduler.table import TableManager
    from freetoken.scheduler.utils import PendingReq

    pool = _pool()
    pt = torch.zeros(4, 512, dtype=torch.int32)
    cm = CacheManager(64, 64, pt, "hybrid_radix", linear_state_pool=pool)
    assert cm.prefill_chunk_align == 64
    tm = TableManager(max_running_reqs=4, page_table=pt)
    pending = PendingReq(0, torch.arange(300, dtype=torch.int32), SamplingParams(max_tokens=1))

    adder = PrefillAdder(token_budget=100, reserved_size=0, cache_manager=cm, table_manager=tm)
    req = adder.try_add_one(pending)
    assert isinstance(req, ChunkedReq) and req.extend_len == 64

    # a budget below one page keeps the unaligned chunk rather than stalling the request
    adder = PrefillAdder(token_budget=40, reserved_size=0, cache_manager=cm, table_manager=tm)
    assert adder.try_add_one(pending).extend_len == 40


def test_naive_cache_does_not_align_prefill_chunks():
    """The alignment hook is hybrid-only; every other cache keeps the raw budget chunk."""
    from freetoken.scheduler.prefill import PrefillAdder
    from freetoken.scheduler.table import TableManager
    from freetoken.scheduler.utils import PendingReq

    pt = torch.zeros(4, 512, dtype=torch.int32)
    cm = CacheManager(64, 64, pt, "radix")
    assert cm.prefill_chunk_align == 1
    tm = TableManager(max_running_reqs=4, page_table=pt)
    adder = PrefillAdder(token_budget=100, reserved_size=0, cache_manager=cm, table_manager=tm)
    pending = PendingReq(0, torch.arange(300, dtype=torch.int32), SamplingParams(max_tokens=1))
    assert adder.try_add_one(pending).extend_len == 100


def test_pool_sizing_covers_4mr_floor():
    """C6: pool must reserve the 4-slot-per-request non-evictable floor even at a tiny ratio."""
    from types import SimpleNamespace
    from freetoken.kvcache.linear_state_pool import _linear_pool_num_slots
    for mr in (1, 8, 64):
        c = SimpleNamespace(max_running_req=mr, cache_type="hybrid_radix",
                            linear_state_cache_ratio=0.1)
        assert _linear_pool_num_slots(c) >= 4 * mr + 1, (mr, _linear_pool_num_slots(c))


def _window_state_cache(monkeypatch, max_running_req: int, window: int = 8):
    """swa_radix with one window state (Inkling 2's convolution inputs, 3 tokens) at its pool floor, and a
    ``prefill(uid, ids, chunk)`` that runs a prompt through and commits it, returning (req, hit, rows per chunk)."""
    from freetoken import core
    from freetoken.core import Context
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.kvcache.hybrid_swa_pool import HybridSWAKVCache, _swa_paged_num_tokens, state_num_rows
    from freetoken.models.config import KVCacheGroupSpec, WindowStateSpec
    from freetoken.scheduler.decode import DecodeManager
    from freetoken.scheduler.prefill import PrefillManager
    from freetoken.scheduler.table import TableManager
    from freetoken.scheduler.utils import PendingReq

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    monkeypatch.setattr(core, "_GLOBAL_CTX", Context(page_size=1))
    groups = (KVCacheGroupSpec(name="full", layer_ids=(1,), num_kv_heads=1, head_dim=8, sliding_window=None),
              KVCacheGroupSpec(name="swa", layer_ids=(0,), num_kv_heads=1, head_dim=8, sliding_window=window))
    state = WindowStateSpec(name="conv", shape=(8,), layer_ids=(0, 1), window=3)
    mc = SimpleNamespace(kv_cache_group_specs=lambda: groups, window_states=(state,),
                         swa_attention_group=lambda: SimpleNamespace(sliding_window=window))
    cfg = SimpleNamespace(max_running_req=max_running_req, cache_type="swa_radix", page_size=1, swa_full_tokens_ratio=0.01,
                          swa_num_pages_override=None, decode_rows_per_req=1, model_config=mc)
    num_swa = _swa_paged_num_tokens(cfg, 256)
    kv = HybridSWAKVCache(groups=groups, num_layers=2, num_full_pages=256, page_size=1, dtype=torch.bfloat16,
                          device=torch.device("cpu"), num_swa_tokens=num_swa, window_states=(state,),
                          num_state_rows=state_num_rows(cfg, num_swa))
    pt = torch.zeros(max_running_req + 1, 128, dtype=torch.int32)
    cm = CacheManager(256, 1, pt, "swa_radix", swa_pool=kv, sliding_window_size=window)
    tm = TableManager(max_running_reqs=max_running_req, page_table=pt)
    pm = PrefillManager(cm, tm, DecodeManager(page_size=1))

    def prefill(uid, ids, chunk):
        pm.pending_list = [PendingReq(uid=uid, input_ids=torch.tensor(ids, dtype=torch.int32),
                                      sampling_params=SamplingParams(max_tokens=32))]
        hit, spans = None, []
        while True:
            batch = pm.schedule_next_batch(chunk)
            assert batch is not None, "admission waits for window rows"
            (req,) = batch.reqs
            hit = req.cache_handle.cached_len if hit is None else hit
            cm.free_swa_out_of_window_extend(batch.reqs)
            cm.allocate_paged(batch.reqs)
            spans.append(cm._state_spans(req, 2))
            req.complete_one()
            if req.device_len - 1 == len(ids):
                cm.cache_req(req, finished=False)
                return req, hit, spans

    return cm, tm, kv, pt, prefill


def test_window_state_radix_at_its_floor_resumes_where_a_request_ended(monkeypatch):
    """swa_radix with a window state (Inkling 2's convolution inputs) at one running request and
    the pools at their floor: a prompt prefilled in chunks keeps only each chunk's tail rows, and
    the next turn resumes where the request ended, reading rows the decode kept; every row goes
    back once the cache is flushed."""
    cm, tm, _, _, prefill = _window_state_cache(monkeypatch, max_running_req=1)
    rows = lambda req: cm._state_spans(req, 2)

    a, _, spans = prefill(0, list(range(1, 41)), chunk=16)
    # each chunk gets rows for its last 3 tokens only; the last chunk, shorter than the 16-token retain gap, all of them
    assert spans == [((13, 16),), ((13, 16), (29, 32)), ((29, 40),)]
    assert rows(a) == ()  # the commit handed the tail to the tree and freed the rest
    for _ in range(20):
        a.append_host(torch.tensor([99], dtype=torch.int32))
        a.decode_batch_idx += 1
        cm.maybe_free_swa_out_of_window([a])
        cm.allocate_paged([a])
        a.complete_one()
    assert sum(hi - lo for lo, hi in rows(a)) < 3 + 16 + 2  # decode frees behind the window
    cm.cache_req(a, finished=True)
    tm.free(a.table_idx)

    b, hit, _ = prefill(1, a.input_ids.tolist() + [7, 8, 9], chunk=64)
    assert hit == a.cached_len
    cm.cache_req(b, finished=True)
    tm.free(b.table_idx)
    cm.flush()
    cm.check_integrity()


def test_every_request_of_a_decode_batch_keeps_its_window_kv(monkeypatch):
    """The decode-time free of out-of-window KV uses the KV's window for every request of the batch, not the
    window state's shorter one: each request still holds the window KV of its last ``window`` tokens."""
    import freetoken.scheduler.cache as cache_mod

    window = 8
    monkeypatch.setattr(cache_mod, "_SWA_EVICTION_INTERVAL", 1)
    cm, _, kv, pt, prefill = _window_state_cache(monkeypatch, max_running_req=2, window=window)
    reqs = [prefill(0, list(range(1, 41)), chunk=64)[0], prefill(1, list(range(50, 90)), chunk=64)[0]]
    for _ in range(24):
        for req in reqs:
            req.append_host(torch.tensor([99], dtype=torch.int32))
            req.decode_batch_idx += 1
        cm.maybe_free_swa_out_of_window(reqs)
        cm.allocate_paged(reqs)
        for req in reqs:
            req.complete_one()
    for req in reqs:
        last = pt[req.table_idx, req.device_len - 1 - window : req.device_len - 1].long()
        assert bool((kv.full_to_swa_index_mapping[last] > 0).all()), req.uid
def _chunked_prompt_request(cm, pool, pt, ids, final_len):
    """A cold hybrid request with its whole page span allocated, mid-chunked-prefill. Returns the
    Req as the scheduler would hold it at a chunk drain: live + ping-pong slots, nothing committed."""
    mr = cm.match_req(_pend(ids))
    req = Req(input_ids=torch.tensor(ids, dtype=torch.int32), table_idx=0, cached_len=0,
              output_len=1, uid=0, sampling_params=SamplingParams(), cache_handle=mr.cuda_handle)
    req.device_len = final_len
    req.linear_slot_idx, req.mamba_ping_pong = pool.alloc(1)[0], tuple(pool.alloc(2))
    cm.lock(mr.cuda_handle)
    cm.allocate_paged([req])
    return req


def _freeze(pool, req, boundary):
    """What one chunk's forward leaves behind: the x64 checkpoint of ``boundary`` sits in the
    ping-pong slot this chunk froze (the kernel flips next_track_idx as it writes)."""
    pool.recurrent_states[:, req.mamba_ping_pong[1 - req.mamba_next_track_idx]] = float(boundary)
    req.mamba_last_track_seqlen = boundary


def _drain_chunk(cm, pool, req, boundary):
    """An INTERMEDIATE chunk's drain: freeze, then archive. The same Req object stands in for the
    continuation chain, which carries the track list by reference."""
    _freeze(pool, req, boundary)
    cm.archive_chunk_track(req)


@pytest.mark.parametrize("lookahead", [False, True], ids=["token-keys", "mtp-pair-keys"])
def test_chunked_prompt_resumes_from_a_boundary_in_the_middle(lookahead):
    """The bug the host bank exists for: at page_size=64 a chunked prompt had exactly ONE resume
    point -- the last x64 boundary -- because intermediate chunks are deliberately never
    cache_req'd (their pages would double-free). A prompt diverging anywhere earlier re-prefilled
    from token 0. Intermediate chunks are STILL not cache_req'd here; only their checkpoints move,
    through pinned RAM, and the final commit hangs them on the tree."""
    pool = _pool(num_slots=16, host_slots=8)
    pt = torch.zeros(4, 512, dtype=torch.int32)
    cm = CacheManager(64, 64, pt, "hybrid_radix", linear_state_pool=pool, radix_lookahead=lookahead)
    ids = list(range(1, 385))                       # 3 chunks of 128 -> x64 boundaries 64/192/320
    req = _chunked_prompt_request(cm, pool, pt, ids, 384)
    device_free = pool.num_free_slots

    _drain_chunk(cm, pool, req, 64)
    _drain_chunk(cm, pool, req, 192)
    banked = dict(req.mamba_host_tracks)            # boundary -> bank slot
    assert sorted(banked) == [64, 192] and banked[64] != banked[192]
    assert pool.num_free_slots == device_free, "archiving owns no pages and no device slots"
    assert pool.num_free_host_slots == 5

    req.cached_len = 384
    req.mamba_next_track_idx = 1
    _freeze(pool, req, 320)                         # the final chunk: committed, not archived
    cm.cache_req(req, finished=False)               # device at 320, bank at 64/192

    assert req.mamba_host_tracks is None
    assert pool.num_free_host_slots == 5, "both boundaries landed, nothing was dropped"

    hit_mid = cm.match_req(_pend(ids[:131]))        # diverges at token 130, inside the 2nd chunk
    assert hit_mid.cuda_handle.cached_len == 64, "resume from the archived boundary, not from 0"
    assert hit_mid.mamba_host == banked[64]
    assert hit_mid.mamba_value is None

    hit_late = cm.match_req(_pend(ids[:201]))
    assert hit_late.cuda_handle.cached_len == 192 and hit_late.mamba_host == banked[192]

    hit_end = cm.match_req(_pend(ids))              # the device checkpoint still wins at its own end
    assert hit_end.cuda_handle.cached_len == 320 and hit_end.mamba_value is not None

    # A bank resume must carry the actual state, not just a length.
    fresh = pool.alloc(1)[0]
    pool.from_host(hit_mid.mamba_host, fresh)
    assert pool.recurrent_states[:, fresh].unique().tolist() == [64.0]

    cm.cache_req(req, finished=True)               # idle now: only then is check_integrity valid
    cm.check_integrity()


def test_no_bank_keeps_the_old_single_resume_point_behavior():
    """--mamba-host-slots 0 (the default) must be byte-for-byte the previous engine: the archive
    is a no-op, so a mid-prompt fork still re-prefills everything and only the last boundary is
    reusable. This is the reversibility guarantee for the flag."""
    pool = _pool(num_slots=16, host_slots=0)
    assert pool.num_host_slots <= 1
    pt = torch.zeros(4, 512, dtype=torch.int32)
    cm = CacheManager(64, 64, pt, "hybrid_radix", linear_state_pool=pool)
    ids = list(range(1, 385))
    req = _chunked_prompt_request(cm, pool, pt, ids, 384)

    _drain_chunk(cm, pool, req, 64)
    _drain_chunk(cm, pool, req, 192)
    assert req.mamba_host_tracks is None, "no bank, no archive"

    req.cached_len = 384
    req.mamba_next_track_idx = 1
    _freeze(pool, req, 320)
    cm.cache_req(req, finished=False)

    assert cm.match_req(_pend(ids[:131])).cuda_handle.cached_len == 0
    assert cm.match_req(_pend(ids[:201])).cuda_handle.cached_len == 0
    assert cm.match_req(_pend(ids)).cuda_handle.cached_len == 320
    cm.cache_req(req, finished=True)
    cm.check_integrity()


def test_bank_stride_keeps_every_nth_boundary(monkeypatch):
    monkeypatch.setenv("FREETOKEN_BANK_STRIDE", "2")
    monkeypatch.setenv("FREETOKEN_BANK_STRIDE_CHUNK", "128")
    pool = _pool(num_slots=16, host_slots=8)
    pt = torch.zeros(4, 1024, dtype=torch.int32)
    cm = CacheManager(64, 64, pt, "hybrid_radix", linear_state_pool=pool)
    req = _chunked_prompt_request(cm, pool, pt, list(range(1, 641)), 640)
    for boundary in (128, 256, 384, 512):
        _drain_chunk(cm, pool, req, boundary)
    assert [length for length, _slot in req.mamba_host_tracks] == [256, 512]
    assert pool.num_free_host_slots == 5, "a skipped boundary takes no slot"


def test_host_bank_survives_a_rebuild():
    """A runtime cache rebuild discards the tree that owned the bank checkpoints; the bank
    free-list must come back whole or the slots leak for the process lifetime."""
    pool = _pool(num_slots=16, host_slots=8)
    pt = torch.zeros(4, 512, dtype=torch.int32)
    cm = CacheManager(64, 64, pt, "hybrid_radix", linear_state_pool=pool)
    ids = list(range(1, 257))
    req = _chunked_prompt_request(cm, pool, pt, ids, 256)
    _drain_chunk(cm, pool, req, 64)
    req.cached_len = 256
    req.mamba_next_track_idx = 1
    _freeze(pool, req, 192)
    cm.cache_req(req, finished=False)
    assert pool.num_free_host_slots < 7             # a checkpoint is bank-resident now
    cm.rebuild(64, pt)
    assert pool.num_free_host_slots == 7


def test_archive_lands_in_the_list_the_continuation_already_carries():
    """Overlap scheduling builds the NEXT chunk's Req before this chunk's drain archives its
    boundary, so the archive must fill the list that already exists at admission -- a list the
    drain creates itself would live on the abandoned Req and the commit would attach nothing.
    The continuation here mirrors what PrefillAdder._add_one_req copies (same object, not a copy)."""
    pool = _pool(num_slots=16, host_slots=8)
    pt = torch.zeros(4, 512, dtype=torch.int32)
    cm = CacheManager(64, 64, pt, "hybrid_radix", linear_state_pool=pool)
    ids = list(range(1, 129))
    chunk1 = _chunked_prompt_request(cm, pool, pt, ids, 128)
    chunk1.mamba_host_tracks = []                       # what admission seeds when the bank is on
    chunk2 = SimpleNamespace(mamba_ping_pong=chunk1.mamba_ping_pong,
                             mamba_next_track_idx=chunk1.mamba_next_track_idx,
                             mamba_last_track_seqlen=chunk1.mamba_last_track_seqlen,
                             mamba_host_tracks=chunk1.mamba_host_tracks,
                             input_ids=chunk1.input_ids)
    _drain_chunk(cm, pool, chunk1, 64)                  # the drain runs AFTER chunk2 was built
    assert chunk2.mamba_host_tracks == chunk1.mamba_host_tracks == [(64, chunk2.mamba_host_tracks[0][1])]


class _SumScratch:
    """Stands in for LinearVerifyScratch: a slot's state is the sum of the tokens it has read, so a freeze at the wrong row shows."""

    def __init__(self):
        self.rows = None

    def commit(self, pool, slots, counts):
        for i, (slot, n) in enumerate(zip(slots, counts)):
            pool.recurrent_states[:, slot] += self.rows[i, :n].sum()


def _reply_request(cm, pool, pt, ids, prompt_len, table_idx):
    """A request in decode: ``prompt_len`` tokens read, the next one pending; its live state is their sum."""
    mr = cm.match_req(_pend(ids[:prompt_len + 1]))
    assert mr.cuda_handle.cached_len == 0
    pt[table_idx, :512] = torch.arange(512, dtype=torch.int32) + 1000 * (table_idx + 1)
    req = Req(input_ids=torch.tensor(ids[:prompt_len + 1], dtype=torch.int32), table_idx=table_idx, cached_len=prompt_len,
              output_len=300, uid=table_idx, sampling_params=SamplingParams(), cache_handle=mr.cuda_handle)
    req.linear_slot_idx, req.mamba_ping_pong = pool.alloc(1)[0], tuple(pool.alloc(2))
    pool.recurrent_states[:, req.linear_slot_idx] = float(sum(ids[:prompt_len]))
    cm.lock(mr.cuda_handle)
    return req


@pytest.mark.parametrize("lookahead", [False, True], ids=["plain-keys", "mtp-pair-keys"])
def test_a_finished_reply_resumes_from_its_last_boundary(monkeypatch, lookahead):
    """FT_DECODE_CKPT: two replies decoded by draft steps of 1-4 tokens; the next turn resumes at the last x64 inside each
    reply, from a state that read exactly that many tokens, though no step ended on the boundary by design."""
    monkeypatch.setenv("FT_DECODE_CKPT", "1")
    pool, pt = _pool(num_slots=16), torch.zeros(4, 512, dtype=torch.int32)
    cm = CacheManager(64, 64, pt, "hybrid_radix", linear_state_pool=pool, radix_lookahead=lookahead)
    pool.verify_scratch, pool._verify_handlers = _SumScratch(), {}
    all_ids = [[(7 * i + 3) % 50 + 1 for i in range(400)], [(11 * i + 5) % 60 + 1 for i in range(400)]]
    reqs = [_reply_request(cm, pool, pt, ids, p, t) for t, (ids, p) in enumerate(zip(all_ids, (70, 101)))]
    steps = [(3, 4), (4, 1), (2, 3), (4, 4), (1, 2)] * 9       # 126 tokens for each request
    for counts in steps:
        rows = torch.zeros(2, 4)
        for i, (r, n) in enumerate(zip(reqs, counts)):
            c = r.cached_len
            rows[i] = torch.tensor(all_ids[i][c : c + 4], dtype=torch.float32)
            r.append_host(torch.tensor(all_ids[i][c + 1 : c + 1 + n], dtype=torch.int32))
            r.commit_pending(n)
        pool.verify_scratch.rows = rows
        cm.freeze_verified_boundaries(reqs, counts)
        pool.commit_verify([r.linear_slot_idx for r in reqs], counts)
    for r, ids in zip(reqs, all_ids):
        assert pool.recurrent_states[:, r.linear_slot_idx].unique().tolist() == [float(sum(ids[: r.cached_len]))], "live state untouched"
        cm.cache_req(r, finished=True)
    for r, ids in zip(reqs, all_ids):
        boundary = r.cached_len // 64 * 64
        assert r.cached_len % 64, "the finish itself is not a boundary, so this only passes through the freeze"
        hit = cm.match_req(_pend(ids[: r.cached_len + 20]))
        assert hit.cuda_handle.cached_len == boundary
        assert pool.recurrent_states[:, hit.mamba_value].unique().tolist() == [float(sum(ids[:boundary]))]


def test_one_row_decode_freezes_on_the_boundary(monkeypatch):
    """Without drafts the live state passes every length, so the copy is taken when it stands on a x64 one; off, nothing is claimed."""
    pool, pt = _pool(num_slots=16), torch.zeros(4, 512, dtype=torch.int32)
    ids = [(7 * i + 3) % 50 + 1 for i in range(400)]
    cm = CacheManager(64, 64, pt, "hybrid_radix", linear_state_pool=pool)
    req = _reply_request(cm, pool, pt, ids, 128, 0)
    cm.freeze_decode_boundaries([req])
    assert req.mamba_last_track_seqlen is None, "off by default"
    cm.decode_ckpt = True
    cm.freeze_decode_boundaries([req])
    assert req.mamba_last_track_seqlen == 128
    frozen = req.mamba_ping_pong[1 - req.mamba_next_track_idx]
    assert torch.equal(pool.recurrent_states[:, frozen], pool.recurrent_states[:, req.linear_slot_idx])
    req.cached_len = 129
    cm.freeze_decode_boundaries([req])
    assert req.mamba_last_track_seqlen == 128


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: PASS")
