"""Evicted chats kept in system RAM (FREETOKEN_KV_RAM_GB, kvcache/kv_ram_store.py). CPU, real pools and admission.

The model is replaced by a rule: what a page or a GDN state holds is a function of the tokens up to its end, so any
cached prefix can be checked against what a real run would have left there. Everything free is overwritten with junk
between steps, so nothing passes on leftovers.
"""

from __future__ import annotations

import hashlib
import random

import pytest
import torch

from freetoken.core import SamplingParams
from freetoken.kvcache.kv_ram_store import KVRamStore, prefix_digests
from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.kvcache.mha_pool import MHAKVCache
from freetoken.kvcache.qsa_pool import QSAKVCache
from freetoken.models.config import LinearGatedDeltaGroupConfig, SlotStateSpec
from freetoken.scheduler.cache import CacheManager
from freetoken.scheduler.prefill import ChunkedReq, PrefillAdder
from freetoken.scheduler.table import TableManager
from freetoken.scheduler.utils import PendingReq
from freetoken.utils import div_ceil

PAGE = 64
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from freetoken.distributed.info import DistributedInfo

    monkeypatch.setattr("freetoken.kvcache.mha_pool.get_tp_info", lambda: DistributedInfo(rank=0, size=1))
    monkeypatch.setenv("FREETOKEN_KV_RAM_GB", "1")
    monkeypatch.setenv("FREETOKEN_KV_RAM_MIN_FREE_GB", "0")
    monkeypatch.setenv("FREETOKEN_BANK_DTYPE", "bf16")


def _pattern(ids: torch.Tensor, what: str, shape, dtype) -> torch.Tensor:
    seed = hashlib.blake2b(ids.to(torch.int64).numpy().tobytes() + what.encode(), digest_size=7).digest()
    return torch.randint(1, 120, tuple(shape), generator=torch.Generator().manual_seed(int.from_bytes(seed, "big"))).to(dtype)


class Rig:
    """One cache manager with a target pool, a draft pool and a GDN pool, driven like the scheduler drives it."""

    def __init__(self, pages: int, slots: int = 12, bank: int = 5, rows: int = 3, chunk: int = 4096, lookahead=False):
        kw = dict(head_dim=8, num_pages=pages, page_size=PAGE, device=CPU)
        self.kv = QSAKVCache(num_kv_heads=2, num_layers=4, dtype=torch.bfloat16, index_head_dim=4, num_index_layers=2,
                             index_ratio=4, num_req_slots=rows, layer_ids=(1, 3), mrope=True, **kw)
        self.draft = MHAKVCache(num_kv_heads=1, num_layers=1, dtype=torch.bfloat16, **kw)
        group = LinearGatedDeltaGroupConfig(name="linear", layer_ids=(0, 2), num_key_heads=2, num_value_heads=2,
                                            key_head_dim=4, value_head_dim=4, conv_kernel_dim=4, output_gate="silu")
        self.gdn = LinearStatePool(group=group, num_slots=slots, dtype=torch.bfloat16, device=CPU, tp_size=1,
                                   host_slots=bank, slot_states=(SlotStateSpec("ple_conv", (3, 2), layer_ids=(0,)),))
        self.table = torch.zeros(rows, 2048, dtype=torch.int32)
        self.cm = CacheManager(pages, PAGE, self.table, "hybrid_radix", linear_state_pool=self.gdn,
                               radix_lookahead=lookahead, kv_pools=lambda: [self.kv, self.draft])
        self.tm = TableManager(rows, self.table)
        self.chunk = chunk
        self.active: dict[int, object] = {}
        self.pages = pages
        self.uid = 0

    # ---- what the forward would write
    def _page(self, row: int, page: int) -> int:
        return int(self.table[row, page * PAGE]) // PAGE

    def _tensors(self):
        return [t for pool in (self.kv, self.draft) for t in pool.page_tensors()]

    def _write_kv(self, row, ids, lo, hi):
        for page in range(lo // PAGE, div_ceil(hi, PAGE)):
            seen = ids[: min(hi, (page + 1) * PAGE)]
            for i, (buf, dim, per) in enumerate(self._tensors()):
                part = buf.narrow(dim, self._page(row, page) * per, per)
                part.copy_(_pattern(seen, f"kv{i}", part.shape, buf.dtype))

    def _check_kv(self, row, ids, hi):
        for page in range(hi // PAGE):
            for i, (buf, dim, per) in enumerate(self._tensors()):
                part = buf.narrow(dim, self._page(row, page) * per, per)
                want = _pattern(ids[: (page + 1) * PAGE], f"kv{i}", part.shape, buf.dtype)
                assert torch.equal(part, want), f"page {page} of tensor {i} holds something else"

    def _states(self):
        return [self.gdn.conv_states, self.gdn.recurrent_states, *self.gdn.slot_states.values()]

    def _write_state(self, slot, ids):
        for i, t in enumerate(self._states()):
            t[:, slot] = _pattern(ids, f"state{i}", t[:, slot].shape, t.dtype)

    def _check_state(self, slot, ids):
        for i, t in enumerate(self._states()):
            assert torch.equal(t[:, slot], _pattern(ids, f"state{i}", t[:, slot].shape, t.dtype)), "wrong GDN state"

    def scramble(self):
        free = self.cm.free_slots.long() // PAGE
        assert len(free.unique()) == len(free), "a page is free twice"
        for buf, dim, per in self._tensors():
            for page in free.tolist():
                buf.narrow(dim, page * per, per).fill_(125)
        for slot in self.gdn._free_slots:
            for t in self._states():
                t[:, slot] = 125
        for slot in self.gdn._free_host_slots:
            for t in (self.gdn.host_conv_states, self.gdn.host_recurrent_states, *self.gdn.host_slot_states.values()):
                t[:, slot] = 125

    # ---- one request
    def start(self, ids: torch.Tensor, reply: int = 1):
        """Admit and read a whole prompt; None when it has to wait. Returns the tokens that came from the cache."""
        self.uid += 1
        pending = PendingReq(self.uid, ids.to(torch.int32), SamplingParams(max_tokens=reply))
        hit = None
        while True:
            reserved = sum((div_ceil(r.max_device_len, PAGE) - div_ceil(r.cached_len, PAGE)) * PAGE
                           for r in self.active.values())
            adder = PrefillAdder(self.chunk, reserved, self.cm, self.tm)
            req = adder.try_add_one(pending)
            if req is None:
                assert hit is None, "a half-read prompt could not go on"
                return None
            if hit is None:
                hit = req.cached_len
                src, host = req.mamba_restore_src, req.mamba_restore_host
                if src is not None:
                    self.gdn.copy_from(src, req.linear_slot_idx)
                elif host is not None:
                    self.gdn.from_host(host, req.linear_slot_idx)
                req.mamba_restore_src = req.mamba_restore_host = None
                self._write_table(req, hit)
                self._check_kv(req.table_idx, ids, hit)
                if hit:
                    self._check_state(req.linear_slot_idx, ids[:hit])
            done, end = req.cached_len, req.device_len
            self.cm.allocate_paged([req])
            self._write_kv(req.table_idx, ids, done, end)
            self._write_state(req.linear_slot_idx, ids[:end])
            if (snap := end // PAGE * PAGE) > done:
                self._write_state(req.mamba_ping_pong[req.mamba_next_track_idx], ids[:snap])
                req.mamba_next_track_idx ^= 1
                req.mamba_last_track_seqlen = snap
            req.complete_one()
            if not isinstance(req, ChunkedReq):
                break
            self.cm.archive_chunk_track(req)
            pending.chunked_req = req
        req.append_host(torch.tensor([7], dtype=torch.int32))
        with self.cm.lazy_free_region():
            self.cm.cache_req(req, finished=False)
        self.active[self.uid] = req
        return hit

    def _write_table(self, req, hit):
        if hit:
            assert torch.equal(self.table[req.table_idx, :hit], req.cache_handle.get_matched_indices())

    def finish(self, uid: int | None = None, new: torch.Tensor | None = None) -> torch.Tensor:
        """Write ``new`` reply tokens, then hand the request back. Returns the whole chat."""
        req = self.active.pop(self.uid if uid is None else uid)
        if new is not None and len(new):
            done = req.cached_len
            req.append_host(new.to(torch.int32))
            req.device_len = done + len(new)
            self.cm.allocate_paged([req])
            self._write_kv(req.table_idx, req.input_ids, done, req.device_len)
            req.cached_len = req.device_len
            self._write_state(req.linear_slot_idx, req.input_ids[: req.cached_len])
        ids = req.input_ids.clone()
        with self.cm.lazy_free_region():
            self.cm.cache_req(req, finished=True)
        self.tm.free(req.table_idx)
        return ids

    def chat(self, ids, reply=1):
        hit = self.start(ids, reply)
        assert hit is not None
        self.finish()
        self.scramble()
        return hit

    def check(self):
        self.cm.check_integrity()
        pc, gdn, store = self.cm.prefix_cache, self.gdn, self.cm.ram_store
        assert not self.active
        assert gdn.num_free_slots + pc.mamba_evictable_size + pc.mamba_protected == gdn.num_slots - 1
        assert gdn.num_free_host_slots + pc.mamba_host_evictable + pc.mamba_host_protected == gdn.num_host_slots - 1
        assert pc.full_protected == 0 and pc.mamba_host_protected == 0
        if store is not None:
            real = sum(t.numel() * t.element_size() for e in store._entries.values()
                       for t in [*(x for kv in e.kv for x in kv), *(e.state or {}).values()])
            assert store.used_bytes == real == sum(e.nbytes for e in store._entries.values())
            assert store.used_bytes <= store.max_bytes
            assert not store._pinned


def _ids(seed: int, n: int) -> torch.Tensor:
    return torch.randint(10, 30_000, (n,), generator=torch.Generator().manual_seed(seed), dtype=torch.int32)


def test_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv("FREETOKEN_KV_RAM_GB")
    rig = Rig(pages=16)
    assert rig.cm.ram_store is None and rig.cm.prefix_cache.on_evict is None
    a = _ids(1, 10 * PAGE + 1)
    rig.chat(a)
    rig.chat(_ids(2, 14 * PAGE))
    assert rig.chat(a) == 0


@pytest.mark.parametrize("lookahead", [False, True])
@pytest.mark.parametrize("bank", ["fp32", "bf16"])
def test_an_evicted_chat_comes_back(monkeypatch, bank, lookahead):
    monkeypatch.setenv("FREETOKEN_BANK_DTYPE", bank)
    rig = Rig(pages=16, lookahead=lookahead)
    a = _ids(1, 10 * PAGE + 2)
    assert rig.chat(a) == 0
    assert rig.chat(_ids(2, 14 * PAGE)) == 0  # needs a's pages
    free = rig.cm.free_slots.clone()
    rig.cm.free_slots = free.flip(0)  # a comes back somewhere else
    assert rig.chat(a) == 10 * PAGE  # start() compared KV, index, positions, draft KV and GDN state
    assert rig.cm.ram_store.restored_tokens == 10 * PAGE
    rig.check()


def test_unpinned_copies_only():
    rig = Rig(pages=16)
    rig.chat(_ids(1, 10 * PAGE + 1))
    rig.chat(_ids(2, 14 * PAGE))
    (entry, *_) = rig.cm.ram_store._entries.values()
    assert entry.state is not None
    assert not any(t.is_pinned() for t in [*entry.state.values(), *(x for kv in entry.kv for x in kv)])


def test_two_chats_share_a_start_that_was_evicted_in_pieces():
    rig = Rig(pages=16)
    head = _ids(1, 4 * PAGE)
    a, b = (torch.cat([head, _ids(s, 3 * PAGE + 1)]) for s in (2, 3))
    rig.chat(a)
    # b splits a's node: the shared half keeps no checkpoint of its own and leaves through the cascade
    assert rig.chat(b) == 0
    rig.chat(_ids(4, 15 * PAGE))
    entries = sorted((e.start, e.end, e.state is not None) for e in rig.cm.ram_store._entries.values())
    k = PAGE
    assert entries == [(0, 4 * k, False), (4 * k, 7 * k, True), (4 * k, 7 * k, True)]
    assert rig.chat(a) == 7 * k
    assert rig.chat(b) == 7 * k  # only b's own half had to come back
    assert rig.cm.ram_store.restored_tokens == 7 * k + 3 * k
    rig.check()


def test_a_prompt_that_does_not_fit_brings_nothing_back():
    rig = Rig(pages=16)
    a = _ids(1, 10 * PAGE + 1)
    rig.chat(a)
    assert rig.start(_ids(2, 14 * PAGE - 1)) == 0  # stays, holds 14 of 16 pages
    assert rig.start(a) is None
    assert rig.cm.ram_store.restored_tokens == 0
    rig.finish(uid=rig.uid - 1)
    rig.scramble()
    assert rig.chat(a) == 10 * PAGE
    rig.check()


def test_flush_and_rebuild_forget():
    rig = Rig(pages=16)
    a = _ids(1, 10 * PAGE + 1)
    rig.chat(a)
    rig.chat(_ids(2, 14 * PAGE))
    assert len(rig.cm.ram_store)
    rig.cm.flush()
    assert len(rig.cm.ram_store) == 0
    assert rig.chat(a) == 0
    rig.chat(_ids(2, 14 * PAGE))
    assert len(rig.cm.ram_store)  # saving is on again after a flush
    rig.cm.rebuild(16, rig.table)
    assert len(rig.cm.ram_store) == 0 and rig.cm.prefix_cache.on_evict is not None


def test_failed_copies_leave_the_chat_to_be_read_again(monkeypatch):
    rig = Rig(pages=16)
    a = _ids(1, 10 * PAGE + 1)
    rig.chat(a)
    rig.chat(_ids(2, 14 * PAGE))

    def broken(*_):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(rig.cm.ram_store, "restore", broken)
    assert rig.chat(a) == 0
    rig.check()


def test_int8_bank_keeps_it_off(monkeypatch):
    monkeypatch.setenv("FREETOKEN_BANK_DTYPE", "int8")
    assert Rig(pages=16).cm.ram_store is None


@pytest.mark.parametrize("lookahead", [False, True])
@pytest.mark.parametrize("cap_mib", [64, 0.06])
@pytest.mark.parametrize("seed", range(4))
def test_random_chats_never_read_someone_elses_memory(monkeypatch, seed, cap_mib, lookahead):
    """Growing, branching chats in a pool that holds a few of them, up to three at once, long prompts in chunks."""
    monkeypatch.setenv("FREETOKEN_KV_RAM_GB", str(cap_mib / 1024))
    rng = random.Random(seed)
    rig = Rig(pages=rng.choice((24, 32)), slots=rng.choice((13, 16)), bank=rng.choice((4, 7)),
              chunk=rng.choice((3 * PAGE, 4096)), lookahead=lookahead)
    chats, hits, uid_of = [_ids(1000 + seed, 3 * PAGE + 9)], 0, []
    for step in range(120):
        if uid_of and (len(uid_of) == 3 or rng.random() < 0.5):
            uid = uid_of.pop(rng.randrange(len(uid_of)))
            room = rig.active[uid].remain_len - 1
            chats.append(rig.finish(uid, _ids(rng.randrange(1 << 30), rng.randint(0, max(0, room)))))
        else:
            base = rng.choice(chats[-8:])
            keep = rng.choice((len(base), len(base), rng.randint(1, len(base))))
            ids = torch.cat([base[:keep], _ids(rng.randrange(1 << 30), rng.randint(1, 3 * PAGE))])
            if len(ids) > 18 * PAGE:
                ids = _ids(rng.randrange(1 << 30), rng.randint(1, 6 * PAGE))
            hit = rig.start(ids, reply=rng.randint(2, 2 * PAGE))
            if hit is not None:
                uid_of.append(rig.uid)
                hits += hit
        rig.scramble()
        store = rig.cm.ram_store
        assert store.used_bytes <= store.max_bytes
    for uid in uid_of:
        rig.finish(uid)
    rig.check()
    assert hits
    if cap_mib > 1:
        assert rig.cm.ram_store.restored_tokens, "the store was never used"


# ---- the store by itself

class _FakePool:
    def __init__(self, pages):
        self.buf = torch.zeros(1, 1, pages, 4, 1, 8, dtype=torch.uint8)

    def page_tensors(self):
        return [(self.buf, 2, 1)]

    def forget_exact_copies(self, pages):
        pass


def _save(store, ids, start, end, state=True):
    return store.save(start, end, prefix_digests(ids, (start, end)), torch.arange(end - start),
                      (lambda: {"s": torch.zeros(4, dtype=torch.uint8)}) if state else None)


def test_the_oldest_chat_leaves_first_and_the_cap_holds():
    pool = _FakePool(8)
    store = KVRamStore(3 * (32 + 4), 4, lambda: [pool], free_ram=lambda: None)
    chats = [_ids(s, 4) for s in range(4)]
    for c in chats:
        assert _save(store, c, 0, 4)
    assert len(store) == 3 and not store.plan(chats[0], 0, 0) and store.plan(chats[1], 0, 0)
    assert not _save(store, _ids(9, 32), 0, 32), "larger than the whole cap"
    assert len(store) == 3


def test_low_free_ram_stops_saving(monkeypatch):
    monkeypatch.setenv("FREETOKEN_KV_RAM_MIN_FREE_GB", "3")
    free = [4 << 30]
    pool = _FakePool(8)
    store = KVRamStore(1 << 20, 4, lambda: [pool], free_ram=lambda: free[0])
    assert _save(store, _ids(1, 4), 0, 4)
    free[0] = 3 << 30
    assert not _save(store, _ids(2, 4), 0, 4)
    assert store.used_bytes == 0  # it also gave back what it held


def test_pinned_entries_stay_while_others_make_room():
    pool = _FakePool(8)
    store = KVRamStore(2 * 36, 4, lambda: [pool], free_ram=lambda: None)
    a, b, c = (_ids(s, 4) for s in range(3))
    _save(store, a, 0, 4), _save(store, b, 0, 4)
    store.pin(store.plan(a, 0, 0))
    assert _save(store, c, 0, 4)
    assert store.plan(a, 0, 0) and not store.plan(b, 0, 0)


def test_octave_tags_of_reused_pages_are_dropped():
    pool = QSAKVCache(num_kv_heads=1, num_layers=1, head_dim=8, num_pages=4, page_size=PAGE, dtype=torch.bfloat16,
                      device=CPU, index_head_dim=4, num_index_layers=1, index_ratio=4, num_req_slots=1)
    tags = torch.tensor([[-1, 0, 63, 64, 127, 128, 255]], dtype=torch.int32)
    pool._octave_tables = (None, tags.clone(), None, None, tags.clone(), None)
    pool.forget_exact_copies(torch.tensor([1, 3], dtype=torch.int32))
    want = [[-1, 0, 63, -1, -1, 128, -1]]
    assert pool._octave_tables[1].tolist() == want and pool._octave_tables[4].tolist() == want
