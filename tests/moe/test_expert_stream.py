"""Expert banks served from files, and whole-layer prefills that take GPU-resident experts from their slots (moe/expert_stream.py)."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
import torch

from freetoken.moe import expert_stream
from freetoken.moe.host_banks import HostResidency, requested_residency

L, E = 3, 16


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(expert_stream, "_views", {})
    monkeypatch.setattr(expert_stream, "_ring", None)
    monkeypatch.setattr(expert_stream, "_ahead", None)
    monkeypatch.setattr(expert_stream, "_AHEAD_FLAG", "no-such-file")
    expert_stream._open_sidecar.cache_clear()
    for name in ("FREETOKEN_EXPERT_STREAM", "FREETOKEN_EXPERT_PREFILL_HITS", "FREETOKEN_EXPERT_PREFILL_ROUTED", "FREETOKEN_EXPERT_READAHEAD", "FREETOKEN_MAP_LOCKED_BANKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FREETOKEN_SKIP_BANK_PIN", "1")
    monkeypatch.setenv("FREETOKEN_SKIP_BANK_LOCK", "1")


def _write_gguf(path, seed=0):
    gguf = pytest.importorskip("gguf")
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(str(path), "llama")
    for layer in range(L):
        for role, rows, k in (("gate", 64, 32), ("up", 64, 32), ("down", 32, 64)):
            data = rng.integers(0, 256, (E, rows, k // 32 * 34), dtype=np.uint8)
            w.add_tensor(f"blk.{layer}.ffn_{role}_exps.weight", data, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _load(path, locked):
    from freetoken.models.gguf.experts import load_gguf_expert_banks

    labels = [HostResidency.LOCKED.value if i in locked else HostResidency.PINNED.value for i in range(L)]
    with requested_residency(labels):
        return load_gguf_expert_banks(str(path), L).sources


def test_file_views_equal_the_ram_copies(tmp_path, monkeypatch):
    path = tmp_path / "m.gguf"
    _write_gguf(path)
    want = _load(path, {0, 2})
    assert not expert_stream._views

    monkeypatch.setenv("FREETOKEN_EXPERT_STREAM", "1")
    no_sidecar = _load(path, {0, 2})
    assert len(expert_stream._views) == 2  # down only
    assert expert_stream.build_sidecar(str(path)) == expert_stream.sidecar_path(str(path))
    expert_stream._open_sidecar.cache_clear()
    expert_stream._views.clear()
    got = _load(path, {0, 2})
    assert len(expert_stream._views) == 4
    for role in want:
        for layer in range(L):
            assert torch.equal(want[role][layer], got[role][layer])
            assert torch.equal(want[role][layer], no_sidecar[role][layer])
            view = expert_stream._views.get(got[role][layer].data_ptr())
            assert (view is not None) == (layer in (0, 2))
            if view:
                p, offset, nbytes = view
                with open(p, "rb") as f:
                    f.seek(offset)
                    assert f.read(nbytes) == want[role][layer].numpy().tobytes()


def test_stale_sidecar_is_not_used(tmp_path, monkeypatch):
    monkeypatch.setenv("FREETOKEN_EXPERT_STREAM", "1")
    path = tmp_path / "m.gguf"
    _write_gguf(path)
    expert_stream.build_sidecar(str(path))
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    expert_stream._open_sidecar.cache_clear()
    _load(path, {1})
    assert len(expert_stream._views) == 1  # down; gate_up fell back to a copy


def _fake_release(monkeypatch, avail, gain, views=4):
    """Views 0..n-1 whose drop adds ``gain`` bytes of available RAM; returns the list of dropped addresses."""
    ram, dropped = [avail], []

    def drop(addr, nbytes):
        dropped.append(addr)
        ram[0] += gain

    monkeypatch.setattr(expert_stream, "_views", {i: ("f", 0, 1) for i in range(views)})
    monkeypatch.setattr(expert_stream, "_next_view", 0)
    monkeypatch.setattr(expert_stream, "_available_bytes", lambda: ram[0])
    monkeypatch.setattr(expert_stream, "_drop_view", drop)
    return ram, dropped


def test_release_stops_early_and_goes_on_with_the_next_view(monkeypatch):
    ram, dropped = _fake_release(monkeypatch, 2**30, 2**28)
    assert expert_stream.release_views(2**30) == 0  # at the floor: nothing to do
    ram[0] -= 2**28
    assert expert_stream.release_views(2**30) == 3 and dropped == [0, 1, 2]
    ram[0] = 2**30 - 2**28
    assert expert_stream.release_views(2**30) == 3 and dropped[3:] == [3, 0, 1]


def test_release_drops_every_view_once_when_ram_does_not_recover(monkeypatch):
    _, dropped = _fake_release(monkeypatch, 0, 0)
    assert expert_stream.release_views(2**30) == 4 and dropped == [0, 1, 2, 3]
    monkeypatch.setattr(expert_stream, "_next_view", 3)
    monkeypatch.setattr(expert_stream, "_views", {7: ("f", 0, 1), 8: ("f", 0, 1)})  # fewer views than before
    assert expert_stream.release_views(2**30) == 2 and sorted(dropped[4:]) == [7, 8]
    monkeypatch.setattr(expert_stream, "_views", {})
    assert expert_stream.release_views(2**30) == 0


def test_runs():
    assert expert_stream._runs(np.array([], dtype=int)) == []
    assert expert_stream._runs(np.array([0, 1, 2, 5, 7, 8])) == [(0, 3), (5, 6), (7, 9)]


def test_routed_slots():
    slots = torch.tensor([7, -1, 3, -1, -1, 9], dtype=torch.int32)
    ids = torch.tensor([[2, 3], [3, 2]], dtype=torch.int32)
    assert expert_stream._routed_slots(slots, ids, False).tolist() == [-2, -2, 3, -1, -2, -2]
    assert expert_stream._routed_slots(slots, ids, True).tolist() == [-2, -2, 3, -1, -1, -2]
    assert expert_stream._routed_slots(slots, torch.tensor([[5, -1]]), True).tolist() == [7, -1, -2, -2, -2, 9]


class _FakeCache:
    """What prefill_copy uses of OffloadMoeCache, on the CPU: one layer in host RAM, 6 experts, one large bank and one small one."""

    def __init__(self, pools, pad=0):
        self.pool_sizes, self.num_experts, self._copy_fused_ok = pools, 6, False
        self.large, self.small = torch.arange(6 * 300_000).view(6, -1).to(torch.uint8), torch.arange(6 * 8).view(6, -1).to(torch.uint8)
        self.stage = [torch.full_like(self.large, 0xAB), torch.full_like(self.small, 0xAB)]
        self.banks, self.layer_layout = [([self.large], None), ([self.small], None)], [0]
        self._row_bytes, self._pad_bytes, self._gather_feat_bytes = [(300_000, 8)], [(pad, 0)], [None]
        self.slot_for_id = torch.tensor([[7, -1, 3, -1, -1, 9]], dtype=torch.int32)
        self.prefill_hit_rows = self.prefill_total_rows = 0
        self.prefill_routes, self.prefill_next, self.counted = None, None, []

    def stage_views(self, layer_id, buffer):
        return self.stage

    def count_routed_prefill(self, *counts):
        self.counted.append(counts)


@pytest.mark.parametrize("pad, want", [(0, [0, 3]), (64, [0, 1, 3, 4])])
def test_routed_prefill_copies_only_the_picked_experts(pad, want):
    cache = _FakeCache([4, 4], pad)
    cache.prefill_routes = torch.tensor([[0, 3], [3, 0], [0, 0]])
    assert expert_stream.prefill_copy(cache, 0)
    for expert in range(6):
        assert torch.equal(cache.stage[0][expert], cache.large[expert]) == (expert in want)
        assert expert in want or bool((cache.stage[0][expert] == 0xAB).all())
    assert torch.equal(cache.stage[1], cache.small)
    assert cache.counted == [(3, len(want), len(want))]
    assert cache.prefill_routes is None  # used once
    assert not expert_stream.prefill_copy(cache, 0)


def test_routed_prefill_needs_several_pools():
    cache = _FakeCache([8])
    cache.prefill_routes = torch.tensor([[0, 3]])
    assert not expert_stream.prefill_copy(cache, 0)
    assert cache.prefill_routes is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("hits", [False, True])
def test_prefill_copy_fills_the_staging_buffer(tmp_path, monkeypatch, stream, hits, routed):
    from freetoken.moe.offload_cache import OffloadMoeCache

    monkeypatch.setenv("FREETOKEN_EXPERT_STREAM_RING_MB", "8")
    if hits:
        monkeypatch.setenv("FREETOKEN_EXPERT_PREFILL_HITS", "1")
    torch.manual_seed(0)
    sources = {
        "gate_up": [torch.randn(E, 512, 512).to(torch.bfloat16) for _ in range(L)],
        "down": [torch.randn(E, 256, 512).to(torch.bfloat16) for _ in range(L)],
    }
    truth = {name: [t.clone() for t in ts] for name, ts in sources.items()}
    if stream:
        for name, ts in sources.items():
            for layer, t in enumerate(ts):
                file = tmp_path / f"{name}{layer}"
                file.write_bytes(b"x" * 100 + t.view(torch.uint8).numpy().tobytes())
                expert_stream.register_view(t, str(file), 100)
    sizes = [24, 20, 30]
    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=sum(sizes), device=torch.device("cuda"), pool_of_layer=[0, 1, 2], pool_sizes=sizes)
    cache.cpu_layer_ids = frozenset(range(L))
    cache.set_bank_sources(sources, layer_residency=[HostResidency.LOCKED.value] * L)
    # every layer keeps some experts in its slots; those under the staging buffer must not count as hits
    for layer, size in enumerate(sizes):
        for expert, slot in zip(torch.randperm(E)[:12].tolist(), torch.randperm(size)[:12].tolist()):
            cache.slot_for_id[layer, expert] = slot
            cache.id_of_slot[cache.pool_bases[layer] + slot] = layer * E + expert
            for name, view in zip(cache.bank_schema, cache.pool_bank_views(layer)):
                view[slot].copy_(truth[name][layer][expert])
    if stream:  # the file, not the view, must feed the prefill
        for ts in sources.values():
            for t in ts:
                t.zero_()
    for layer in (0, 1, 2, 1):
        cache.materialize_layer(layer)
        picked = list(range(E))
        if routed:
            picked = sorted(torch.randperm(E)[:7].tolist())
            cache.prefill_routes = torch.tensor(picked, device="cuda", dtype=torch.int32).view(-1, 1)
            for view in cache.stage_views(layer, 0):
                view.fill_(-3.0)
        resident = int((cache.slot_for_id[layer, picked] >= 0).sum())
        before = cache.prefill_hit_rows
        cache.copy_missing()
        assert cache.prefill_hit_rows - before == (resident if hits else 0)
        for name, view in zip(cache.bank_schema, cache.stage_views(layer, 0)):
            assert torch.equal(view[picked].cpu(), truth[name][layer][picked])
            rest = [e for e in range(E) if e not in picked]
            assert bool((view[rest] == -3.0).all())
    assert cache.prefill_hit_rows > 0 or not hits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("hits", [False, True])
@pytest.mark.parametrize("case", ["in time", "racing", "slow disk", "small buffer", "failing reads", "wrong layer"])
def test_readahead_never_changes_the_staged_bytes(tmp_path, monkeypatch, case, hits):
    from freetoken.moe.offload_cache import OffloadMoeCache

    monkeypatch.setenv("FREETOKEN_EXPERT_STREAM_RING_MB", "8")
    monkeypatch.setenv("FREETOKEN_EXPERT_READAHEAD", "1")
    monkeypatch.setenv("FREETOKEN_EXPERT_READAHEAD_MB", "2" if case == "small buffer" else "16")
    monkeypatch.setattr(expert_stream, "_AHEAD_MIN_TOKENS", 1)
    if hits:
        monkeypatch.setenv("FREETOKEN_EXPERT_PREFILL_HITS", "1")
    torch.manual_seed(0)
    sources = {
        "gate_up": [torch.randn(E, 512, 512).to(torch.bfloat16) for _ in range(L)],
        "down": [torch.randn(E, 256, 512).to(torch.bfloat16) for _ in range(L)],
    }
    truth = {name: [t.clone() for t in ts] for name, ts in sources.items()}
    for name, ts in sources.items():
        for layer, t in enumerate(ts):
            file = tmp_path / f"{name}{layer}"
            file.write_bytes(b"x" * 100 + t.view(torch.uint8).numpy().tobytes())
            expert_stream.register_view(t, str(file), 100)
    sizes = [24, 20, 30]
    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=sum(sizes), device=torch.device("cuda"), pool_of_layer=[0, 1, 2], pool_sizes=sizes)
    cache.cpu_layer_ids = frozenset(range(L))
    cache.set_bank_sources(sources, layer_residency=[HostResidency.LOCKED.value] * L)
    for ts in sources.values():  # the file, not the view, must feed the prefill
        for t in ts:
            t.zero_()

    def put(layer, expert, slot):
        cache.slot_for_id[layer, expert] = slot
        cache.id_of_slot[cache.pool_bases[layer] + slot] = layer * E + expert
        for name, view in zip(cache.bank_schema, cache.pool_bank_views(layer)):
            view[slot].copy_(truth[name][layer][expert])

    for layer, size in enumerate(sizes):
        for expert, slot in zip(torch.randperm(E)[:6].tolist(), torch.randperm(size)[:6].tolist()):
            put(layer, expert, slot)

    real_read, reading = expert_stream._Ring._read, []

    def read(self, path, offset, addr, nbytes):
        ahead = expert_stream._ahead
        early = ahead is not None and ahead.buf.data_ptr() <= addr < ahead.buf.data_ptr() + ahead.size
        if early and case == "slow disk":
            time.sleep(0.02)
        if early and case == "failing reads" and len(reading) % 3 == 0:
            reading.append(1)
            raise OSError("test")
        reading.append(1)
        real_read(self, path, offset, addr, nbytes)

    monkeypatch.setattr(expert_stream._Ring, "_read", read)
    used = 0
    for step, layer in enumerate([0, 1, 2] * 6):
        if step % 3 == 1:  # between the guess and its use one expert lost its slot, and an absent one got it
            row = cache.slot_for_id[layer].tolist()
            resident, absent = [e for e in range(E) if row[e] >= 0], [e for e in range(E) if row[e] < 0]
            if resident:
                cache.slot_for_id[layer, resident[0]] = -1
                put(layer, absent[0], row[resident[0]])
        cache.materialize_layer(layer)
        picked = sorted(torch.randperm(E)[:9].tolist())
        cache.prefill_routes = torch.tensor(picked, device="cuda", dtype=torch.int32).view(-1, 1)
        cache.prefill_next = (layer + 2) % L if case == "wrong layer" else layer + 1
        for view in cache.stage_views(layer, 0):
            view.fill_(-3.0)
        if case == "in time":
            time.sleep(0.05)
        ahead = expert_stream._ahead
        before = ahead.counts[2] if ahead else 0
        monkeypatch.setattr(expert_stream._Ahead, "log", lambda self, tokens: None)
        cache.copy_missing()
        used += expert_stream._ahead.counts[2] - before
        rest = [e for e in range(E) if e not in picked]
        for name, view in zip(cache.bank_schema, cache.stage_views(layer, 0)):
            assert torch.equal(view[picked].cpu(), truth[name][layer][picked]), (step, layer, name)
            assert bool((view[rest] == -3.0).all())
    assert (used == 0) if case == "wrong layer" else (used > 0 or case in ("racing", "slow disk"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_readahead_guess_puts_the_last_picks_first(tmp_path, monkeypatch):
    monkeypatch.setenv("FREETOKEN_EXPERT_STREAM_RING_MB", "8")
    monkeypatch.setenv("FREETOKEN_EXPERT_READAHEAD_MB", "1")
    file = tmp_path / "bank"
    data = torch.arange(8, dtype=torch.uint8).repeat_interleave(2**18)
    file.write_bytes(data.numpy().tobytes())
    ahead = expert_stream._Ahead(expert_stream._Ring())  # holds 4 of the 8 experts
    slots = np.array([5, -1, -1, -1, -1, 6, -1, -1])
    ahead.picked[3] = np.array([0, 0, 0, 0, 1, 1, 0, 1], dtype=bool)
    ahead.start(3, slots, {0: (str(file), 0, 2**18)})
    for w in ahead.workers:
        w.result()
    assert ahead.rows.tolist() == [1, 2, 4, 7]  # 4 and 7 were picked, 5 sits in a slot, 1 and 2 fill the buffer
    assert ahead.take(3, np.array([2, 3, 7])).tolist() == [2, 7]
    out = torch.zeros(8 * 2**18, dtype=torch.uint8, device="cuda")
    ahead.copy(0, out, [(2, 3), (7, 8)])
    assert out.view(8, -1)[:, 0].tolist() == [0, 0, 2, 0, 0, 0, 0, 7]
    assert ahead.take(3, np.array([2])).tolist() == []  # used once
