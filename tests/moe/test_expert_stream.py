"""Expert banks served from files, and whole-layer prefills that take GPU-resident experts from their slots (moe/expert_stream.py)."""

from __future__ import annotations

import os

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
    expert_stream._open_sidecar.cache_clear()
    for name in ("FREETOKEN_EXPERT_STREAM", "FREETOKEN_EXPERT_PREFILL_HITS", "FREETOKEN_MAP_LOCKED_BANKS"):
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


def test_runs():
    assert expert_stream._runs(np.array([], dtype=int)) == []
    assert expert_stream._runs(np.array([0, 1, 2, 5, 7, 8])) == [(0, 3), (5, 6), (7, 9)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("hits", [False, True])
def test_prefill_copy_fills_the_staging_buffer(tmp_path, monkeypatch, stream, hits):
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
        resident = int((cache.slot_for_id[layer] >= 0).sum())
        before = cache.prefill_hit_rows
        cache.copy_missing()
        assert cache.prefill_hit_rows - before == (resident if hits else 0)
        for name, view in zip(cache.bank_schema, cache.stage_views(layer, 0)):
            assert torch.equal(view.cpu(), truth[name][layer])
    assert cache.prefill_hit_rows > 0 or not hits
