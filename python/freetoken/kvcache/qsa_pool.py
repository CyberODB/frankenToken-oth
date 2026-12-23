"""QSA compressed-block sparse KV pool: paged GQA K/V + compressed index keys + pending ring.

Qwen3.8-Flash-Next scores whole ``index_ratio``-token groups instead of single tokens, so
its indexer slab holds ONE compressed key row per group, addressed by ``slot //
index_ratio``. Because ``page_size % index_ratio == 0``, a group's tokens always live in one
page at consecutive slots, which makes that division well-defined: the compressed rows are a
1/ratio shadow of the K/V pages and follow page sharing and eviction for free -- no
allocator, no free, no clear (SGLang qsa_kv_pool / vLLM compressed-region precedent).

Two tiers ride alongside the shadow slab and are NOT per-token:
- ``pending_ring``: the last ``ring_capacity`` pre-RoPE index keys of each running request (sized by ``ring_capacity_for``), indexed by ``Req.table_idx``. A group that straddles two forwards (chunked prefill, and
  every decode step) reads its already-consumed members from here. Never cleared: a new
  tenant of a table_idx starts at a group boundary (cached_len is 0 or a page multiple), so
  its first closing group takes every member from its own forward.
- scratch rows at ``cmp_scratch_base``: one row per request slot, the write target for rows
  whose group does not close in this forward, so the compress kernel scatters unconditionally
  with no negative index and no cross-row conflict (DSV4 precedent).

The slab is amortized into the per-token KV price (``unit_bytes``); the ring and scratch are
fixed and priced through ``kv_cost``'s ``fixed_cache_size``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from .format import NONE, OCTAVE, QSA_KV_FORMATS, KVFormat
from .mha_pool import MHAKVCache

# The pending ring is always 2-byte (compute dtype); the compressed slab is 2-byte or e4m3 (qsa_index_bytes).
_INDEX_DTYPE_BYTES = 2
# t/h/w int32 rope position kept per KV slot on mrope models
_ROPE_POS_BYTES = 3 * 4

# Octave exact window (vLLM 904c9d6 amd_qsa.py): per QSA layer, a direct-mapped compute-dtype copy of the
# K/V of recently stored slots and of every sequence's first positions, tagged by slot id. decode_sparse
# reads a selected token from it, not from the 3-bit codes, when the token is among the query's last 64
# positions or the sequence's first 4 and its tag matches; otherwise the packed codes.
OCTAVE_WINDOW_ENTRIES = 16384
OCTAVE_SINK_ENTRIES = 2048


def octave_forward_tokens(config) -> int:
    """Most tokens one forward stores: a prefill chunk, or every decode row of a full batch."""
    rows = (config.max_running_req + 1) * getattr(config, "decode_rows_per_req", 1)
    return max(int(getattr(config, "max_forward_len", 0)), rows)


def octave_window_entries(max_forward_tokens: int) -> int:
    """Recent-table entries: vLLM's 16384, raised to a power of two that holds one forward's stores, so a
    forward never overwrites its own entries through the ``slot & (entries - 1)`` mapping on contiguous slots."""
    entries = OCTAVE_WINDOW_ENTRIES
    while entries < max_forward_tokens:
        entries *= 2
    return entries


def octave_table_bytes(num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int, window_entries: int) -> int:
    """Bytes of all layers' recent + sink tables: a K|V row per head, plus an int32 tag and lock per entry."""
    entries = window_entries + OCTAVE_SINK_ENTRIES
    return num_layers * entries * (num_kv_heads * 2 * head_dim * dtype_bytes + 4 + 4)


class QSAKVCache(MHAKVCache):
    """MHA paged pool + the compressed index-key slab + the per-request pending ring.

    ``cmp_k_cache(slot)`` is row-flat ``[num_pages * page_size // index_ratio + num_req_slots,
    index_head_dim]``: row ``r < cmp_scratch_base`` holds the compressed key of the token group
    whose K/V slots are ``[r * index_ratio, (r + 1) * index_ratio)``, and the rows from
    ``cmp_scratch_base`` on are the per-request-slot scratch sinks. ``slot`` is the sparse
    layer's order in the attention backend, same convention as BSAKVCache/DSAKVCache.
    """

    kv_formats = QSA_KV_FORMATS

    @classmethod
    def ring_capacity_for(cls, index_ratio: int, num_speculative_tokens: int = 0) -> int:
        """Ring depth: one row per pending position, keyed ``position % capacity``; spec decode widens by the draft depth (vLLM sizing)."""
        return index_ratio * math.ceil((index_ratio + num_speculative_tokens) / index_ratio)

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        index_head_dim: int,
        num_index_layers: int,
        index_ratio: int,
        num_req_slots: int,
        ring_capacity: int | None = None,
        layer_ids: Sequence[int] | None = None,
        mrope: bool = False,
        kv_format: KVFormat = NONE,
        index_fp8: bool = False,
        max_forward_tokens: int = 0,
        num_speculative_tokens: int = 0,
    ) -> None:
        if kv_format is OCTAVE:
            from freetoken.kernel import octave

            if head_dim != octave.HEAD_DIM:
                raise ValueError(f"--kv-cache-dtype octave needs head_dim {octave.HEAD_DIM}, got {head_dim}")
            if octave.slot_bytes() != OCTAVE.pair_bytes:
                raise ValueError(f"octave kernels store {octave.slot_bytes()} B per token-head, format says {OCTAVE.pair_bytes}")
        # Spec decode widens the pending ring by the draft depth (ring_capacity_for); accept
        # exactly that width. Any other width is a sizing bug, not a feature gate.
        if kv_format is OCTAVE and ring_capacity is not None and ring_capacity != self.ring_capacity_for(index_ratio, num_speculative_tokens):
            raise ValueError(
                f"octave ring width {ring_capacity} must equal ring_capacity_for(index_ratio={index_ratio}, num_speculative_tokens={num_speculative_tokens})"
            )
        if index_ratio < 1 or page_size % index_ratio != 0:
            # slot // index_ratio only names one group when a group never straddles a page.
            raise ValueError(
                f"QSA needs page_size ({page_size}) divisible by index_ratio ({index_ratio})"
            )
        if ring_capacity is None:
            ring_capacity = self.ring_capacity_for(index_ratio)
        if ring_capacity < index_ratio:
            # A closing group reads up to index_ratio - 1 past members plus this forward's.
            raise ValueError(
                f"QSA needs ring_capacity ({ring_capacity}) >= index_ratio ({index_ratio})"
            )
        # The pending ring rides the compute dtype (the model's index_k is engine-dtype). The KV cost
        # model budgets 2 bytes per ring element (kv_cost); keep the two in lockstep.
        assert dtype.itemsize == _INDEX_DTYPE_BYTES, (
            f"QSA pending ring budgets 2 bytes per element (kv_cost); got {dtype}"
        )
        self._index_head_dim = index_head_dim
        self._num_index_layers = num_index_layers
        self._index_ratio = index_ratio
        self._num_req_slots = num_req_slots
        self._ring_capacity = ring_capacity
        self._index_dtype = dtype
        self._index_fp8 = index_fp8
        self._page_size = page_size
        self._mrope = mrope
        super().__init__(
            num_kv_heads=num_kv_heads,
            num_layers=num_layers,
            head_dim=head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
            layer_ids=layer_ids,
            kv_format=kv_format,
        )
        self._zero_kv_slabs()
        self._alloc_index_tiers(num_pages)
        self._octave_tables: tuple[torch.Tensor, ...] | None = None
        if kv_format is OCTAVE:
            self._alloc_octave_tables(octave_window_entries(max_forward_tokens))

    # ----- Octave (kv_format octave): one uint8 slot per token-head holds K and V ------------
    def _alloc(self, num_storage_layers: int, num_pages: int, page_size: int, local_kv_heads: int) -> None:
        if self.kv_format is not OCTAVE:
            return super()._alloc(num_storage_layers, num_pages, page_size, local_kv_heads)
        slot = OCTAVE.pair_bytes
        # leading axis of 1 keeps MHAKVCache's 6-axis layout (rebuild, unit_bytes); K and V views alias it
        self._kv_buffer = torch.zeros(
            (1, num_storage_layers, num_pages, page_size, local_kv_heads, slot), device=self._device, dtype=torch.uint8
        )
        self._scale_buffer = None
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[0]
        self._storage_shape = (num_pages * page_size, local_kv_heads, slot)

    def _alloc_octave_tables(self, window_entries: int) -> None:
        layers, heads = int(self._kv_buffer.shape[1]), int(self._kv_buffer.shape[4])
        row = (heads, 2 * self._head_dim)

        def table(entries: int) -> tuple[torch.Tensor, ...]:
            return (
                torch.zeros((layers, entries, *row), dtype=self._dtype, device=self._device),
                torch.full((layers, entries), -1, dtype=torch.int32, device=self._device),
                torch.zeros((layers, entries), dtype=torch.int32, device=self._device),
            )

        self._octave_tables = (*table(window_entries), *table(OCTAVE_SINK_ENTRIES))

    @property
    def octave_window_entries(self) -> int:
        return 0 if self._octave_tables is None else int(self._octave_tables[0].shape[1])

    def octave_cache(self, layer_id: int) -> torch.Tensor:
        """One layer's slots as the kernels' ``(pages, kv_heads, page_size, slot)`` view."""
        return self._kv_buffer[0, self._dense(layer_id)].transpose(1, 2)

    def octave_tables(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """(wtab, wtags, wlocks, stab, stags, slocks) of one layer."""
        assert self._octave_tables is not None, "octave tables exist only with --kv-cache-dtype octave"
        dense = self._dense(layer_id)
        return tuple(t[dense] for t in self._octave_tables)

    def store_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor,
        layer_id: int,
        positions: torch.Tensor | None = None,
    ) -> None:
        """Store K/V at ``out_loc``; under Octave also into the exact tables when ``positions`` is given."""
        if self.kv_format is not OCTAVE:
            return super().store_kv(k, v, out_loc, layer_id)
        from freetoken.kernel import octave

        heads = int(self._kv_buffer.shape[4])
        key = k.reshape(-1, heads, self._head_dim).contiguous()
        value = v.reshape(-1, heads, self._head_dim).contiguous()
        slots = out_loc.to(torch.int64)
        octave.cache_store(
            key, value, self.octave_cache(layer_id), slots, octave.sign_words(self._device),
            octave.FORMAT_CODES["octave_k3v3_compact"],
        )
        if positions is not None:
            octave.window_store(key, value, slots, positions.to(torch.int32), *self.octave_tables(layer_id))

    def _zero_kv_slabs(self) -> None:
        # Defense-in-depth: the attend kernels pos-mask every K/V load (the real fix for
        # torch.empty's recycled NaN/Inf bit patterns), but a zeroed slab keeps any future
        # unmasked read finite instead of model-poisoning. One memset per (re)allocation.
        self._kv_buffer.zero_()

    def _alloc_index_tiers(self, num_pages: int) -> None:
        # ZERO-initialized: the score kernel reads whole rows of blocks unmasked and relies on
        # never-written tail rows dotting to a finite 0. Written rows are never cleared again,
        # so the kernel must clamp visible blocks to kvlen // index_ratio.
        self._cmp_scratch_base = num_pages * self._page_size // self._index_ratio
        self._cmp_k_buffer = torch.zeros(
            self._num_index_layers,
            self._cmp_scratch_base + self._num_req_slots,
            self._index_head_dim,
            dtype=torch.uint8 if self._index_fp8 else self._index_dtype,
            device=self._device,
        )
        self._pending_ring = torch.zeros(
            self._num_req_slots,
            self._num_index_layers,
            self._ring_capacity,
            self._index_head_dim,
            dtype=self._index_dtype,
            device=self._device,
        )
        # 3-axis rope position of every stored token: a compressed group ropes at its first token, which under mrope is not derivable from the logical position
        self._rope_positions = (
            torch.zeros(num_pages * self._page_size, 3, dtype=torch.int32, device=self._device)
            if self._mrope
            else None
        )

    def rebuild(self, num_pages: int) -> None:
        # Free the index tiers BEFORE the K/V realloc (super().rebuild frees + syncs +
        # empty_cache), then re-derive them at the new page count. If the index alloc itself
        # fails (OOM), null the K/V slab too and re-raise: a pool with a grown K/V slab and no
        # index slab would mis-serve silently. Rebuild is idle-only, so zeroing the ring here
        # cannot drop a live request's pending members.
        self._cmp_k_buffer = None
        self._pending_ring = None
        self._rope_positions = None
        super().rebuild(num_pages)
        self._zero_kv_slabs()
        try:
            self._alloc_index_tiers(num_pages)
        except Exception:
            self._kv_buffer = None
            self._k_buffer = None
            self._v_buffer = None
            self._scale_buffer = None
            raise

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        from .base import spec_kv_bytes_per_token
        from freetoken.attention import AttnType

        num_req_slots = config.max_running_req + 1
        per_token = 0
        fixed = 0
        for spec in config.model_config.kv_cache_group_specs():
            if spec.is_swa:
                continue
            per_token += spec_kv_bytes_per_token(spec, config, getattr(config, "kv_format", NONE))
            if spec.attn_type is AttnType.QSA:
                # One index-key row = all index layers at one position; a request slot holds a ring and one scratch slab row.
                row = spec.index_head_dim * spec.num_index_layers
                ring = cls.ring_capacity_for(spec.index_ratio, getattr(config, "decode_rows_per_req", 1) - 1)
                fixed += num_req_slots * row * (ring * _INDEX_DTYPE_BYTES + qsa_index_bytes(config))
                if config.model_config.model_is_mrope:
                    per_token += _ROPE_POS_BYTES
                if getattr(config, "kv_format", NONE) is OCTAVE:
                    entries = octave_window_entries(octave_forward_tokens(config))
                    fixed += octave_table_bytes(spec.num_layers, spec.num_kv_heads, spec.head_dim, config.dtype.itemsize, entries)
        return per_token * config.page_size, fixed, config.page_size, 0

    def unit_bytes(self) -> tuple[int, int]:
        # Only the shadow slab scales with pages, and only its non-scratch rows; the ring and
        # the scratch rows are the fixed term kv_cost reports separately.
        kv, swa = super().unit_bytes()
        tokens = int(self._kv_buffer.shape[2]) * int(self._kv_buffer.shape[3])
        slab = (
            self._num_index_layers
            * self._cmp_scratch_base
            * self._index_head_dim
            * self._cmp_k_buffer.element_size()
        )
        return kv + slab // tokens + (_ROPE_POS_BYTES if self._mrope else 0), swa

    def page_tensors(self) -> list[tuple[torch.Tensor, int, int]]:
        # the pending ring and the scratch rows belong to a request, not to a page
        out = super().page_tensors() + [(self._cmp_k_buffer, 1, self._page_size // self._index_ratio)]
        if self._rope_positions is not None:
            out.append((self._rope_positions, 0, self._page_size))
        return out

    def forget_exact_copies(self, pages: torch.Tensor) -> None:
        """The octave tables find a token by its slot id: a tag left by the page's last owner would serve that owner's K/V."""
        if self._octave_tables is None:
            return
        owned = torch.zeros(int(self._kv_buffer.shape[2]), dtype=torch.bool, device=pages.device)
        owned[pages.long()] = True
        for tags in (self._octave_tables[1], self._octave_tables[4]):
            tags.masked_fill_((tags >= 0) & owned[tags.clamp_min(0).long() // self._page_size], -1)

    def cmp_k_cache(self, slot: int) -> torch.Tensor:
        """Compressed index keys of one sparse layer: ``[rows, index_head_dim]``, e4m3 codes in uint8 when ``index_fp8``."""
        return self._cmp_k_buffer[slot]

    @property
    def index_fp8(self) -> bool:
        return self._index_fp8

    def pending_ring(self, slot: int) -> torch.Tensor:
        """One sparse layer's pending ring: ``[num_req_slots, ring_capacity, index_head_dim]``."""
        return self._pending_ring[:, slot]

    @property
    def rope_positions(self) -> torch.Tensor:
        """``[num_tokens, 3]`` int32 t/h/w rope position per KV slot (written by the QSA backend)."""
        assert self._rope_positions is not None, "rope positions are only kept on mrope models"
        return self._rope_positions

    @property
    def cmp_scratch_base(self) -> int:
        """First scratch row of ``cmp_k_cache``; row ``cmp_scratch_base + table_idx`` sinks a
        forward whose group does not close."""
        return self._cmp_scratch_base

    @property
    def index_ratio(self) -> int:
        return self._index_ratio

    @property
    def index_head_dim(self) -> int:
        return self._index_head_dim

    @property
    def ring_capacity(self) -> int:
        return self._ring_capacity

    @property
    def num_req_slots(self) -> int:
        return self._num_req_slots


def qsa_index_bytes(config) -> int:
    """Bytes per element of the compressed index-key slab."""
    return 1 if getattr(config, "indexer_kv_dtype", "auto") == "fp8" else _INDEX_DTYPE_BYTES


__all__ = ["QSAKVCache", "qsa_index_bytes", "octave_forward_tokens", "octave_window_entries", "octave_table_bytes"]
