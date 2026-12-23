"""FREETOKEN_BANK_DTYPE: the saved copy of a linear-attention state may be rounded, the live state never is."""

from __future__ import annotations

import pytest
import torch

from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.models.config import LinearGatedDeltaGroupConfig


def _pool(device="cpu"):
    group = LinearGatedDeltaGroupConfig(
        name="linear", layer_ids=(0, 1), num_key_heads=2, num_value_heads=4,
        key_head_dim=16, value_head_dim=16, conv_kernel_dim=4, output_gate="silu",
    )
    return LinearStatePool(group=group, num_slots=4, dtype=torch.bfloat16, device=torch.device(device), tp_size=1, host_slots=3)


def _round_trip(pool):
    """Archive slot 1 to the bank and restore it into slot 2."""
    gen = torch.Generator().manual_seed(0)
    pool.recurrent_states[:, 1] = torch.randn(pool.recurrent_states[:, 1].shape, generator=gen)
    pool.conv_states[:, 1] = torch.randn(pool.conv_states[:, 1].shape, generator=gen).to(pool.conv_states.dtype)
    live = pool.recurrent_states[:, 1].clone()
    pool.to_host(1, 1)
    pool.from_host(1, 2)
    assert torch.equal(pool.recurrent_states[:, 1], live), "archiving must not touch the live state"
    assert torch.equal(pool.conv_states[:, 2], pool.conv_states[:, 1])
    return live, pool.recurrent_states[:, 2]


def test_default_is_exact(monkeypatch):
    monkeypatch.delenv("FREETOKEN_BANK_DTYPE", raising=False)
    pool = _pool()
    assert pool.host_recurrent_states.dtype == pool.recurrent_states.dtype
    live, restored = _round_trip(pool)
    assert torch.equal(restored, live)


def test_bf16_stores_the_rounded_state_in_half_the_room(monkeypatch):
    full = _pool().host_recurrent_states.nbytes
    monkeypatch.setenv("FREETOKEN_BANK_DTYPE", "BF16 ")  # case and stray spaces from a .cmd file are fine
    pool = _pool()
    assert pool.host_recurrent_states.nbytes * 2 == full
    live, restored = _round_trip(pool)
    assert restored.dtype == live.dtype
    assert torch.equal(restored, live.to(torch.bfloat16).to(live.dtype))


def test_int8_is_within_half_a_step_of_each_row(monkeypatch):
    monkeypatch.setenv("FREETOKEN_BANK_DTYPE", "int8")
    pool = _pool()
    assert pool.host_recurrent_states.dtype == torch.int8
    live, restored = _round_trip(pool)
    step = live.abs().amax(dim=-1, keepdim=True) / 127
    assert ((restored - live).abs() <= step * 0.5001).all()


def test_an_unknown_dtype_is_refused(monkeypatch):
    monkeypatch.setenv("FREETOKEN_BANK_DTYPE", "fp16")
    with pytest.raises(ValueError, match="must be fp32, bf16 or int8"):
        _pool()


@pytest.mark.parametrize("pageable, pinned", [(None, True), ("1", False)])
def test_pageable_switch_keeps_the_bank_out_of_pinned_memory(monkeypatch, pageable, pinned):
    if pageable is None:
        monkeypatch.delenv("FREETOKEN_HOST_BANK_PAGEABLE", raising=False)
    else:
        monkeypatch.setenv("FREETOKEN_HOST_BANK_PAGEABLE", pageable)
    pool = _pool()
    asked = []
    real_zeros = torch.zeros

    def zeros(*args, pin_memory=False, **kwargs):
        asked.append(pin_memory)
        return real_zeros(*args, **kwargs)

    # The bank only pins for a GPU pool. Rebuild just the bank as if this were one: no GPU needed.
    pool._device = torch.device("cuda")
    monkeypatch.setattr(torch, "zeros", zeros)
    pool._alloc_host_bank(3, 2, pool.conv_states.shape[2], pool.recurrent_states.shape[2])
    assert asked == [pinned, pinned]
