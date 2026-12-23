"""FT_SCHED_FAIR: decode turns between prefill chunks, and short prompts ahead of a long one mid-read."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.core import SamplingParams
from freetoken.scheduler.cache import CacheManager
from freetoken.scheduler.decode import DecodeManager
from freetoken.scheduler.prefill import SHORT_FIRST_MAX_SKIPS, PrefillManager
from freetoken.scheduler.scheduler import Scheduler
from freetoken.scheduler.table import TableManager
from freetoken.scheduler.utils import PendingReq


def _scheduler(prefills: int, decoding: bool):
    """A stub scheduler with `prefills` prefill batches left; the returned function runs one scheduling step."""
    left = [prefills]
    asked = []

    def next_prefill(_budget, short_first=False):
        asked.append(short_first)
        left[0] -= 1
        return "prefill" if left[0] >= 0 else None

    stub = SimpleNamespace(
        prefill_budget=64,
        prefill_manager=SimpleNamespace(schedule_next_batch=next_prefill),
        decode_manager=SimpleNamespace(runnable=decoding, schedule_next_batch=lambda: "decode" if decoding else None),
        _prepare_batch=lambda batch: batch,
        _report_prompt_admissions=lambda _batch: None,
    )
    return stub, asked, lambda: Scheduler._schedule_next_batch(stub)


def test_default_policy_is_prefill_first(monkeypatch):
    monkeypatch.delenv("FT_SCHED_FAIR", raising=False)
    _stub, asked, step = _scheduler(prefills=3, decoding=True)
    assert [step() for _ in range(5)] == ["prefill"] * 3 + ["decode"] * 2
    assert not any(asked), "short_first is part of the fair policy only"


def test_fair_policy_gives_decodes_their_steps_after_each_prefill(monkeypatch):
    monkeypatch.setenv("FT_SCHED_FAIR", "1")
    monkeypatch.setenv("FT_SCHED_DECODE_STEPS", "2")
    _stub, asked, step = _scheduler(prefills=2, decoding=True)
    assert [step() for _ in range(8)] == ["prefill", "decode", "decode"] * 2 + ["decode"] * 2
    assert all(asked)


def test_fair_policy_does_not_wait_for_absent_decodes(monkeypatch):
    monkeypatch.setenv("FT_SCHED_FAIR", "1")
    _stub, _asked, step = _scheduler(prefills=3, decoding=False)
    assert [step() for _ in range(4)] == ["prefill"] * 3 + [None]


@pytest.fixture
def prefill():
    page_table = torch.zeros(8, 512, dtype=torch.int32)
    cache = CacheManager(2048, 1, page_table, "radix")
    return PrefillManager(cache, TableManager(max_running_reqs=8, page_table=page_table), DecodeManager(page_size=1))


def _add(prefill, uid: int, length: int) -> None:
    ids = torch.arange(uid * 1000, uid * 1000 + length, dtype=torch.int32)
    prefill.pending_list.append(PendingReq(uid, ids, SamplingParams(max_tokens=1)))


def _step(prefill, short_first=True) -> list[tuple[int, int]]:
    """(uid, tokens read) for each request in the next batch."""
    batch = prefill.schedule_next_batch(64, short_first=short_first)
    out = [(req.uid, req.extend_len) for req in batch.reqs]
    for req in batch.reqs:
        req.complete_one()
    return out


def test_a_short_prompt_goes_between_the_chunks_of_a_long_one(prefill):
    _add(prefill, 1, 200)
    assert _step(prefill) == [(1, 64)]
    _add(prefill, 2, 10)
    assert _step(prefill) == [(2, 10)], "the short one gets a pass of its own"
    assert _step(prefill) == [(1, 64)], "and the long one's next chunk is full size"


def test_without_the_fair_policy_the_short_prompt_waits(prefill):
    _add(prefill, 1, 200)
    _step(prefill, short_first=False)
    _add(prefill, 2, 10)
    assert [_step(prefill, short_first=False) for _ in range(3)] == [[(1, 64)], [(1, 64)], [(1, 8), (2, 10)]]


def test_a_second_long_prompt_does_not_jump_the_queue(prefill):
    _add(prefill, 1, 200)
    _step(prefill)
    _add(prefill, 2, 100)
    assert _step(prefill) == [(1, 64)]


def test_a_short_prompt_is_not_split_by_a_leftover_budget(prefill):
    _add(prefill, 1, 200)
    _step(prefill)
    _add(prefill, 2, 40)
    _add(prefill, 3, 40)
    assert _step(prefill) == [(2, 40)]
    assert _step(prefill) == [(3, 40)]
    assert _step(prefill) == [(1, 64)]


def test_short_prompts_cannot_starve_the_long_one(prefill):
    _add(prefill, 1, 200)
    _step(prefill)
    served = []
    for uid in range(2, 2 + SHORT_FIRST_MAX_SKIPS + 1):
        _add(prefill, uid, 60)
        served.append(_step(prefill)[0][0])
    assert served == [2, 3, 4, 5, 1]


def _small_pool(pages: int) -> PrefillManager:
    page_table = torch.zeros(8, 512, dtype=torch.int32)
    cache = CacheManager(pages, 1, page_table, "radix")
    return PrefillManager(cache, TableManager(max_running_reqs=8, page_table=page_table), DecodeManager(page_size=1))


@pytest.mark.parametrize("pages, second_pass", [(271, [(2, 10)]), (270, [(1, 64)])])
def test_a_short_prompt_leaves_the_half_read_one_its_kv(pages, second_pass):
    """200 + 1 tokens half read and 10 + 60 new need 271: one page less and the short one must wait."""
    prefill = _small_pool(pages)
    ids = torch.arange(200, dtype=torch.int32)
    prefill.pending_list.append(PendingReq(1, ids, SamplingParams(max_tokens=1)))
    batch = prefill.schedule_next_batch(64, short_first=True)
    prefill.cache_manager.allocate_paged(batch.reqs)
    batch.reqs[0].complete_one()

    prefill.pending_list.append(PendingReq(2, ids[:10] + 1000, SamplingParams(max_tokens=60)))
    batch = prefill.schedule_next_batch(64, short_first=True)
    assert [(r.uid, r.extend_len) for r in batch.reqs] == second_pass
