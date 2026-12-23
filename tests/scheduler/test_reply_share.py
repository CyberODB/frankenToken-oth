"""FT_SCHED_SHARE_REPLY (scheduler/reply_share.py): chats share the KV set aside for replies, and one may pause.

Real cache manager, admission and scheduling step on the CPU. Only the model is replaced: a chat stops at a length drawn
beforehand, which the scheduler never gets to see.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from freetoken.core import SamplingParams
from freetoken.scheduler.cache import CacheManager
from freetoken.scheduler.decode import DecodeManager
from freetoken.scheduler.prefill import ChunkedReq, PrefillManager
from freetoken.scheduler.reply_share import ReplyShare, is_safe
from freetoken.scheduler.scheduler import Scheduler
from freetoken.scheduler.table import TableManager
from freetoken.scheduler.utils import PendingReq

PAGE = 4
CHUNK = 32


class Rig:
    """The scheduling loop around the real managers. ``overlap``: results are processed one step late, as the live loop
    does; ``drafts``: each decode step also holds that many provisional tokens and gives the rejected ones back."""

    def __init__(self, pages: int, share=True, overlap=True, drafts=0, rows=4):
        table = torch.zeros(rows, 4096, dtype=torch.int32)
        self.cm = CacheManager(pages, PAGE, table, "radix")
        self.tm = TableManager(max_running_reqs=rows, page_table=table)
        self.dm = DecodeManager(PAGE, token_headroom=drafts)
        self.pm = PrefillManager(self.cm, self.tm, self.dm, token_headroom=drafts)
        self.share = None
        if share:
            self.share = self.pm.share = self.dm.share = ReplyShare(self.cm, self.pm, drafts)
        self.overlap, self.drafts, self.pages = overlap, drafts, pages
        self.stub = SimpleNamespace(prefill_budget=CHUNK, prefill_manager=self.pm, decode_manager=self.dm,
                                    _prepare_batch=lambda b: b, _report_prompt_admissions=lambda b: None)
        self.last = None
        self.stop_at: dict[int, int] = {}
        self.ended: dict[int, int] = {}  # uid -> reply tokens
        self.just_finished: set = set()
        self.most_running = self.pauses = self.steps = 0
        self.batches: list = []

    def add(self, uid: int, ids: torch.Tensor, max_tokens: int, stop_at: int) -> None:
        self.stop_at[uid] = min(stop_at, max_tokens)
        self.pm.pending_list.append(PendingReq(uid, ids.to(torch.int32), SamplingParams(max_tokens=max_tokens)))

    def abort(self, uid: int) -> None:
        req = self.pm.abort_req(uid) or self.dm.abort_req(uid)
        self.ended.setdefault(uid, -1)
        if req is None:
            return
        if self.last is not None and req in self.last.reqs:
            req.aborted = True
        else:
            self._free(req)

    def _free(self, req) -> None:
        if req.table_idx != -1:
            self.cm.cache_req(req, finished=True)
            self.tm.free(req.table_idx)
            req.table_idx = -1

    def step(self) -> None:
        self.steps += 1
        assert self.steps < 20_000, f"stuck: ended {sorted(self.ended)}"
        batch = Scheduler._schedule_next_batch(self.stub)
        if batch is not None:
            self.batches.append((batch.phase, [r.uid for r in batch.reqs]))
            if batch.is_decode:
                self.pauses += len(self.dm.running_reqs) - len(batch.reqs)
                for r in batch.reqs:
                    if self.drafts:
                        r.widen_pending(self.drafts)
            self.cm.allocate_paged(batch.reqs)  # fails when the pool is over-promised
            if not (batch.is_decode and self.drafts):
                for r in batch.reqs:
                    r.complete_one()
                self.dm.filter_reqs(batch.reqs)
            self.most_running = max(self.most_running, len(self.dm.running_reqs))
        if self.overlap:
            self.last, done = batch, self.last
        else:
            done = batch
        if done is not None:
            self._drain(done)

    def _drain(self, batch) -> None:
        finished = set()
        with self.cm.lazy_free_region():
            for r in batch.reqs:
                if r.aborted:
                    self.dm.remove_req(r)
                    self._free(r)
                    finished.add(r)
                elif isinstance(r, ChunkedReq) or r in self.just_finished:
                    continue
                else:
                    n = 1
                    left = self.stop_at[r.uid] - (len(r.input_ids) - r.prompt_len)
                    if batch.is_decode and self.drafts:
                        n = min(left, random.Random(self.steps * 31 + r.uid).randint(1, self.drafts + 1))
                    r.append_host(torch.full((n,), 100_000 + r.uid, dtype=torch.int32))
                    if batch.is_decode and self.drafts:
                        was = r.cached_len
                        r.commit_pending(n)
                        self.cm.rollback_tail(r, r.cached_len, was + self.drafts + 1)
                    if left == n:
                        self.dm.remove_req(r)
                        self.ended[r.uid] = len(r.input_ids) - r.prompt_len
                        self._free(r)
                        finished.add(r)
                    elif batch.is_prefill:
                        self.cm.cache_req(r, finished=False)
        self.just_finished = finished

    @property
    def busy(self) -> bool:
        return self.last is not None or self.pm.runnable or self.dm.runnable


def _random_run(seed: int, monkeypatch, fair: bool, share=True, overlap=True, drafts=0) -> Rig:
    monkeypatch.setenv("FT_SCHED_FAIR", "1" if fair else "0")
    monkeypatch.setenv("FT_SCHED_DECODE_STEPS", "3")
    rng = random.Random(seed)
    rig = Rig(pages=60, share=share, overlap=overlap, drafts=drafts)
    starts = [torch.arange(s * 1000, s * 1000 + 400) for s in range(3)]
    todo = []
    for uid in range(24):
        prompt = rng.choice([rng.randint(3, 20), rng.randint(40, 110)])
        shared = rng.randint(0, prompt - 1) if rng.random() < 0.5 else 0
        ids = torch.cat([rng.choice(starts)[:shared], torch.arange(prompt - shared) + 10_000 * (uid + 1)])
        reply = rng.randint(1, 60 * PAGE - prompt - drafts - PAGE)
        todo.append((uid, ids, reply, reply if rng.random() < 0.4 else rng.randint(1, reply)))
    while todo or rig.busy:
        while todo and rng.random() < 0.3:
            rig.add(*todo.pop(0))
        if rng.random() < 0.01 and rig.stop_at:
            uid = rng.choice(list(rig.stop_at))
            if uid not in rig.ended:
                rig.abort(uid)
        rig.step()
    for uid, wanted in rig.stop_at.items():
        assert rig.ended[uid] in (wanted, -1), "a chat lost or gained tokens"
    assert rig.cm.available_size == rig.pages * PAGE, "pages went missing"
    if share:
        assert rig.share.forced_steps == 0
    return rig


SEEDS = range(12)
KINDS = {"overlap": dict(), "one at a time": dict(overlap=False), "drafts": dict(overlap=False, drafts=3)}


@pytest.mark.parametrize("fair", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_random_chats_all_finish_and_the_pool_never_runs_out(monkeypatch, kind, fair):
    runs = [_random_run(seed, monkeypatch, fair, **KINDS[kind]) for seed in SEEDS]
    assert sum(r.pauses for r in runs) > 100, "nothing ever paused: the pool is too big to test anything"


def test_more_chats_run_together_than_with_full_reservations(monkeypatch):
    monkeypatch.setenv("FT_SCHED_FAIR", "0")
    most = {}
    for share in (False, True):
        rig = Rig(pages=60, share=share)
        for uid in range(3):
            rig.add(uid, torch.arange(20) + 1000 * uid, max_tokens=120, stop_at=10)
        while rig.busy:
            rig.step()
        most[share] = rig.most_running
    assert most == {False: 1, True: 3}


def test_a_paused_chat_goes_on_when_another_ends(monkeypatch):
    monkeypatch.setenv("FT_SCHED_FAIR", "0")
    rig = Rig(pages=60)
    for uid in (1, 2):  # 11 pages of prompt each, 38 left: enough for one longest reply (29), not for two
        rig.add(uid, torch.arange(40) + 1000 * uid, max_tokens=120, stop_at=120)
    while rig.busy:
        rig.step()
        if rig.share.any_paused:
            assert 1 not in rig.ended or 2 not in rig.ended
    assert rig.pauses > 0
    assert rig.ended == {1: 120, 2: 120}
    decodes = [uids for phase, uids in rig.batches if phase == "decode"]
    assert decodes[0] == [1, 2] and [1] in decodes, "the oldest keeps going"


def test_no_new_chat_starts_while_one_is_paused(monkeypatch):
    monkeypatch.setenv("FT_SCHED_FAIR", "0")
    rig = Rig(pages=60)
    for uid in (1, 2):
        rig.add(uid, torch.arange(40) + 1000 * uid, max_tokens=120, stop_at=120)
    while not rig.share.any_paused:
        rig.step()
    rig.add(3, torch.arange(4) + 9000, max_tokens=1, stop_at=1)
    while rig.share.any_paused:
        assert 3 not in rig.ended
        rig.step()
    while rig.busy:
        rig.step()
    assert rig.ended == {1: 120, 2: 120, 3: 1}


def test_order_of_finishing():
    assert is_safe(10, [])
    assert is_safe(10, [(10, 0), (10, 0)]), "one after the other"
    assert is_safe(5, [(5, 7), (12, 0)]), "the second can use what the first gives back"
    assert not is_safe(5, [(5, 6), (12, 0)])
    assert not is_safe(5, [(6, 100), (7, 100)])


# ---- deliberate mistakes the random run has to catch

def _runs_break(monkeypatch) -> bool:
    for seed in SEEDS:
        try:
            _random_run(seed, monkeypatch, fair=True)
        except Exception:  # noqa: BLE001 - an assertion here, a failed eviction in the cache
            return True
    return False


def test_the_random_run_notices_a_missing_check_while_writing(monkeypatch):
    monkeypatch.setattr(ReplyShare, "runnable_now", lambda self, reqs: reqs)
    assert _runs_break(monkeypatch)


def test_the_random_run_notices_forgotten_half_read_prompts(monkeypatch):
    monkeypatch.setattr(ReplyShare, "_half_read", lambda self: [])
    assert _runs_break(monkeypatch)


def test_the_random_run_notices_a_check_of_the_first_chat_only(monkeypatch):
    monkeypatch.setattr("freetoken.scheduler.reply_share.is_safe",
                        lambda available, replies: min((n for n, _ in replies), default=0) <= available)
    assert _runs_break(monkeypatch)
