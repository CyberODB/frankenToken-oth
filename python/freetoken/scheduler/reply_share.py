"""FT_SCHED_SHARE_REPLY=1: running chats share the KV set aside for replies (off by default).

A chat normally sets aside KV for its longest allowed reply, though most replies end far earlier: at a 32k reply cap four
chats hold 131k tokens that are rarely written. Here prompts stay reserved in full, and replies only have to be able to
finish *one after another* (Dijkstra's banker's algorithm): some chat's worst case fits now, what it wrote comes back when
it ends, then the next one's fits, and so on. A chat whose next page would break that order sits out decode steps until
another ends. Nothing is thrown away or recomputed; the price is that a chat can pause in the middle of its reply.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List, NamedTuple, Tuple

from freetoken.core import Req
from freetoken.utils import div_ceil, init_logger

if TYPE_CHECKING:
    from .cache import CacheManager
    from .prefill import PrefillManager

logger = init_logger(__name__)


class Claim(NamedTuple):
    """One chat's KV, in pages. The first reply token counts as prompt: under overlap scheduling it can enter the shared
    prefix tree with the prompt, so its page is not sure to come back when the chat ends."""

    prompt: int  # still to be read; never handed to anyone else
    need: int  # what the longest reply can still take
    held: int  # reply pages taken so far; they are this chat's alone, so they come back when it ends


def is_safe(available: int, replies: Iterable[Tuple[int, int]]) -> bool:
    """Whether every (need, held) reply can run to its longest, one after another. Smallest need first is enough: each
    chat that ends only adds pages."""
    for need, held in sorted(replies):
        if need > available:
            return False
        available += held
    return True


class ReplyShare:
    def __init__(self, cache_manager: CacheManager, prefill_manager: PrefillManager, token_headroom: int = 0) -> None:
        self.cache_manager = cache_manager
        self.prefill_manager = prefill_manager
        self.token_headroom = token_headroom
        self._paused: set[Req] = set()
        self._empty_steps = 0
        self.forced_steps = 0  # stays 0 unless the accounting is wrong

    def claim(self, prompt_len: int, total_len: int, cached_len: int) -> Claim:
        page = self.cache_manager.page_size
        have = div_ceil(cached_len, page)
        start = div_ceil(min(prompt_len + 1, total_len), page)
        end = div_ceil(total_len + self.token_headroom, page)
        return Claim(max(0, start - have), end - max(have, start), max(0, have - start))

    def _of(self, req: Req) -> Claim:
        return self.claim(req.prompt_len, req.max_device_len, req.cached_len)

    def _half_read(self) -> List[Claim]:
        """Prompts still being read: they are not in the decode set yet, but they were let in and must be able to finish."""
        return [
            self.claim(p.input_len, p.input_len + p.output_len, p.chunked_req.cached_len)
            for p in self.prefill_manager.pending_list
            if p.chunked_req is not None
        ]

    def all_claims(self) -> List[Claim]:
        return [self._of(r) for r in self.prefill_manager.decode_manager.running_reqs] + self._half_read()

    def fits(self, claims: List[Claim]) -> bool:
        free = self.cache_manager.available_size // self.cache_manager.page_size
        return is_safe(free - sum(c.prompt for c in claims), [(c.need, c.held) for c in claims])

    @property
    def any_paused(self) -> bool:
        """No new chat starts while one is paused, or a stream of new ones could keep it paused for good."""
        self._paused &= self.prefill_manager.decode_manager.running_reqs
        return bool(self._paused)

    def runnable_now(self, reqs: List[Req]) -> List[Req]:
        """The chats that may take this decode step, oldest first. Empty while the pages of a chat that just ended are
        still on their way back (overlap scheduling returns them one step later)."""
        page = self.cache_manager.page_size
        claims = {r: self._of(r) for r in reqs}
        unread = self._half_read()
        free = self.cache_manager.available_size // page
        free -= sum(c.prompt for c in claims.values()) + sum(c.prompt for c in unread)
        replies = {r: (c.need, c.held) for r, c in claims.items()}
        waiting = [(c.need, c.held) for c in unread]
        granted = []
        for r in reqs:
            need, held = replies[r]
            have = div_ceil(r.cached_len, page) + claims[r].prompt
            take = max(0, div_ceil(r.device_len + self.token_headroom, page) - have)
            if take:
                after = {**replies, r: (need - take, held + take)}
                if not is_safe(free - take, [*after.values(), *waiting]):
                    continue
                free, replies = free - take, after
            granted.append(r)

        self._empty_steps = 0 if granted else self._empty_steps + 1
        if self._empty_steps > 2:
            # Two empty steps give every ended chat's pages time to return, so the accounting must be off. A server that
            # silently stops is the worst outcome: run the oldest chat alone and say so.
            self.forced_steps += 1
            logger.critical_rank0(f"reply sharing: no chat can go on with {free} pages free; running req {reqs[0].uid} alone")
            granted = reqs[:1]
        if granted:
            paused = set(reqs) - set(granted)
            for r in sorted(paused - self._paused, key=lambda r: r.uid):
                logger.info_rank0(f"reply sharing: req {r.uid} paused at {r.device_len} tokens, KV is short until another chat ends")
            for r in granted:
                if r in self._paused:
                    logger.info_rank0(f"reply sharing: req {r.uid} goes on")
            self._paused = paused
        return granted
