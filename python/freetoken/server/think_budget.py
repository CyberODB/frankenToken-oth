"""Thinking budget ("budget forcing"): end a runaway chain of thought.

Some reasoning models (seen with Qwen4-35B-A3B under the Hermes agent, 2026-12-12) loop in
their thinking: "let me go do it ... Actually, wait ..." dozens of times, so a turn burns
minutes before it acts. A prompt rule ("reconsider at most once") steers the answer but not
the trained thinking style. This module caps the thinking itself:

* ``FREETOKEN_THINK_MAX_RECONSIDERS=N``: allow N sentence-start "Actually"/"Wait"
  reconsiders; when the next one starts, thinking is ended there.
* ``FREETOKEN_THINK_BUDGET_TOKENS=T``: end thinking after T completion tokens of reasoning.

Either unset or 0 disables that limit; both unset (the default) disables the feature. Only
the streaming chat path is capped (generation._generate_events_impl), and only text-only
requests (a request with images is never cut, so the vision path stays untouched).

How a cut works: the running generation is aborted, and a new one is submitted on the raw
prompt string = the rendered chat prompt + the reasoning so far (cut before the dangling
"Actually") + a short closing line + ``</think>``. The model then writes its answer (or tool
call) as if it had closed the thinking itself. The prefix cache makes the re-submit cheap.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

# A reconsider: "Actually"/"Wait" opening a sentence or line, optionally after a short filler
# ("Hmm, actually", "But wait", "OK actually"). Mid-sentence "actually" is normal prose and
# does not count. Lookbehind sees text before ``pos``, so incremental scans stay exact.
RECONSIDER_RE = re.compile(
    r"(?:(?<=[.!?\n])|^)[ \t]*(?:(?:Hmm|Oh|But|OK|Okay|No),?[ \t]+)?(?:[Aa]ctually|[Ww]ait)\b"
)

# An outside stop, not the model's own decision (user, 2026-12-12: "you kinda see where your thinking
# was stopped and understand your turn was stopped but not why yet"). It names no reason on purpose.
# What to do on seeing it is the model's prompt's job (computa: SOUL rule 11, report and wait).
CLOSE_LINE = "\n\n[Stopped here. Your thinking was cut off from outside.]\n"
THINK_END = "</think>\n\n"


def _env_int(name: str) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return max(0, int(raw)) if raw else 0
    except ValueError:
        return 0


@dataclass
class ThinkBudget:
    max_tokens: int = 0       # 0 = no token limit
    max_reconsiders: int = 0  # 0 = no reconsider limit

    @classmethod
    def from_env(cls) -> "ThinkBudget | None":
        b = cls(_env_int("FREETOKEN_THINK_BUDGET_TOKENS"), _env_int("FREETOKEN_THINK_MAX_RECONSIDERS"))
        return b if (b.max_tokens or b.max_reconsiders) else None


class ThinkTracker:
    """Follows one generation's raw reasoning text and says where to cut it.

    ``feed`` takes each raw output chunk (before any parsing) and its completion-token
    count; it returns None to go on, or the index in ``raw`` where the thinking should
    be cut (the start of the reconsider that broke the limit, or the end of the text for
    the token budget)."""

    def __init__(self, budget: ThinkBudget) -> None:
        self.budget = budget
        self.raw = ""
        self.tokens = 0
        self.reconsiders = 0
        self._scan_from = 0  # matches starting before this were already counted
        self.reason = ""

    def feed(self, text: str, completion_tokens: int) -> int | None:
        self.raw += text
        self.tokens += completion_tokens
        b = self.budget
        if b.max_reconsiders:
            # Re-scan a short tail so a marker split across chunks is still seen, but
            # only count matches that start at or after the last counted one's end.
            start = max(0, self._scan_from - 24)
            for m in RECONSIDER_RE.finditer(self.raw, start):
                if m.start() < self._scan_from:
                    continue
                # A word cut at the chunk end ("Actu") is not a match yet; a full word
                # right at the end might still grow ("Waiting"), so wait for one more char.
                if m.end() == len(self.raw):
                    break
                self._scan_from = m.end()
                self.reconsiders += 1
                if self.reconsiders > b.max_reconsiders:
                    self.reason = f"{self.reconsiders} reconsiders"
                    return self._sentence_start(m.start())
        if b.max_tokens and self.tokens >= b.max_tokens:
            self.reason = f"{self.tokens} reasoning tokens"
            return len(self.raw)
        return None

    def _sentence_start(self, idx: int) -> int:
        # Drop the whitespace/filler before the marker too, so the kept text ends cleanly.
        while idx > 0 and self.raw[idx - 1] in " \t":
            idx -= 1
        return idx
