"""Thinking budget (budget forcing): a runaway chain of thought is cut, the engine request is
re-submitted with a forced </think>, and the stream carries on as one response."""
from __future__ import annotations

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PY = os.path.join(_ROOT, "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from freetoken.core import SamplingParams  # noqa: E402
from freetoken.message import UserReply  # noqa: E402
from freetoken.server.generation import (  # noqa: E402
    ContentDelta,
    GenDone,
    GenSpec,
    GenUsage,
    ReasoningDelta,
    _generate_events_impl,
)
from freetoken.server.think_budget import (  # noqa: E402
    CLOSE_LINE,
    THINK_END,
    ThinkBudget,
    ThinkTracker,
)

PROMPT = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"


def _ack(uid: int, out: str = "", completion: int = 1, prompt: int = 0, finished: bool = False) -> UserReply:
    return UserReply(
        uid=uid, incremental_output=out, finished=finished, prompt_tokens_delta=prompt,
        completion_tokens_delta=completion, finish_reason="stop" if finished else None,
    )


class FakeState:
    def __init__(self, scripts: dict[int, list[UserReply]]) -> None:
        self.config = SimpleNamespace(
            mm=SimpleNamespace(text_model_only=False, disabled_encoders=frozenset()),
            model_path="/m", served_model_name="unit-model",
            tool_call_parser=None, reasoning_parser="qwen4",
        )
        self.scripts = scripts
        self.sent: list = []
        self.aborted: list[int] = []
        self._next = 43

    def new_user(self) -> int:
        uid, self._next = self._next, self._next + 1
        return uid

    async def send_one(self, msg) -> None:
        self.sent.append(msg)

    async def abort_user(self, uid: int) -> None:
        self.aborted.append(uid)

    def frontend_tokenizer(self):
        return SimpleNamespace(render_prompt=lambda msg: PROMPT)

    async def wait_for_ack(self, uid: int):
        for reply in self.scripts[uid]:
            yield reply


def _spec() -> GenSpec:
    return GenSpec(messages=[{"role": "user", "content": "hi"}], sampling_params=SamplingParams(max_tokens=1000))


async def _collect(st: FakeState):
    out = []
    async for ev in _generate_events_impl(42, _spec(), st, GenUsage()):
        out.append(ev)
    return out


def _texts(events):
    reasoning = "".join(e.text for e in events if isinstance(e, ReasoningDelta))
    content = "".join(e.text for e in events if isinstance(e, ContentDelta))
    done = [e for e in events if isinstance(e, GenDone)]
    return reasoning, content, done[-1]


# Rule A decides a reconsider only once the next 80 characters are in, so each step carries a
# churn sentence of over 80 characters (no digits or code, so nothing in it is a working fix).
PAD = " Let me reconsider whether this is really the right way to go about the whole thing here. "
LOOP = ["Plan A." + PAD, "Actually, B." + PAD, "Wait, C." + PAD, "Actually, D." + PAD, "Hmm, actually E." + PAD]


def test_off_by_default_is_passthrough(monkeypatch):
    monkeypatch.delenv("FREETOKEN_THINK_MAX_RECONSIDERS", raising=False)
    monkeypatch.delenv("FREETOKEN_THINK_BUDGET_TOKENS", raising=False)
    st = FakeState({42: [_ack(42, t) for t in LOOP] + [_ack(42, "</think>\n\nok", finished=True)]})
    reasoning, content, done = _texts(asyncio.run(_collect(st)))
    assert reasoning == "".join(LOOP)
    assert content == "\n\nok"
    assert st.sent == [] and st.aborted == []


def test_reconsider_cap_forces_think_end(monkeypatch):
    monkeypatch.setenv("FREETOKEN_THINK_MAX_RECONSIDERS", "2")
    monkeypatch.delenv("FREETOKEN_THINK_BUDGET_TOKENS", raising=False)
    st = FakeState({
        42: [_ack(42, t, prompt=(100 if i == 0 else 0)) for i, t in enumerate(LOOP)],
        43: [_ack(43, "Doing it now.", prompt=130), _ack(43, "", finished=True)],
    })
    reasoning, content, done = _texts(asyncio.run(_collect(st)))
    kept = "".join(LOOP[:4])
    # The third reconsider ("Actually, D.") breaks the cap once its 80 characters are in; what was
    # streamed is kept as is, so the client and the new prompt agree. Then the close line.
    assert reasoning == kept + CLOSE_LINE
    assert content == "\n\nDoing it now."
    assert st.aborted == [42]
    (msg,) = st.sent
    assert msg.uid == 43 and msg.text == PROMPT + kept + CLOSE_LINE + THINK_END
    assert msg.sampling_params.max_tokens == 1000 - 4  # 4 reasoning tokens used before the cut
    # The prompt is counted once; completions from both requests add up.
    assert (done.prompt_tokens, done.completion_tokens) == (100, 4 + 2)


def test_natural_end_before_cap_is_untouched(monkeypatch):
    monkeypatch.setenv("FREETOKEN_THINK_MAX_RECONSIDERS", "2")
    st = FakeState({42: [_ack(42, "Plan A. "), _ack(42, "Actually, B.\n</think>\n\nWait, this is content. Actually fine.", finished=True)]})
    reasoning, content, _ = _texts(asyncio.run(_collect(st)))
    assert st.sent == [] and st.aborted == []
    assert content.endswith("Actually fine.")


def test_token_budget(monkeypatch):
    monkeypatch.delenv("FREETOKEN_THINK_MAX_RECONSIDERS", raising=False)
    monkeypatch.setenv("FREETOKEN_THINK_BUDGET_TOKENS", "3")
    st = FakeState({
        42: [_ack(42, "one ", completion=1), _ack(42, "two ", completion=1), _ack(42, "three ", completion=1), _ack(42, "four ")],
        43: [_ack(43, "Answer.", finished=True)],
    })
    reasoning, content, _ = _texts(asyncio.run(_collect(st)))
    assert st.sent[0].text == PROMPT + "one two three " + CLOSE_LINE + THINK_END
    assert content == "\n\nAnswer."


def test_disconnect_after_switch_aborts_second_request(monkeypatch):
    monkeypatch.setenv("FREETOKEN_THINK_MAX_RECONSIDERS", "1")
    st = FakeState({
        42: [_ack(42, "A." + PAD), _ack(42, "Actually B." + PAD), _ack(42, "Wait C." + PAD)],
        43: [_ack(43, "x"), _ack(43, "y"), _ack(43, "z", finished=True)],
    })

    # The real FrontendManager.abort_user (which follows think_forward), on a bare instance.
    from freetoken.server import api_server

    sent_aborts: list[int] = []
    real = object.__new__(api_server.FrontendManager)
    real.ack_map, real.event_map = {}, {}
    real.stats = SimpleNamespace(on_abort=lambda uid: None)

    async def send_one(msg):
        if type(msg).__name__ == "AbortMsg":
            sent_aborts.append(msg.uid)
        else:
            st.sent.append(msg)

    real.send_one = send_one
    st.abort_user = lambda uid: api_server.FrontendManager.abort_user(real, uid)
    real.think_forward = {}
    st.think_forward = real.think_forward

    async def drop_on_content():
        gen = _generate_events_impl(42, _spec(), st, GenUsage())
        async for ev in gen:
            if isinstance(ev, ContentDelta) and "x" in ev.text:
                break
        # What stream_with_cancellation does on a disconnect: abort the uid it knows.
        await st.abort_user(42)
        await gen.aclose()

    asyncio.run(drop_on_content())
    # 42 once at the cut, then again from the disconnect, which follows the forward to 43.
    assert sent_aborts == [42, 42, 43]
    assert real.think_forward == {}


def test_image_request_is_never_cut(monkeypatch):
    monkeypatch.setenv("FREETOKEN_THINK_MAX_RECONSIDERS", "1")
    spec = GenSpec(
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "measure"}]}],
        sampling_params=SamplingParams(max_tokens=100),
    )
    st = FakeState({42: [_ack(42, t) for t in LOOP] + [_ack(42, "</think>ok", finished=True)]})

    async def run():
        return [ev async for ev in _generate_events_impl(42, spec, st, GenUsage())]

    asyncio.run(run())
    assert st.sent == []


def test_tracker_counts_marker_split_across_chunks():
    tr = ThinkTracker(ThinkBudget(max_reconsiders=5))
    for chunk in ["Done.\nAct", "ually, no", ". It is actually fine. ", "Wait", "ing room. Wait,"]:
        tr.feed(chunk, 1)
    assert tr.reconsiders == 0  # nothing decided before 80 characters follow
    tr.feed(PAD, 1)
    # "Actually" (split) and the final "Wait," count; mid-sentence "actually" and "Waiting" do not.
    assert tr.reconsiders == 2


def test_working_fixes_are_not_counted():
    """Rule A: a reconsider with a number, unit, code or maths right after it is the model fixing
    its own work (real lines from Hermes's CAD thinking, 2026-12-12); only churn counts."""
    tr = ThinkTracker(ThinkBudget(max_reconsiders=1))
    working = [
        "Hmm, actually the lips span z -17.62..-2.27, with the top around -2.3 and the follower below it all. ",
        "Wait, rotation_matrix(angle, direction) rotates by angle about direction, by the right-hand rule. ",
        "Actually, the script returns three values, not two, so the unpacking in the scan loop is wrong here. ",
    ]
    for line in working:
        assert tr.feed(line, 1) is None
    assert (tr.working, tr.reconsiders) == (3, 0)
    assert tr.feed("Actually," + PAD, 1) is None  # first churn: 1 of 1 allowed
    cut = tr.feed("Wait," + PAD, 1)  # second churn breaks the cap
    assert cut == len(tr.raw) and tr.reconsiders == 2 and "3 working" in tr.reason


def test_numbered_churn_still_counts():
    """List numbers on the next lines are not working signs (live check 2026-12-12)."""
    tr = ThinkTracker(ThinkBudget(max_reconsiders=2))
    lines = "".join(f"{i}. Wait, maybe I should ask the user first instead.\n" for i in range(1, 8))
    assert tr.feed(lines, 1) is not None
    assert tr.working == 0 and tr.reconsiders == 3
