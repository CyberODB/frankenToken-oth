"""A </think> or <tool_call> the model quotes (spelled out in text) must not act as the real token.

Runs token ids through the detokenizer, the reply wire format and both generation paths."""
from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from types import SimpleNamespace

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PY = os.path.join(_ROOT, "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from freetoken.core import SamplingParams  # noqa: E402
from freetoken.message import BaseFrontendMsg, DetokenizeMsg, UserReply  # noqa: E402
from freetoken.server.generation import (  # noqa: E402
    ContentDelta,
    GenDone,
    GenSpec,
    GenUsage,
    ReasoningDelta,
    ToolCallsDelta,
    _generate_events_impl,
    _generate_full_impl,
)
from freetoken.server.reasoning_parser import TAG_MARK  # noqa: E402
from freetoken.server.think_budget import CLOSE_LINE  # noqa: E402
from freetoken.tokenizer.detokenize import DetokenizeManager  # noqa: E402

THINK, OPEN, CLOSE, EOS = 300, 301, 302, 303
SPECIAL = {THINK: "</think>", OPEN: "<tool_call>", CLOSE: "</tool_call>", EOS: ""}
TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {
    "type": "object", "properties": {"text": {"type": "string"}}}}}]


class ByteTokenizer:
    """One token per UTF-8 byte, plus the control tags as single tokens."""

    eos_token_id = EOS

    def encode(self, text, add_special_tokens=False):
        ids = [i for i, tag in SPECIAL.items() if tag and tag == text]
        return ids or list(text.encode())

    def decode(self, ids):
        out, run = "", bytearray()
        for i in [*ids, None]:
            if i is None or i in SPECIAL:
                out += run.decode("utf-8", "replace")
                run.clear()
                out += SPECIAL.get(i, "")
            else:
                run.append(i)
        return out

    def batch_decode(self, batch):
        return [self.decode(ids) for ids in batch]


def ids(*parts) -> list[int]:
    """Text is spelled out byte by byte; an int is a real token."""
    return [i for p in parts for i in ([p] if isinstance(p, int) else p.encode())]


def fn(text: str) -> str:
    return f"\n<function=write>\n<parameter=text>\n{text}\n</parameter>\n</function>\n"


def call(text: str) -> tuple:
    return (OPEN, fn(text), CLOSE)


def spelled(text: str) -> str:
    return f"<tool_call>{fn(text)}</tool_call>"


def replies(tokens, seed=0, finish="stop", stop_strs=None, matched_stop=None, tokenizer=None) -> list[UserReply]:
    rng, det, out = random.Random(seed), DetokenizeManager(tokenizer or ByteTokenizer()), []
    tokens = tokens + ([EOS] if finish == "stop" and not matched_stop else [])
    while tokens:
        n = rng.randint(1, 4)
        chunk, tokens = tokens[:n], tokens[n:]
        msg = DetokenizeMsg(
            uid=42, next_tokens=chunk, finished=not tokens, finish_reason=None if tokens else finish,
            matched_stop=None if tokens else matched_stop, stop_strs=stop_strs,
        )
        ((text, offsets),) = det.detokenize([msg])
        reply = UserReply(
            uid=42, incremental_output=text, finished=msg.finished, completion_tokens_delta=len(chunk),
            finish_reason=msg.finish_reason, matched_stop=msg.matched_stop, control_offsets=offsets,
        )
        out.append(BaseFrontendMsg.decoder(BaseFrontendMsg.encoder(reply)))
    return out


class FakeState:
    def __init__(self, scripts, tool_call_parser="qwen4") -> None:
        self.config = SimpleNamespace(
            mm=SimpleNamespace(text_model_only=False, disabled_encoders=frozenset()),
            model_path="/m", served_model_name="unit-model",
            tool_call_parser=tool_call_parser, reasoning_parser="qwen4",
        )
        self.scripts = scripts

    def new_user(self) -> int:
        return 43

    async def send_one(self, msg) -> None:
        pass

    async def abort_user(self, uid: int) -> None:
        pass

    def frontend_tokenizer(self):
        return SimpleNamespace(render_prompt=lambda msg: "<think>\n")

    async def wait_for_ack(self, uid: int):
        for reply in self.scripts[uid]:
            yield reply


def _spec(tools=True) -> GenSpec:
    return GenSpec(
        messages=[{"role": "user", "content": "hi"}], sampling_params=SamplingParams(max_tokens=1000),
        parser_tools=TOOLS if tools else None,
    )


def stream(acks, tools=True, more=None):
    async def run():
        st = FakeState({42: acks, 43: more or []})
        return [ev async for ev in _generate_events_impl(42, _spec(tools), st, GenUsage())]

    events = asyncio.run(run())
    calls = [c for e in events if isinstance(e, ToolCallsDelta) for c in e.calls]
    return (
        "".join(e.text for e in events if isinstance(e, ReasoningDelta)).strip(),  # as the full reply does
        "".join(e.text for e in events if isinstance(e, ContentDelta)),
        [(c.name, json.loads(c.parameters)["text"]) for c in calls],
        next(e for e in events if isinstance(e, GenDone)).finish_reason,
    )


def full(acks, tools=True):
    r = asyncio.run(_generate_full_impl(42, _spec(tools), FakeState({42: acks})))
    return r.reasoning, r.content, [(c.name, json.loads(c.parameters)["text"]) for c in r.tool_calls], r.finish_reason


QUOTE = "it cuts at `</think>` or `<tool_call>` here. "

CASES = {
    "quoted in thinking": (
        ids(QUOTE, "so step 2.\n", THINK, "\n\nDone."),
        (QUOTE + "so step 2.\n", "\n\nDone.", [], "stop"),
    ),
    "quoted at the start of a line in thinking": (
        ids("The tag:\n</think>\nmore thought\n", THINK, "\n\nDone."),
        ("The tag:\n</think>\nmore thought\n", "\n\nDone.", [], "stop"),
    ),
    "quoted in the answer": (
        ids("ok\n", THINK, "\n\n", QUOTE, "That's all."),
        ("ok\n", "\n\n" + QUOTE + "That's all.", [], "stop"),
    ),
    "quoted everywhere, then a real call": (
        ids(QUOTE, THINK, "\n\n", QUOTE, "\n", *call("a <tool_call> and a </think>\nb")),
        (QUOTE, "\n\n" + QUOTE + "\n", [("write", "a <tool_call> and a </think>\nb")], "tool_calls"),
    ),
    "two real calls": (
        ids("x", THINK, "\n\n", *call("one"), "\n", *call("two")),
        ("x", "\n\n", [("write", "one"), ("write", "two")], "tool_calls"),
    ),
    "split characters next to the tags": (
        ids("caf\u00e9 \U0001f600", THINK, "\U0001f600\u00e9 ", *call("\u00e9\U0001f600")),
        ("caf\u00e9 \U0001f600", "\U0001f600\u00e9 ", [("write", "\u00e9\U0001f600")], "tool_calls"),
    ),
    # The model meant it, but wrote the tag out: taken at the end of the reply, when no real tag came.
    "spelled-out call as the last thing": (
        ids("x", THINK, "\n\nWriting.\n", spelled("one")),
        ("x", None, [("write", "one")], "tool_calls"),
    ),
    "spelled-out call with text after it": (
        ids("x", THINK, "\n\nFormat:\n", spelled("one"), "\nUse that."),
        ("x", "\n\nFormat:\n" + spelled("one") + "\nUse that.", [], "stop"),
    ),
    "spelled-out call to an unknown tool": (
        ids("x", THINK, "\n\n", spelled("one").replace("=write", "=nope")),
        ("x", "\n\n" + spelled("one").replace("=write", "=nope"), [], "stop"),
    ),
}


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("name", CASES)
def test_only_real_tags_act(name, seed):
    tokens, (reasoning, content, calls, finish) = CASES[name]
    for got in (stream(replies(tokens, seed)), full(replies(tokens, seed))):
        assert got[0] == reasoning.strip()
        if content is not None:  # the stream has already sent a spelled-out call as text
            assert got[1] == content
        assert got[2:] == (calls, finish)
        assert TAG_MARK not in got[0] + got[1]


@pytest.mark.parametrize("seed", range(25))
def test_spelled_out_think_end_is_taken_at_the_end(seed):
    tokens = ids("quote `</think>`\nplan\n</think>\n\nThe answer.")
    # streaming only knows at the end, so the answer was also shown as thinking
    assert stream(replies(tokens, seed)) == (
        "quote `</think>`\nplan\n</think>\n\nThe answer.", "\n\nThe answer.", [], "stop")
    assert full(replies(tokens, seed)) == ("quote `</think>`\nplan", "\n\nThe answer.", [], "stop")


@pytest.mark.parametrize("seed", range(25))
def test_real_call_after_a_spelled_out_think_end(seed):
    tokens = ids("plan\n</think>\n\n", *call("one"))
    for got in (stream(replies(tokens, seed)), full(replies(tokens, seed))):
        assert got[2:] == ([("write", "one")], "tool_calls")


@pytest.mark.parametrize("seed", range(25))
def test_cut_reply_does_not_guess(seed):
    tokens = ids("plan\n</think>\n\nThe ans")
    for got in (stream(replies(tokens, seed, finish="length")), full(replies(tokens, seed, finish="length"))):
        assert got == ("plan\n</think>\n\nThe ans", "", [], "length")


@pytest.mark.parametrize("seed", range(25))
def test_stop_string_holdback_keeps_the_offsets(seed):
    # "</" could start the stop string, so text before and in the tags is held back and sent late
    tokens = ids("a `</think>` b", THINK, "\n\nc `</think>` d</END>")
    acks = replies(tokens, seed, stop_strs=["</END>"], matched_stop="</END>")
    assert "".join(a.incremental_output for a in acks).endswith(" d")
    for got in (stream(acks), full(acks)):
        assert got == ("a `</think>` b", "\n\nc `</think>` d", [], "stop")


def test_offsets_point_at_the_real_tags():
    for seed in range(200):
        text, real = "", []
        for a in replies(ids("\u00e9</think>\U0001f600", THINK, "<tool_call>", OPEN, OPEN, "\u00e9", THINK), seed):
            real += [len(text) + p for p in a.control_offsets]
            text += a.incremental_output
        assert text == "\u00e9</think>\U0001f600</think><tool_call><tool_call><tool_call>\u00e9</think>"
        assert real == [10, 29, 40, 52]


def test_forced_close_still_closes(monkeypatch):
    monkeypatch.setenv("FREETOKEN_THINK_BUDGET_TOKENS", "3")
    monkeypatch.delenv("FREETOKEN_THINK_MAX_RECONSIDERS", raising=False)
    rest = replies(ids("Say `</think>`."))
    reasoning, content, _, _ = stream(replies(ids("one two three four five six")), more=rest)
    assert reasoning.endswith(CLOSE_LINE.strip())
    assert content == "\n\nSay `</think>`."


def test_mark_in_the_model_text_is_dropped():
    tokens = ids(f"a{TAG_MARK}</think>b", THINK, f"c{TAG_MARK}<tool_call>d")
    for got in (stream(replies(tokens)), full(replies(tokens))):
        assert got == ("a</think>b", "c<tool_call>d", [], "stop")


def test_vocabulary_without_the_tags_keeps_the_text_rule():
    class Plain(ByteTokenizer):
        def encode(self, text, add_special_tokens=False):
            return list(text.encode())

    acks = replies(ids("plan</think>answer"), tokenizer=Plain())
    assert {a.control_offsets for a in acks} == {None}
    for got in (stream(acks), full(acks)):
        assert got == ("plan", "answer", [], "stop")


def test_no_tools_leaves_calls_as_text():
    tokens = ids("x", THINK, "\n", *call("one"))
    for got in (stream(replies(tokens), tools=False), full(replies(tokens), tools=False)):
        assert got == ("x", "\n" + spelled("one"), [], "stop")
