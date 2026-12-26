"""Video input plumbing: chat content parts, the accept gate, fetch limits, order and token counting (no GPU, no checkpoint, no ffmpeg)."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace

import pytest

from freetoken.core import SamplingParams
from freetoken.mm import media
from freetoken.mm.media import collect_image_refs, collect_video_refs, fetch_video_bytes, video_reject_reason
from freetoken.server import generation
from freetoken.server.generation import GenerationError, render_messages
from freetoken.server.stats import derive_model_card

CLIP = base64.b64encode(b"fakeclip").decode()


def _config(served=("image", "video"), **overrides):
    mm = SimpleNamespace(text_model_only=overrides.pop("text_model_only", False), disabled_encoders=overrides.pop("disabled", frozenset()))
    fields = dict(
        model_path="/nonexistent", allowed_media_domains="", allowed_local_media_path="",
        served_model_name="unit-model", max_seq_len=8192, model_config=SimpleNamespace(), reasoning_parser="qwen4",
    )  # fmt: skip
    return SimpleNamespace(mm=mm, served_modalities=frozenset(served), **{**fields, **overrides})


def _video(url):
    return {"type": "video_url", "video_url": {"url": url}}


def test_video_url_part_becomes_a_template_video_part():
    msgs = render_messages([{"role": "user", "content": [
        _video("https://x/a.mp4"), {"type": "image_url", "image_url": {"url": "https://x/b.png"}}, {"type": "text", "text": "?"},
        {"type": "video_url", "video_url": "https://x/c.mp4"},
    ]}])  # fmt: skip
    assert [p["type"] for p in msgs[0]["content"]] == ["video", "image", "text", "video"]
    # each kind is collected on its own, in prompt order, and leaves the template-facing part behind
    assert [r["data"] for r in collect_image_refs(msgs)] == ["https://x/b.png"]
    assert [r["data"] for r in collect_video_refs(msgs)] == ["https://x/a.mp4", "https://x/c.mp4"]
    assert msgs[0]["content"][0] == {"type": "video"} and collect_video_refs(msgs) == []


def test_video_part_without_a_url_is_refused():
    with pytest.raises(ValueError, match="no url"):
        render_messages([{"role": "user", "content": [{"type": "video_url", "video_url": {}}]}])


def test_chat_request_model_keeps_the_video_url():
    from freetoken.server.api_models import MessageContent

    assert MessageContent(**_video("https://x/a.mp4")).model_dump(exclude_none=True)["video_url"] == {"url": "https://x/a.mp4"}


def test_video_gate_reasons():
    assert video_reject_reason(_config()) is None
    assert "text-model-only" in video_reject_reason(_config(served=(), text_model_only=True))
    assert "mm-disable" in video_reject_reason(_config(served=(), disabled=frozenset({"vision"})))
    # a server that takes images but no video says so
    assert "no video support" in video_reject_reason(_config(served=("image",)))
    with pytest.raises(GenerationError, match="no video support"):
        asyncio.run(generation._resolve_videos([{"kind": "b64", "data": CLIP}], SimpleNamespace(config=_config(served=("image",)))))


def test_model_card_lists_video():
    assert set(derive_model_card(_config())["input_modalities"]) == {"text", "image", "video"}


def test_fetch_sources_and_size_limit(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fakeclip")
    refs = [{"kind": "b64", "data": CLIP}, {"kind": "url", "data": f"data:video/mp4;base64,{CLIP}"}, {"kind": "url", "data": clip.as_uri()}]
    config = _config(allowed_local_media_path=str(tmp_path))
    assert asyncio.run(fetch_video_bytes(refs, config)) == [b"fakeclip"] * 3

    monkeypatch.setattr(media, "_MAX_VIDEO_BYTES", 4)
    for ref in refs:
        with pytest.raises(ValueError, match="could not load video: .*exceeds 4 bytes"):
            asyncio.run(fetch_video_bytes([ref], config))


def test_fetch_keeps_the_image_gates(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"x")
    for url, reason in (
        ((tmp_path / "clip.mp4").as_uri(), "allowed-local-media-path"),
        ("https://evil.com/a.mp4", "allowed domains"),
        ("ftp://x/a.mp4", "unsupported video source"),
    ):
        with pytest.raises(ValueError, match=reason):
            asyncio.run(fetch_video_bytes([{"kind": "url", "data": url}], _config(allowed_media_domains="cdn.example.com")))


def test_a_long_download_stops_at_the_limit(monkeypatch):
    httpx = pytest.importorskip("httpx")
    sent = []

    async def body():
        for _ in range(100):
            sent.append(1)
            yield b"abcd"

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body()))
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))
    monkeypatch.setattr(media, "_MAX_VIDEO_BYTES", 10)
    with pytest.raises(ValueError, match="exceeds 10 bytes"):
        asyncio.run(fetch_video_bytes([{"kind": "url", "data": "https://x/a.mp4"}], _config()))
    assert len(sent) == 3


def _state(sent):
    from freetoken.tokenizer.renderers import select_renderer_class

    async def send_one(msg):
        sent.append(msg)

    return SimpleNamespace(renderer_class=select_renderer_class("qwen4"), new_user=lambda: 1, send_one=send_one, config=_config())


def _patch_fetch(monkeypatch):
    async def resolve(refs, state):
        return [ref["data"].encode() for ref in refs]

    monkeypatch.setattr(generation, "_resolve_images", resolve)
    monkeypatch.setattr(generation, "_resolve_videos", resolve)


def test_submit_generation_sends_videos_in_rendered_order(monkeypatch):
    # the renderer puts tool results in call order, so their media must follow, each kind on its own
    _patch_fetch(monkeypatch)

    def result(call_id, name):
        return {"role": "tool", "tool_call_id": call_id, "content": [
            {"type": "video", "freetoken_ref": {"kind": "url", "data": f"vid-{name}"}},
            {"type": "image", "freetoken_ref": {"kind": "url", "data": f"img-{name}"}}]}  # fmt: skip

    calls = [{"id": c, "type": "function", "function": {"name": "shot", "arguments": {}}} for c in ("a", "b")]
    spec = generation.GenSpec(
        messages=[{"role": "user", "content": "two clips"}, {"role": "assistant", "content": "", "tool_calls": calls}, result("b", "b"), result("a", "a")],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"reasoning_effort": "off"},
    )
    sent = []
    asyncio.run(generation.submit_generation(spec, _state(sent)))
    assert (sent[0].images, sent[0].videos) == ([b"img-a", b"img-b"], [b"vid-a", b"vid-b"])


def test_a_text_request_carries_no_videos(monkeypatch):
    _patch_fetch(monkeypatch)
    sent = []
    spec = generation.GenSpec(messages=[{"role": "user", "content": "hi"}], sampling_params=SamplingParams())
    asyncio.run(generation.submit_generation(spec, _state(sent)))
    assert sent[0].videos is None and sent[0].images is None


def test_token_counting_fetches_and_expands_videos(monkeypatch):
    # the count must come from the same tokenizer call as a real request, video bytes included
    import torch

    _patch_fetch(monkeypatch)
    seen = []

    def tokenize(msgs):
        seen.extend(msgs)
        return [SimpleNamespace(input_ids=torch.zeros(41))]

    state = _state([])
    state.frontend_tokenizer = lambda: SimpleNamespace(tokenize=tokenize)
    parts = [{"type": "video", "freetoken_ref": {"kind": "url", "data": "clip"}}, {"type": "text", "text": "?"}]
    assert asyncio.run(generation.count_prompt_tokens([{"role": "user", "content": parts}], None, {}, state)) == 41
    assert (seen[0].videos, seen[0].images) == ([b"clip"], None)


def test_videos_survive_the_wire():
    from freetoken.message import BaseTokenizerMsg, TokenizeMsg

    msg = TokenizeMsg(uid=3, text="x", sampling_params=SamplingParams(), videos=[b"\x00\xffclip", b""])
    out = BaseTokenizerMsg.decoder(BaseTokenizerMsg.encoder(msg))
    assert out.videos == [b"\x00\xffclip", b""] and out.images is None


def test_think_budget_skips_video_requests():
    assert generation._has_image_parts([{"role": "user", "content": [{"type": "video"}]}])
    assert not generation._has_image_parts([{"role": "user", "content": [{"type": "text", "text": "video"}]}])
