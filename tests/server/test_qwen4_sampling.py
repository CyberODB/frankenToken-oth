"""Qwen4 GGUF: thinking-off requests take the model card's non-thinking sampling for fields the caller left unset."""

from freetoken.server.api_models import ChatCompletionRequest
from freetoken.server.openai_api import chat_request_to_genspec, non_thinking_sampling

MODEL = {
    "temperature": 1.0, "top_k": 20, "top_p": 0.95,
    "non_thinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
}


def _spec(**kw):
    req = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], **kw)
    return chat_request_to_genspec(req, MODEL).sampling_params


def test_thinking_on_keeps_the_gguf_defaults():
    sp = _spec()
    assert (sp.temperature, sp.top_p, sp.presence_penalty) == (1.0, 0.95, 0.0)


def test_thinking_off_takes_the_non_thinking_set():
    for kw in ({"chat_template_kwargs": {"enable_thinking": False}}, {"reasoning_effort": "off"},
               {"chat_template_kwargs": {"reasoning_effort": "none"}}):
        sp = _spec(**kw)
        assert (sp.temperature, sp.top_p, sp.top_k, sp.presence_penalty) == (0.7, 0.8, 20, 1.5), kw


def test_explicit_request_fields_win():
    sp = _spec(chat_template_kwargs={"enable_thinking": False}, temperature=0.2, presence_penalty=0.0)
    assert (sp.temperature, sp.presence_penalty, sp.top_p) == (0.2, 0.0, 0.8)


def test_models_without_a_non_thinking_set_are_untouched():
    plain = {"temperature": 0.6}
    assert non_thinking_sampling(plain, {"enable_thinking": False}) is plain
