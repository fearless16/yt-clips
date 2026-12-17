"""Local llama-swap route (ai.provider=local): no cloud key, no silent cloud failover."""

import json
from types import SimpleNamespace

import pytest

from utils.ai_client import AIClient


def _client(provider="local", model="qwen4-35b-a3b", fallbacks=()):
    ai = AIClient()
    ai._provider, ai._model, ai._fallbacks = provider, model, list(fallbacks)
    ai.local_thinking = True
    return ai


def _fake_openai(monkeypatch, content='{"ok": true}', finish="stop"):
    calls = []

    class Fake:
        def __init__(self, **kwargs):
            calls.append({"init": kwargs})
            self.chat = self.completions = self

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(
                finish_reason=finish, message=SimpleNamespace(content=content))])

    monkeypatch.setattr("utils.ai_client.OpenAI", Fake)
    return calls


def test_local_needs_no_key_and_never_fails_over_when_fallbacks_empty():
    ai = _client()
    ai.deepseek_api_key = "would-burn-credits"
    assert ai._get_failover_chain() == ["local"]
    assert ai._provider_enabled("local")
    assert not ai._provider_enabled("deepseek")


def test_configured_fallbacks_are_respected():
    ai = _client(fallbacks=["deepseek"])
    ai.deepseek_api_key = "k"
    assert ai._get_failover_chain() == ["local", "deepseek"]
    assert ai._provider_enabled("deepseek")


def test_strict_json_goes_to_llama_swap_with_thinking_for_high_effort(monkeypatch):
    calls = _fake_openai(monkeypatch)
    ai = _client()
    ai.local_thinking = False
    assert json.loads(ai.generate_json("p", reasoning_effort="high")) == {"ok": True}
    init, request = calls[0]["init"], calls[1]
    assert init["base_url"] == ai.local_base_url
    assert request["model"] == "qwen4-35b-a3b"
    assert request["response_format"] == {"type": "json_object"}
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20}
    assert "reasoning_effort" not in request  # DeepSeek-only parameter
    assert init["timeout"] >= ai.local_timeout


def test_local_thinking_budget_is_sent_only_when_thinking(monkeypatch):
    calls = _fake_openai(monkeypatch)
    ai = _client()
    ai.generate_json("p", reasoning_effort="high", thinking_budget=8192)
    assert calls[1]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True},
                                      "thinking_budget_tokens": 8192, "top_k": 20}
    calls.clear()
    ai.generate_json("p", thinking=False, thinking_budget=8192)
    assert calls[1]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}


# Qwen4 model card: thinking 1.0/0.95/20, no greedy (it loops and runs out of tokens);
# non-thinking 0.7/0.8/20. The card's presence_penalty 1.5 is left out: JSON repeats its keys.
@pytest.mark.parametrize("call, sent", [
    ({"reasoning_effort": "high"}, {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0}),
    ({"thinking": False}, {"temperature": 0.7, "top_p": 0.8}),
    ({"thinking": False, "temperature": 0}, {"temperature": 0, "top_p": 0.8}),  # verbatim fixes stay greedy
])
def test_local_json_sampling_follows_the_qwen4_card(monkeypatch, call, sent):
    calls = _fake_openai(monkeypatch)
    _client().generate_json("p", **call)
    request = calls[1]
    assert {key: request.get(key) for key in sent} == sent
    assert request["extra_body"]["top_k"] == 20
    assert ("presence_penalty" in request) == ("presence_penalty" in sent)


def test_text_generation_uses_local_only(monkeypatch):
    calls = _fake_openai(monkeypatch, content="hello")
    ai = _client()
    assert ai.generate_text("hi") == "hello"
    assert ai._last_provider == "local"
    assert calls[1]["model"] == "qwen4-35b-a3b"


def test_incomplete_local_json_is_an_error_not_a_partial_answer(monkeypatch):
    _fake_openai(monkeypatch, content='{"ok"', finish="length")
    with pytest.raises(ValueError, match="incomplete JSON"):
        _client().generate_json("p")


def test_caption_route_picks_local_endpoint_for_non_deepseek_models(monkeypatch):
    from automation import caption_hinglish
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"], seen["body"], seen["timeout"] = request.full_url, json.loads(request.data), timeout
        words = [{"id": 0, "roman": "aaj", "uncertain": False, "reason": ""}]
        raw = {"model": r"C:\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "choices": [{"finish_reason": "stop",
               "message": {"content": json.dumps({"words": words})}}]}
        return SimpleNamespace(read=lambda: json.dumps(raw).encode(),
                               __enter__=lambda s: s, __exit__=lambda *a: False)

    class Ctx:
        def __init__(self, r): self.r = r
        def __enter__(self): return self.r
        def __exit__(self, *a): return False

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(caption_hinglish.urllib.request, "urlopen", lambda req, timeout: Ctx(fake_urlopen(req, timeout)))
    converted, evidence = caption_hinglish.romanize_words_flash(
        [{"word": "आज", "start": 0, "end": .4}], model="qwen4-35b-a3b")
    assert seen["url"].startswith("http://127.0.0.1:8081/v1")
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking" not in seen["body"]
    assert evidence["provider"] == "local" and evidence["requested_model"] == "qwen4-35b-a3b"
    assert converted[0]["roman"] == "aaj"
