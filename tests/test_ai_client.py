import pytest
import time
from unittest.mock import patch, MagicMock
from utils.ai_client import AIClient, classify_error, ErrorCategory
from utils.config import load_config


@pytest.fixture(autouse=True)
def _isolated_providers(monkeypatch):
    # Provider policy tests must not inherit local credentials or shared cooldowns.
    for key in ("DEEPSEEK_API_KEY", "NVIDIA_API_KEY", "GROQ_API_KEY",
                "OPENCODE_ZEN_API_KEY", "OPENCODE_API_KEY"):
        monkeypatch.setenv(key, "")
    monkeypatch.setitem(load_config(), "ai", {
        "provider": "opencode", "model": "mimo-v2.5-pro",
        "retry_base_delay_seconds": 0, "retry_max_delay_seconds": 0,
    })
    monkeypatch.setattr("utils.ai_client.OpenAI", MagicMock(side_effect=AssertionError("Unexpected live SDK call")))
    reset_shared_state()
    yield
    reset_shared_state()


def reset_shared_state():
    with AIClient._shared_lock:
        AIClient._provider_failures.clear()
        AIClient._provider_cooldown_until.clear()
        AIClient._provider_token_buckets.clear()


# --- Error classification tests ---

def test_classify_error_auth_failure():
    exc = Exception("Invalid API key")
    exc.status_code = 401
    assert classify_error(exc) == ErrorCategory.AUTH_FAILURE

def test_classify_error_rate_limit():
    exc = Exception("rate limited")
    exc.status_code = 429
    assert classify_error(exc) == ErrorCategory.RATE_LIMIT

def test_classify_error_quota():
    exc = Exception("quota exceeded for this month")
    assert classify_error(exc) == ErrorCategory.QUOTA_EXHAUSTED

def test_classify_error_model_not_found():
    exc = Exception("model not found")
    exc.status_code = 404
    assert classify_error(exc) == ErrorCategory.MODEL_NOT_FOUND

def test_classify_error_timeout():
    exc = TimeoutError("connection timed out")
    assert classify_error(exc) == ErrorCategory.TIMEOUT

def test_classify_error_server_error():
    exc = Exception("internal server error")
    exc.status_code = 500
    assert classify_error(exc) == ErrorCategory.SERVER_ERROR

def test_auth_failure_stops_retry():
    reset_shared_state()
    ai = AIClient()
    ai.opencode_api_key = "mock_oc"
    ai.nvidia_api_key = None
    ai.groq_api_key = None

    auth_exc = Exception("Invalid API key")
    auth_exc.status_code = 401

    with patch.object(ai, "_complete", side_effect=auth_exc) as complete:
        with pytest.raises(RuntimeError, match="Auth failures detected"):
            ai.generate_text("test prompt")
    assert [call.args[0] for call in complete.call_args_list] == ["opencode"]  # no retry round

def test_quota_exhaustion_skips_provider():
    reset_shared_state()
    ai = AIClient()
    ai.opencode_api_key = "mock_oc"
    ai.nvidia_api_key = "mock_nv"
    ai.groq_api_key = None
    ai._model = "qwen3.6-plus"

    def complete(provider, *_):
        if provider == "nvidia":
            return "NV OK"
        raise Exception("quota exceeded")

    with patch.object(ai, "_complete", side_effect=complete):
        assert ai.generate_text("test prompt") == "NV OK"
    assert AIClient._in_cooldown("opencode")


def test_failed_round_gets_one_retry_round():
    ai = AIClient()
    ai.opencode_api_key, ai._fallbacks = "k", []
    with patch.object(ai, "_complete", side_effect=[RuntimeError("boom"), "OK"]) as complete:
        assert ai.generate_text("p") == "OK"
    assert complete.call_count == 2


def test_complete_uses_the_route_and_a_known_model_of_a_fallback():
    ai = AIClient()
    ai.groq_api_key = "k"
    reply = MagicMock()
    reply.choices[0].message.content = " hi "
    with patch("utils.ai_client.OpenAI") as sdk:
        create = sdk.return_value.__enter__.return_value.chat.completions.create
        create.return_value = reply
        assert ai._complete("groq", "p", "s") == "hi"
    assert sdk.call_args.kwargs["base_url"] == ai.groq_base_url
    request = create.call_args.kwargs
    assert request["model"] in AIClient.PROVIDER_MODELS["groq"]
    assert request["max_tokens"] == 4096
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
    assert ai._last_provider == "groq"


# --- 429 / Retry-After + racer health integration ---

class _FakeResp:
    def __init__(self, status_code, retry_after=None):
        self.status_code = status_code
        self.headers = {}
        if retry_after is not None:
            self.headers["retry-after"] = str(retry_after)

class FakeRateLimitError(Exception):
    def __init__(self, retry_after=None):
        super().__init__("rate limited")
        self.status_code = 429
        self.response = _FakeResp(429, retry_after)

def test_classify_rate_limit_and_retry_after():
    e = FakeRateLimitError(retry_after=12)
    assert classify_error(e) == ErrorCategory.RATE_LIMIT

def test_429_sets_cooldown_from_retry_after():
    reset_shared_state()
    AIClient._note_provider_error("opencode", FakeRateLimitError(retry_after=120))
    assert AIClient._in_cooldown("opencode") is True
    cooled = AIClient._provider_cooldown_until["opencode"]
    assert cooled > time.time() + 100

def test_generic_error_does_not_cooldown():
    reset_shared_state()
    AIClient._note_provider_error("opencode", RuntimeError("boom"))
    assert AIClient._in_cooldown("opencode") is False


def test_token_bucket_is_per_model_not_per_provider():
    reset_shared_state()
    models = AIClient.PROVIDER_MODELS["opencode"]
    m0, m1 = models[0], models[1]
    with AIClient._shared_lock:
        AIClient._provider_token_buckets[f"opencode:{m0}"] = {
            "tokens": 0.0, "last_update": time.time(),
        }
    assert AIClient._check_and_consume_token("opencode", m0) is False
    assert AIClient._check_and_consume_token("opencode", m1) is True


def test_token_bucket_cooldown_is_per_provider():
    reset_shared_state()
    with AIClient._shared_lock:
        AIClient._provider_cooldown_until["opencode"] = time.time() + 300
    for m in AIClient.PROVIDER_MODELS["opencode"]:
        assert AIClient._check_and_consume_token("opencode", m) is False


# --- Racer plan tests ---

def test_opencode_is_primary_in_chain():
    reset_shared_state()
    ai = AIClient()
    assert ai._get_failover_chain()[0] == "opencode"
    ai._provider = "nvidia"
    assert "opencode" in ai._get_failover_chain()


def test_opencode_provider_models():
    assert "opencode" in AIClient.PROVIDER_MODELS
    assert "mimo-v2.5-pro" in AIClient.PROVIDER_MODELS["opencode"]
    assert "mimo-v2.5" in AIClient.PROVIDER_MODELS["opencode"]
    assert "minimax-m2.5" in AIClient.PROVIDER_MODELS["opencode"]
    assert "minimax-m3" in AIClient.PROVIDER_MODELS["opencode"]
    assert "qwen3.7-max" in AIClient.PROVIDER_MODELS["opencode"]
    assert "qwen3.7-plus" in AIClient.PROVIDER_MODELS["opencode"]


def test_nvidia_models():
    assert "nvidia/llama-3.3-nemotron-super-49b-v1" in AIClient.PROVIDER_MODELS["nvidia"]
    assert "meta/llama-3.3-70b-instruct" in AIClient.PROVIDER_MODELS["nvidia"]


# --- Credential-aware SEO routing (native DeepSeek and OpenCode) ---
