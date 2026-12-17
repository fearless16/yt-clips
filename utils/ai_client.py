import json
import logging
import os
import random
import threading
import time
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from utils.config import load_config
from utils.logger import get_logger

load_dotenv()

log = get_logger("ai_client")


# --- Error classification ---

class ErrorCategory:
    RATE_LIMIT = "rate_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    MODEL_NOT_FOUND = "model_not_found"
    TIMEOUT = "timeout"
    SERVER_ERROR = "server_error"
    AUTH_FAILURE = "auth_failure"
    UNKNOWN = "unknown"


# May work a moment later on the same provider.
_TRANSIENT = {ErrorCategory.RATE_LIMIT, ErrorCategory.TIMEOUT, ErrorCategory.SERVER_ERROR}

# Qwen4 model card sampling, keyed by thinking on/off. A caller's own temperature wins
# (verbatim fixes ask for 0). Thinking must not run greedy: the card warns it loops,
# and here it ran SEO out of tokens. The card's non-thinking presence_penalty 1.5 is
# left out: it punishes every repeated JSON key.
QWEN4_SAMPLING = {
    True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
}


class JSONResponseError(ValueError):
    """Bounded final-answer evidence, never the provider's private reasoning."""

    def __init__(self, message: str, content: str | None, finish_reason: str):
        super().__init__(message)
        self.response_text = content[:16000] if isinstance(content, str) else ""
        self.response_chars = len(content) if isinstance(content, str) else 0
        self.finish_reason = finish_reason


def _extract_status(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        val = getattr(resp, "status_code", None)
        if isinstance(val, int):
            return val
    return None


def _extract_retry_after(exc: Exception) -> Optional[float]:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if not headers:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        raw = None
    if not raw:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def classify_error(exc: Exception) -> str:
    status = _extract_status(exc)
    msg = str(exc).lower()
    name = type(exc).__name__.lower()

    if status in (401, 403) or ("invalid" in msg and "key" in msg) or "auth" in name:
        return ErrorCategory.AUTH_FAILURE
    if status == 429 or "ratelimit" in name or "429" in msg:
        return ErrorCategory.RATE_LIMIT
    if any(w in msg for w in ("quota", "billing", "payment", "insufficient", "exceeded")):
        return ErrorCategory.QUOTA_EXHAUSTED
    if status == 404 or ("model" in msg and ("not found" in msg or "not available" in msg)):
        return ErrorCategory.MODEL_NOT_FOUND
    if status == 504 or "timeout" in name or "timeout" in msg:
        return ErrorCategory.TIMEOUT
    if status is not None and 500 <= status < 600:
        return ErrorCategory.SERVER_ERROR
    if any(s in name for s in ("internalserver", "serviceunavailable", "connectionerror")):
        return ErrorCategory.SERVER_ERROR
    return ErrorCategory.UNKNOWN


class AIClient:
    """One OpenAI-compatible client for every route.

    ``generate_json`` is the strict route of the pipeline (configured provider only).
    ``generate_text`` is free text with the configured failover; Instagram uses it.
    """

    _shared_lock = threading.Lock()
    _provider_failures = {}
    _provider_cooldown_until = {}
    _provider_token_buckets = {}

    PROVIDER_MODELS = {
        "opencode": ["mimo-v2.5-pro", "mimo-v2.5",
                     "kimi-k2.5", "kimi-k2.6",
                     "glm-5", "glm-5.1",
                     "deepseek-v4-pro", "deepseek-v4-flash",
                     "minimax-m2.5", "minimax-m2.7", "minimax-m3",
                     "qwen3.7-max", "qwen3.7-plus", "qwen3.6-plus"],
        "openrouter": ["nvidia/nemotron-3-super-120b-a12b:free", "openrouter/free"],
        "nvidia": ["nvidia/llama-3.3-nemotron-super-49b-v1", "meta/llama-3.3-70b-instruct",
                   "nvidia/llama-3.3-nemotron-super-49b-v1.5"],
        "groq": ["llama-3.3-70b-versatile", "meta-llama/llama-4-scout-17b-16e-instruct"],
        "deepseek": ["deepseek-v4-pro", "deepseek-chat", "deepseek-reasoner"],
        # llama-swap on this machine (OpenAI-compatible); model ids = llama-swap names.
        "local": ["qwen4-35b-a3b", "qwen3.8-27b", "gemma-4-31b-it"],
    }

    # Default cloud failover order. `ai.fallback_providers` in config overrides it;
    # an empty list means "configured provider only" (e.g. local with no credits).
    DEFAULT_FAILOVER = ["deepseek", "opencode", "openrouter", "nvidia", "groq"]

    # Token bucket per provider: (burst size, refill per second).
    PROVIDER_RATE_LIMITS = {
        "opencode": (30.0, 0.5),
        "openrouter": (10.0, 0.15),  # free tier, conservative
        "nvidia": (30.0, 0.5),
        "groq": (10.0, 0.15),        # ~6K TPM limit
        "deepseek": (30.0, 0.5),
        "local": (1000.0, 100.0),    # own hardware, serialised by llama-swap
    }

    def __init__(self):
        self.nvidia_api_key = os.getenv("NVIDIA_API_KEY")
        self.nvidia_base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
        self.opencode_api_key = os.getenv("OPENCODE_ZEN_API_KEY") or os.getenv("OPENCODE_API_KEY")
        self.opencode_base_url = os.getenv("OPENCODE_ZEN_BASE_URL", "https://opencode.ai/zen/go/v1")
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        self.openrouter_base_url = "https://openrouter.ai/api/v1"
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.groq_base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        self.deepseek_base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        ai_cfg = load_config().get("ai", {})
        self.local_base_url = os.getenv("LOCAL_LLM_BASE_URL", ai_cfg.get("local_base_url", "http://127.0.0.1:8081/v1"))
        self.local_api_key = os.getenv("LOCAL_LLM_API_KEY", "local")  # llama-swap ignores it
        self.local_thinking = bool(ai_cfg.get("local_thinking", True))
        self.local_timeout = float(ai_cfg.get("local_timeout_seconds", 600))
        fallbacks = ai_cfg.get("fallback_providers")
        self._fallbacks = list(self.DEFAULT_FAILOVER if fallbacks is None else fallbacks)
        self._provider = ai_cfg.get("provider", "opencode")
        self._model = ai_cfg.get("model", "mimo-v2.5-pro")
        self._last_provider = self._last_model = None  # the route that answered last (SEO evidence)

    # --- Rate limit, cooldown, circuit breaker (shared by every client) ---

    @classmethod
    def _check_and_consume_token(cls, provider: str, model: Optional[str] = None) -> bool:
        key = f"{provider}:{model}" if model else provider
        capacity, refill_rate = cls.PROVIDER_RATE_LIMITS[provider]
        with cls._shared_lock:
            now = time.time()
            cooldown = cls._provider_cooldown_until.get(provider, 0.0)
            if cooldown > now:
                log.debug("Token gate: provider %s in cooldown for %.1fs", provider, cooldown - now)
                return False
            bucket = cls._provider_token_buckets.setdefault(key, {"tokens": capacity, "last_update": now})
            elapsed = now - bucket["last_update"]
            bucket["tokens"] = min(capacity, bucket["tokens"] + elapsed * refill_rate)
            bucket["last_update"] = now
            if bucket["tokens"] >= 1.0:
                bucket["tokens"] -= 1.0
                return True
            log.debug("Token gate: bucket %s exhausted (%.2f tokens)", key, bucket["tokens"])
            return False

    @classmethod
    def _record_success(cls, provider: str):
        with cls._shared_lock:
            cls._provider_failures[provider] = 0
            cls._provider_cooldown_until[provider] = 0.0

    @classmethod
    def _set_cooldown(cls, provider: str, seconds: float):
        with cls._shared_lock:
            cls._provider_cooldown_until[provider] = time.time() + seconds

    @classmethod
    def _record_failure(cls, provider: str):
        ai_cfg = load_config().get("ai", {})
        max_fails = int(ai_cfg.get("circuit_breaker_max_failures", 10))
        cb_cooldown = float(ai_cfg.get("circuit_breaker_cooldown_seconds", 600))
        with cls._shared_lock:
            cls._provider_failures[provider] = cls._provider_failures.get(provider, 0) + 1
            if cls._provider_failures[provider] < max_fails:
                return
            cls._provider_cooldown_until[provider] = time.time() + cb_cooldown
        log.warning("Provider %s hit circuit breaker (%d failures)! Cooldown for %.0fs.",
                    provider, max_fails, cb_cooldown)

    # Cooldown when `ai.cooldown_seconds` has none for the error.
    _DEFAULT_COOLDOWN = {
        ErrorCategory.AUTH_FAILURE: 3600, ErrorCategory.QUOTA_EXHAUSTED: 3600,
        ErrorCategory.MODEL_NOT_FOUND: 120, ErrorCategory.TIMEOUT: 30, ErrorCategory.SERVER_ERROR: 30,
        ErrorCategory.RATE_LIMIT: 30,
    }

    @classmethod
    def _note_provider_error(cls, provider: str, exc: Exception):
        category = classify_error(exc)
        if category == ErrorCategory.UNKNOWN:
            return
        configured = load_config().get("ai", {}).get("cooldown_seconds", {}).get(category, 0)
        seconds = float(configured) or cls._DEFAULT_COOLDOWN[category]
        if category == ErrorCategory.RATE_LIMIT:
            # Backoff: 2x the time left at each consecutive 429, capped at 5 min.
            # Rate limits do NOT count toward the circuit breaker.
            with cls._shared_lock:
                left = max(0.0, cls._provider_cooldown_until.get(provider, 0.0) - time.time())
            seconds = max(_extract_retry_after(exc) or seconds, min(left * 2, 300.0))
        cls._set_cooldown(provider, seconds)
        log.log(logging.ERROR if category == ErrorCategory.AUTH_FAILURE else logging.WARNING,
                "Provider %s: %s - cooldown %.0fs", provider, category, seconds)
        if category != ErrorCategory.RATE_LIMIT:
            cls._record_failure(provider)

    @classmethod
    def _in_cooldown(cls, provider: str) -> bool:
        with cls._shared_lock:
            return cls._provider_cooldown_until.get(provider, 0.0) > time.time()

    # --- Routing ---

    def _route(self, provider: str) -> tuple:
        """(API key, base URL) of a provider."""
        if provider not in self.PROVIDER_MODELS:
            raise ValueError(f"Unknown provider {provider}")
        return getattr(self, f"{provider}_api_key"), getattr(self, f"{provider}_base_url")

    def _provider_enabled(self, provider: str) -> bool:
        """In the failover chain, known, and with a credential."""
        return (provider in self._get_failover_chain() and provider in self.PROVIDER_MODELS
                and bool(self._route(provider)[0]))

    def _get_failover_chain(self) -> List[str]:
        return [self._provider] + [p for p in self._fallbacks if p != self._provider]

    def _model_for(self, provider: str) -> str:
        """The configured model on its own route; any known model of a fallback route."""
        models = self.PROVIDER_MODELS[provider]
        if provider == self._provider or self._model in models:
            return self._model
        return random.choice(models)

    @staticmethod
    def _messages(prompt: str, system_instruction: Optional[str]) -> List[dict]:
        system = [{"role": "system", "content": system_instruction}] if system_instruction else []
        return system + [{"role": "user", "content": prompt}]

    # --- Free text ---

    def _complete(self, provider: str, prompt: str, system_instruction: Optional[str] = None) -> str:
        """One text call on one provider."""
        key, base_url = self._route(provider)
        model = self._model_for(provider)
        self._last_provider, self._last_model = provider, model
        options, kwargs = {}, {}
        if provider == "local":
            options = {"timeout": self.local_timeout, "max_retries": 0}
            card = QWEN4_SAMPLING[bool(self.local_thinking)]
            kwargs = {"extra_body": {"chat_template_kwargs": {"enable_thinking": self.local_thinking},
                                     "top_k": card["top_k"]},
                      "temperature": card["temperature"], "top_p": card["top_p"]}
        else:
            kwargs = {"temperature": 0.7}
        start = time.monotonic()
        with OpenAI(api_key=key, base_url=base_url, **options) as client:
            response = client.chat.completions.create(
                model=model, messages=self._messages(prompt, system_instruction),
                max_tokens=4096 if provider == "groq" else 8192, **kwargs)
        duration_ms = int((time.monotonic() - start) * 1000)
        tokens = getattr(getattr(response, "usage", None), "total_tokens", 0)
        log.info("LLM: %s/%s (%dms, %d tokens)", provider, model, duration_ms, tokens,
                 extra={"stage": "llm_generate", "duration_ms": duration_ms,
                        "metadata": {"provider": provider, "model": model, "tokens": tokens}})
        choice = response.choices[0]
        text = choice.message.content
        if not text and provider == "opencode":  # some of its models answer only there
            text = getattr(choice.message, "reasoning_content", None)
        if not (text or "").strip():
            raise ValueError(f"{provider}/{model} returned empty (finish_reason={choice.finish_reason})")
        return text.strip()

    def generate_text(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """Text on the configured provider, then on the configured fallbacks.

        Two rounds. A provider that fails gets the cooldown of its error class, so the
        second round only meets the ones that may work now. Only auth failures: stop at once.
        """
        ai_cfg = load_config().get("ai", {})
        chain = [p for p in self._get_failover_chain() if self._provider_enabled(p)]
        errors, categories = [], set()
        for retry in (False, True):
            if retry:
                if ErrorCategory.AUTH_FAILURE in categories and not categories & _TRANSIENT:
                    raise RuntimeError(f"Auth failures detected — stopping. Errors: {'; '.join(errors)}")
                if categories & _TRANSIENT:
                    delay = min(float(ai_cfg.get("retry_max_delay_seconds", 30.0)),
                                float(ai_cfg.get("retry_base_delay_seconds", 2.0)))
                    log.info("Transient LLM errors - backing off %.1fs before retry round", delay)
                    time.sleep(delay)
            for provider in chain:
                # The retry round ignores the token bucket but still respects cooldowns.
                if self._in_cooldown(provider) if retry else not self._check_and_consume_token(provider):
                    log.info("Skipping provider %s (rate-limited or in cooldown)", provider)
                    continue
                try:
                    text = self._complete(provider, prompt, system_instruction)
                    self._record_success(provider)
                    return text
                except Exception as e:
                    category = classify_error(e)
                    categories.add(category)
                    self._note_provider_error(provider, e)
                    log.warning("Provider %s failed (%s): %s", provider, category, e)
                    errors.append(f"{provider} [{category}]: {e}")
        raise RuntimeError(f"All LLM providers failed. Errors: {'; '.join(errors)}")

    # --- Strict JSON ---

    def generate_json(self, prompt: str, system_instruction: Optional[str] = None, *,
                      reasoning_effort: Optional[str] = None, max_tokens: int = 16384,
                      timeout: float = 120, thinking: Optional[bool] = None,
                      temperature: Optional[float] = None,
                      thinking_budget: Optional[int] = None,
                      seed: Optional[int] = None,
                      schema: Optional[dict] = None) -> str:
        """Strict JSON on the configured route; no silent model/provider fallback.

        ``schema`` (a JSON schema) is enforced by the local server while it writes, so
        the answer cannot hold a key or a menu value the schema does not allow. Other
        providers get plain JSON mode; the caller validates either way.

        ``seed`` is sent only to the local route (llama.cpp accepts it; verified
        2026-12-12). Inside a ``utils.llm_gate.scope`` the call also waits its turn
        for the single LLM slot, its HTTP timeout is the gate budget and the answer
        is cached; outside a scope nothing changes.

        ``thinking_budget`` caps local thinking tokens (llama-server
        ``thinking_budget_tokens``); the server then ends the thinking and the
        model writes its answer. Other providers ignore it.

        The caller owns bounded retries and semantic/schema validation. Never
        substitute reasoning_content for an incomplete or empty final answer.
        """
        provider, model = self._provider, self._model
        key, base_url = self._route(provider)
        if not key:
            raise ValueError(f"{provider} API key required for strict JSON")
        if not self._check_and_consume_token(provider, model):
            raise RuntimeError(f"{provider}/{model} is rate-limited or in cooldown")
        self._last_provider, self._last_model = provider, model
        kwargs = {
            "model": model, "messages": self._messages(prompt, system_instruction),
            "response_format": {"type": "json_object"}, "max_tokens": max_tokens,
        }
        from utils import llm_gate
        gate_scope = llm_gate.active_scope()
        if gate_scope is not None:
            # A scope supplies sampling only where the caller gave none.
            temperature = gate_scope.temperature if temperature is None else temperature
            seed = gate_scope.seed if seed is None else seed
        if temperature is not None:  # e.g. 0 for deterministic corrections
            kwargs["temperature"] = temperature
        if seed is not None and provider == "local":
            kwargs["seed"] = int(seed)
        if provider == "deepseek":
            # V4 thinking defaults to high effort. Leave room for the final
            # decision instead of accepting a reasoning-budget-truncated reply.
            kwargs["reasoning_effort"] = reasoning_effort or "low"
            if reasoning_effort:
                kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        elif provider == "local":
            # Qwen-style templates: thinking stays in reasoning_content and
            # counts against max_tokens; JSON grammar applies to content only.
            # An explicit reasoning_effort always thinks; otherwise an explicit
            # thinking flag, then ai.local_thinking, decides.
            think = bool(reasoning_effort) or (self.local_thinking if thinking is None else thinking)
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": think}}
            card = QWEN4_SAMPLING[bool(think)]
            kwargs.setdefault("temperature", card["temperature"])
            kwargs["top_p"] = card["top_p"]
            kwargs["extra_body"]["top_k"] = card["top_k"]
            if "presence_penalty" in card:
                kwargs["presence_penalty"] = card["presence_penalty"]
            if schema is not None:
                kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "answer", "strict": True, "schema": schema}}
            if think and thinking_budget is not None and int(thinking_budget) > 0:
                kwargs["extra_body"]["thinking_budget_tokens"] = int(thinking_budget)
            caller_timeout = timeout
            timeout = max(timeout, self.local_timeout)
        else:
            caller_timeout = timeout

        def _send(request_timeout: float) -> str:
            start = time.monotonic()
            with OpenAI(api_key=key, base_url=base_url, timeout=request_timeout, max_retries=0) as client:
                response = client.chat.completions.create(**kwargs)
            choice = response.choices[0]
            content = choice.message.content
            log.info("LLM JSON: %s/%s finish_reason=%s chars=%d elapsed=%.1fs",
                     provider, model, choice.finish_reason,
                     len(content) if isinstance(content, str) else 0, time.monotonic() - start)
            if choice.finish_reason != "stop":
                raise JSONResponseError(f"{provider}/{model} incomplete JSON response (finish_reason={choice.finish_reason})",
                                        content, choice.finish_reason)
            if not isinstance(content, str) or not content.strip():
                raise JSONResponseError(f"{provider}/{model} returned blank final JSON", content, choice.finish_reason)
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                raise JSONResponseError(f"{provider}/{model} invalid final JSON: {exc}", content, choice.finish_reason) from exc
            if not isinstance(parsed, dict):
                raise ValueError("Strict JSON response must be an object")
            return content.strip()

        if gate_scope is None:
            return _send(timeout)
        # Gated: the budget starts at dequeue and is the HTTP timeout (no orphan request).
        params = {k: v for k, v in kwargs.items() if k not in ("messages", "model")}
        return gate_scope.call(model=model, system=system_instruction, prompt=prompt, params=params,
                               send=_send, default_budget_s=caller_timeout)
