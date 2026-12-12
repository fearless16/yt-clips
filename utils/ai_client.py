import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, FIRST_COMPLETED, wait
from pathlib import Path
from typing import Dict, List, Optional, Callable

import requests
from dotenv import load_dotenv
from openai import OpenAI

from utils.config import load_config
from utils.logger import get_logger

load_dotenv()

_cfg = load_config()
log = get_logger("ai_client", _cfg.get("logging", {}).get("log_file", "logs/pipeline.log"), _cfg.get("logging", {}).get("level", "INFO"))


# --- Error classification ---

class ErrorCategory:
    RATE_LIMIT = "rate_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    MODEL_NOT_FOUND = "model_not_found"
    TIMEOUT = "timeout"
    SERVER_ERROR = "server_error"
    AUTH_FAILURE = "auth_failure"
    UNKNOWN = "unknown"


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

    # Per-provider rate limit overrides. Groq has strict TPM limits.
    PROVIDER_RATE_LIMITS = {
        "opencode": {"capacity": 30.0, "refill_per_sec": 0.5},
        "openrouter": {"capacity": 10.0, "refill_per_sec": 0.15},  # free tier, conservative
        "nvidia": {"capacity": 30.0, "refill_per_sec": 0.5},
        "groq": {"capacity": 10.0, "refill_per_sec": 0.15},  # ~6K TPM limit
        "deepseek": {"capacity": 30.0, "refill_per_sec": 0.5},
        "local": {"capacity": 1000.0, "refill_per_sec": 100.0},  # own hardware, serialised by llama-swap
    }

    # Per-model timeouts (seconds) for non-blocking race.
    # qwen3.7-max is slow (~20-120s); others return in 1-10s.
    MODEL_TIMEOUTS = {
        "qwen3.7-max": 180.0,
    }

    def __init__(self):
        self.nvidia_api_key = os.getenv("NVIDIA_API_KEY")
        self.nvidia_base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
        self.opencode_api_key = os.getenv("OPENCODE_ZEN_API_KEY") or os.getenv("OPENCODE_API_KEY")
        self.opencode_base_url = os.getenv("OPENCODE_ZEN_BASE_URL", "https://opencode.ai/zen/go/v1")
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.groq_base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        self.deepseek_base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        self.ollama_url = "http://localhost:11434/api/generate"
        ai_cfg = _cfg.get("ai", {})
        self.local_base_url = os.getenv("LOCAL_LLM_BASE_URL", ai_cfg.get("local_base_url", "http://127.0.0.1:8081/v1"))
        self.local_api_key = os.getenv("LOCAL_LLM_API_KEY", "local")  # llama-swap ignores it
        self.local_model = ai_cfg.get("local_model", "qwen4-35b-a3b")
        self.local_thinking = bool(ai_cfg.get("local_thinking", True))
        self.local_timeout = float(ai_cfg.get("local_timeout_seconds", 600))
        fallbacks = ai_cfg.get("fallback_providers")
        self._fallbacks = list(self.DEFAULT_FAILOVER if fallbacks is None else fallbacks)
        self._provider = ai_cfg.get("provider", "opencode")
        self._model = ai_cfg.get("model", "mimo-v2.5-pro")
        self._last_provider = None
        self._last_model = None
        self._reasoning_effort: Optional[str] = None  # "low" | "medium" | "high" | None

    @staticmethod
    def _bucket_key(provider: str, model: Optional[str] = None) -> str:
        return f"{provider}:{model}" if model else provider

    @classmethod
    def _rate_limit_cfg(cls, provider: str = None) -> tuple:
        """Get rate limit config for a provider. Uses per-provider overrides if available."""
        if provider and provider in cls.PROVIDER_RATE_LIMITS:
            rl = cls.PROVIDER_RATE_LIMITS[provider]
            return float(rl.get("capacity", 30.0)), float(rl.get("refill_per_sec", 0.5))
        rl = _cfg.get("ai", {}).get("rate_limit", {})
        capacity = float(rl.get("capacity", 30.0))
        refill = float(rl.get("refill_per_sec", 0.5))
        return capacity, refill

    @classmethod
    def _check_and_consume_token(cls, provider: str, model: Optional[str] = None) -> bool:
        key = cls._bucket_key(provider, model)
        capacity, refill_rate = cls._rate_limit_cfg(provider)
        with cls._shared_lock:
            now = time.time()
            cooldown = cls._provider_cooldown_until.get(provider, 0.0)
            if cooldown > now:
                log.debug("Token gate: provider %s in cooldown for %.1fs", provider, cooldown - now)
                return False
            bucket = cls._provider_token_buckets.get(key)
            if bucket is None:
                bucket = {"capacity": capacity, "tokens": capacity, "last_update": now, "refill_rate": refill_rate}
                cls._provider_token_buckets[key] = bucket
            elapsed = now - bucket["last_update"]
            bucket["tokens"] = min(bucket["capacity"], bucket["tokens"] + elapsed * bucket["refill_rate"])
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
    def _record_failure(cls, provider: str):
        with cls._shared_lock:
            cls._provider_failures[provider] = cls._provider_failures.get(provider, 0) + 1
            ai_cfg = _cfg.get("ai", {})
            max_fails = int(ai_cfg.get("circuit_breaker_max_failures", 10))
            cb_cooldown = float(ai_cfg.get("circuit_breaker_cooldown_seconds", 600))
            if cls._provider_failures[provider] >= max_fails:
                cls._provider_cooldown_until[provider] = time.time() + cb_cooldown
                log.warning("Provider %s hit circuit breaker (%d failures)! Cooldown for %.0fs.",
                            provider, max_fails, cb_cooldown)

    @classmethod
    def _is_rate_limited(cls, exc: Exception) -> bool:
        return classify_error(exc) == ErrorCategory.RATE_LIMIT

    @staticmethod
    def _retry_after_seconds(exc: Exception):
        return _extract_retry_after(exc)

    @classmethod
    def _cooldown_seconds(cls, category: str) -> float:
        ai_cfg = _cfg.get("ai", {})
        cooldowns = ai_cfg.get("cooldown_seconds", {})
        return float(cooldowns.get(category, 0))

    @classmethod
    def _note_provider_error(cls, provider: str, exc: Exception, default_cooldown: float = 30.0):
        cat = classify_error(exc)
        cd = cls._cooldown_seconds(cat)
        if cat == ErrorCategory.AUTH_FAILURE:
            wait = cd or 3600
            with cls._shared_lock:
                cls._provider_cooldown_until[provider] = time.time() + wait
            log.error("Provider %s auth failure - marking unavailable for %.0fs", provider, wait)
            cls._record_failure(provider)
        elif cat == ErrorCategory.QUOTA_EXHAUSTED:
            wait = cd or 3600
            with cls._shared_lock:
                cls._provider_cooldown_until[provider] = time.time() + wait
            log.warning("Provider %s quota exhausted - cooldown %.0fs", provider, wait)
            cls._record_failure(provider)
        elif cat == ErrorCategory.RATE_LIMIT:
            retry_after = _extract_retry_after(exc) or cd or default_cooldown
            # Exponential backoff: 2x each consecutive 429, capped at 5 min
            with cls._shared_lock:
                prev_cd = cls._provider_cooldown_until.get(provider, 0.0)
                prev_remaining = max(0, prev_cd - time.time())
                wait_s = max(retry_after, min(prev_remaining * 2, 300.0))
                cls._provider_cooldown_until[provider] = time.time() + wait_s
            log.warning("Provider %s rate-limited (429) - cooling down %.0fs", provider, wait_s)
            # Rate limits do NOT count toward circuit breaker
        elif cat == ErrorCategory.MODEL_NOT_FOUND:
            wait = cd or 120
            with cls._shared_lock:
                cls._provider_cooldown_until[provider] = time.time() + wait
            log.warning("Provider %s model not found - cooldown %.0fs", provider, wait)
            cls._record_failure(provider)
        elif cat in (ErrorCategory.TIMEOUT, ErrorCategory.SERVER_ERROR):
            wait = cd or 30
            with cls._shared_lock:
                cls._provider_cooldown_until[provider] = time.time() + wait
            log.warning("Provider %s transient error (%s) - cooldown %.0fs", provider, cat, wait)
            cls._record_failure(provider)

    @classmethod
    def _in_cooldown(cls, provider: str) -> bool:
        with cls._shared_lock:
            return cls._provider_cooldown_until.get(provider, 0.0) > time.time()

    def _get_failover_chain(self, start_provider: str) -> List[str]:
        fallbacks = getattr(self, "_fallbacks", self.DEFAULT_FAILOVER)
        chain = [p for p in fallbacks if p != start_provider]
        return [start_provider] + chain

    def _provider_enabled(self, provider: str) -> bool:
        """Configured route or a configured fallback, and its credential exists."""
        if provider != getattr(self, "_provider", None) and                 provider not in getattr(self, "_fallbacks", self.DEFAULT_FAILOVER):
            return False
        keys = {"opencode": "opencode_api_key", "nvidia": "nvidia_api_key",
                "groq": "groq_api_key", "deepseek": "deepseek_api_key"}
        if provider in ("local", "openrouter"):
            return True
        return bool(getattr(self, keys.get(provider, ""), None))

    def _select_model_for_provider(self, provider: str, prefer_model: Optional[str] = None) -> str:
        models = self.PROVIDER_MODELS.get(provider, [])
        if not models:
            return self._model
        if prefer_model and prefer_model in models:
            return prefer_model
        if self._model in models:
            return self._model
        import random as _random
        return _random.choice(models)

    def _call_provider(self, provider: str, prompt: str, system_instruction: Optional[str] = None,
                       prefer_model: Optional[str] = None, reasoning_effort: Optional[str] = None) -> str:
        old_provider = self._provider
        old_model = self._model
        old_reasoning = self._reasoning_effort
        chosen_model = self._select_model_for_provider(provider, prefer_model=prefer_model)
        self._provider = provider
        self._model = chosen_model
        if reasoning_effort:
            self._reasoning_effort = reasoning_effort
        log.debug("Routing call to %s/%s", provider, chosen_model)
        try:
            if provider == "opencode":
                return self.generate_opencode(prompt, system_instruction)
            elif provider == "openrouter":
                return self.generate_openrouter(prompt, system_instruction)
            elif provider == "nvidia":
                return self.generate_nvidia(prompt, system_instruction)
            elif provider == "groq":
                return self.generate_groq(prompt, system_instruction)
            elif provider == "deepseek":
                return self.generate_deepseek(prompt, system_instruction)
            elif provider == "local":
                return self.generate_local(prompt, system_instruction)
            else:
                raise ValueError(f"Unknown provider {provider}")
        finally:
            self._provider = old_provider
            self._model = old_model
            self._reasoning_effort = old_reasoning

    def _log_cost(self, provider: str, model: str, input_chars: int, output_chars: int):
        in_tokens = input_chars // 4
        out_tokens = output_chars // 4
        rates = {
            "opencode": {"in": 0.0, "out": 0.0},
            "openrouter": {"in": 0.0, "out": 0.0},
            "nvidia": {"in": 0.07, "out": 0.07},
            "ollama": {"in": 0.0, "out": 0.0},
            "local": {"in": 0.0, "out": 0.0},
        }
        rate = rates.get(provider, {"in": 0.50, "out": 0.50})
        cost = (in_tokens * rate["in"] + out_tokens * rate["out"]) / 1_000_000
        log.debug("LLM cost: %s/%s input=%d output=%d est=$%.6f",
                 provider, model, in_tokens, out_tokens, cost,
                 extra={"stage": "llm_cost", "metadata": {"provider": provider, "model": model, "cost": cost}})

    def generate_text(self, prompt: str, system_instruction: Optional[str] = None,
                      prefer_model: Optional[str] = None,
                      prefer_provider: Optional[str] = None) -> str:
        """Text generation with error-classified failover.

        Error handling policy (hardcoded):
        - 429: respect Retry-After, retry same provider
        - quota/billing: mark unavailable, next provider
        - model not found: next compatible model/provider
        - timeout/server: retry once then fallback
        - auth: fail fast, no retry
        """
        ai_cfg = _cfg.get("ai", {})
        base_delay = float(ai_cfg.get("retry_base_delay_seconds", 2.0))
        max_delay = float(ai_cfg.get("retry_max_delay_seconds", 30.0))

        chain = self._get_failover_chain(prefer_provider or self._provider)

        available_chain = [p for p in chain if self._provider_enabled(p)]

        errors = []
        retryable_seen = False
        fatal_seen = False
        for provider in available_chain:
            if not self._check_and_consume_token(provider):
                log.info("Skipping provider %s (rate-limited or circuit-breaker cooldown)", provider)
                continue

            try:
                res = self._call_provider(provider, prompt, system_instruction, prefer_model=prefer_model)
                if res:
                    self._record_success(provider)
                    self._log_cost(provider, self.get_used_model(), len(prompt) + len(system_instruction or ""), len(res))
                    log.info("LLM ok via %s/%s (primary round)", provider, self.get_used_model())
                    return res
            except Exception as e:
                cat = classify_error(e)
                retryable_seen = retryable_seen or cat in (ErrorCategory.RATE_LIMIT, ErrorCategory.TIMEOUT, ErrorCategory.SERVER_ERROR)
                if cat == ErrorCategory.AUTH_FAILURE:
                    fatal_seen = True
                    log.error("Auth failure on %s — will not retry this provider", provider)
                self._note_provider_error(provider, e)
                log.warning("Provider %s failed (%s): %s", provider, cat, e)
                errors.append(f"{provider} [{cat}]: {e}")

        # If only auth failures occurred, fail fast — no backoff, no retry round
        if fatal_seen and not retryable_seen:
            raise RuntimeError(f"Auth failures detected — stopping. Errors: {'; '.join(errors)}")

        # Backoff once before retry round, only if failures were transient
        if retryable_seen:
            delay = min(max_delay, base_delay)
            log.info("Transient LLM errors - backing off %.1fs before retry round", delay)
            time.sleep(delay)

        # Retry round: ignore token bucket but still respect provider cooldowns
        for provider in available_chain:
            try:
                if self._in_cooldown(provider):
                    log.info("Retry round: skipping %s (still in cooldown)", provider)
                    continue
                res = self._call_provider(provider, prompt, system_instruction, prefer_model=prefer_model)
                if res:
                    self._record_success(provider)
                    self._log_cost(provider, self.get_used_model(), len(prompt) + len(system_instruction or ""), len(res))
                    log.info("LLM ok via %s/%s (retry round)", provider, self.get_used_model())
                    return res
            except Exception as e:
                cat = classify_error(e)
                if cat == ErrorCategory.AUTH_FAILURE:
                    log.error("Auth failure on %s retry — skipping", provider)
                    continue
                self._note_provider_error(provider, e)
                log.warning("Provider %s failed on retry (%s): %s", provider, cat, e)
                errors.append(f"{provider} (retry) [{cat}]: {e}")

        # Local fallback
        try:
            log.info("All primary LLM providers failed, attempting Ollama...")
            res = self.generate_ollama(prompt, system_instruction)
            if res:
                return res
        except Exception as e:
            errors.append(f"ollama: {e}")

        raise RuntimeError(f"All LLM providers failed. Errors: {'; '.join(errors)}")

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
        routes = {
            "deepseek": (self.deepseek_api_key, self.deepseek_base_url),
            "opencode": (self.opencode_api_key, self.opencode_base_url),
            "openrouter": (os.getenv("OPENROUTER_API_KEY"), "https://openrouter.ai/api/v1"),
            "nvidia": (self.nvidia_api_key, self.nvidia_base_url),
            "groq": (self.groq_api_key, self.groq_base_url),
            "local": (self.local_api_key, self.local_base_url),
        }
        if provider not in routes:
            raise ValueError(f"Strict JSON is unsupported for configured provider {provider}")
        key, base_url = routes[provider]
        if not key:
            raise ValueError(f"{provider} API key required for strict JSON")
        if not self._check_and_consume_token(provider, model):
            raise RuntimeError(f"{provider}/{model} is rate-limited or in cooldown")
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        kwargs = {
            "model": model, "messages": messages,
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
            if schema is not None:
                kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "answer", "strict": True, "schema": schema}}
            if think and thinking_budget is not None and int(thinking_budget) > 0:
                kwargs["extra_body"]["thinking_budget_tokens"] = int(thinking_budget)
            caller_timeout = timeout
            timeout = max(timeout, self.local_timeout)
        else:
            caller_timeout = timeout
        self._last_provider, self._last_model = provider, model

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

    def _all_models(self, prefer_provider: Optional[str] = None,
                    prefer_model: Optional[str] = None) -> List[tuple]:
        import random as _random
        models = []
        for p, ms in self.PROVIDER_MODELS.items():
            if p == "opencode" and not self.opencode_api_key:
                continue
            if p == "nvidia" and not self.nvidia_api_key:
                continue
            if p == "groq" and not self.groq_api_key:
                continue
            for m in ms:
                models.append((p, m))
        _random.shuffle(models)
        if prefer_provider:
            preferred = [x for x in models if x[0] == prefer_provider]
            others = [x for x in models if x[0] != prefer_provider]
            models = preferred + others
        if prefer_model:
            exact = [x for x in models if x[1] == prefer_model]
            rest = [x for x in models if x[1] != prefer_model]
            models = exact + rest
        return models

    def generate_fastest_first(self, prompt: str, system_instruction: Optional[str] = None,
                               prefer_provider: Optional[str] = None,
                               prefer_model: Optional[str] = None) -> str:
        all_models = self._all_models(prefer_provider=prefer_provider, prefer_model=prefer_model)
        runnable = [(p, m) for p, m in all_models if self._check_and_consume_token(p, m)]
        if not runnable:
            log.info("Racer: no API-keyed providers available - falling back to Ollama")
            return self.generate_ollama(prompt, system_instruction)

        def make_call(p, m):
            thread_client = AIClient()
            thread_client._provider = p
            thread_client._model = m
            fn = getattr(thread_client, f"generate_{p}")
            return fn(prompt, system_instruction)

        log.info("Racer: racing %d models simultaneously: %s",
                 len(runnable), ", ".join(f"{p}/{m}" for p, m in runnable))

        default_timeout = float(_cfg.get("ai", {}).get("race_tier_timeout_seconds", 45.0))
        deadline = time.monotonic() + max(
            self.MODEL_TIMEOUTS.get(m, default_timeout) for _, m in runnable
        )

        with ThreadPoolExecutor(max_workers=len(runnable)) as exc:
            fut_map = {exc.submit(make_call, p, m): (p, m) for p, m in runnable}
            pending = set(fut_map)
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                if not done:
                    continue
                for fut in done:
                    p, m = fut_map[fut]
                    try:
                        text = fut.result()
                    except Exception as e:
                        self._note_provider_error(p, e)
                        log.warning("Racer %s/%s failed: %s", p, m, e)
                        continue
                    if text and text.strip() and "API key missing" not in text:
                        self._record_success(p)
                        self._last_provider = p
                        self._last_model = m
                        log.info("Racer winner: %s/%s", p, m)
                        for f in pending:
                            f.cancel()
                        return text.strip()
            for f in pending:
                f.cancel()

        log.warning("Racer: all available models failed or timed out")
        return ""

    # --- OPENCODE GO ---

    def generate_opencode(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """Generate via OpenCode Go (mimo-v2.5-pro primary, $0 with Go subscription)."""
        if not self.opencode_api_key:
            raise ValueError("OpenCode Zen API key missing")
        client = OpenAI(api_key=self.opencode_api_key, base_url=self.opencode_base_url)
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        self._last_provider = "opencode"
        self._last_model = self._model
        t0 = time.monotonic()
        
        # O1/O3 models and deepseek reasoning models support reasoning_effort
        kwargs = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 8192,
        }
        if self._reasoning_effort:
            kwargs["reasoning_effort"] = self._reasoning_effort
            # Reasoning models often require temperature=1 or do not support it
            if "o1" in self._model or "o3" in self._model:
                kwargs.pop("temperature", None)
            
        response = client.chat.completions.create(**kwargs)
        duration_ms = int((time.monotonic() - t0) * 1000)
        tokens = getattr(response.usage, "total_tokens", 0) if getattr(response, "usage", None) else 0
        log.info("LLM: opencode/%s (%dms, %d tokens)", self._model, duration_ms, tokens,
                 extra={"stage": "llm_generate", "duration_ms": duration_ms,
                        "metadata": {"provider": "opencode", "model": self._model, "tokens": tokens}})
        content = response.choices[0].message.content
        # Some reasoning models put output in reasoning_content only
        if not content and hasattr(response.choices[0].message, "reasoning_content"):
            reasoning = response.choices[0].message.reasoning_content
            if reasoning:
                content = reasoning
        if content is None:
            raise ValueError(f"OpenCode returned empty (finish_reason={response.choices[0].finish_reason})")
        return content.strip()

    # --- OpenRouter (free tier fallback) ---

    def generate_openrouter(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """Generate via OpenRouter (free tier models). Always available as last-resort fallback."""
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        self._last_provider = "openrouter"
        self._last_model = self._model
        t0 = time.monotonic()
        response = client.chat.completions.create(
            model=self._model, messages=messages, temperature=0.7, max_tokens=8192,
        )
        duration_ms = int((time.monotonic() - t0) * 1000)
        tokens = getattr(response.usage, "total_tokens", 0) if getattr(response, "usage", None) else 0
        log.info("LLM: openrouter/%s (%dms, %d tokens)", self._model, duration_ms, tokens,
                 extra={"stage": "llm_generate", "duration_ms": duration_ms,
                        "metadata": {"provider": "openrouter", "model": self._model, "tokens": tokens}})
        content = response.choices[0].message.content
        if content is None:
            raise ValueError(f"OpenRouter returned empty (finish_reason={response.choices[0].finish_reason})")
        return content.strip()

    # --- NVIDIA ---

    def generate_nvidia(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        if not self.nvidia_api_key:
            raise ValueError("NVIDIA API key missing")
        client = OpenAI(api_key=self.nvidia_api_key, base_url=self.nvidia_base_url)
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        self._last_provider = "nvidia"
        self._last_model = self._model
        t0 = time.monotonic()
        response = client.chat.completions.create(
            model=self._model, messages=messages, temperature=0.7, max_tokens=8192,
        )
        duration_ms = int((time.monotonic() - t0) * 1000)
        tokens = getattr(response.usage, "total_tokens", 0) if getattr(response, "usage", None) else 0
        log.info("LLM: nvidia/%s (%dms, %d tokens)", self._model, duration_ms, tokens,
                 extra={"stage": "llm_generate", "duration_ms": duration_ms,
                        "metadata": {"provider": "nvidia", "model": self._model, "tokens": tokens}})
        content = response.choices[0].message.content
        if content is None:
            raise ValueError(f"NVIDIA returned empty (finish_reason={response.choices[0].finish_reason})")
        return content.strip()

    # --- GROQ ---

    def generate_groq(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """Generate via Groq (fast inference, strict TPM limits).

        Groq has ~6K TPM on free tier. Rate limit is handled by the
        per-provider token bucket (capacity=10, refill=0.15/s).
        """
        if not self.groq_api_key:
            raise ValueError("Groq API key missing")
        client = OpenAI(api_key=self.groq_api_key, base_url=self.groq_base_url)
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        self._last_provider = "groq"
        self._last_model = self._model
        t0 = time.monotonic()
        response = client.chat.completions.create(
            model=self._model, messages=messages, temperature=0.7, max_tokens=4096,
        )
        duration_ms = int((time.monotonic() - t0) * 1000)
        tokens = getattr(response.usage, "total_tokens", 0) if getattr(response, "usage", None) else 0
        log.info("LLM: groq/%s (%dms, %d tokens)", self._model, duration_ms, tokens,
                 extra={"stage": "llm_generate", "duration_ms": duration_ms,
                        "metadata": {"provider": "groq", "model": self._model, "tokens": tokens}})
        content = response.choices[0].message.content
        if content is None:
            raise ValueError(f"Groq returned empty (finish_reason={response.choices[0].finish_reason})")
        return content.strip()

    # --- DeepSeek ---

    def generate_deepseek(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        if not self.deepseek_api_key:
            raise ValueError("DeepSeek API key missing")
        client = OpenAI(api_key=self.deepseek_api_key, base_url=self.deepseek_base_url)
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        self._last_provider = "deepseek"
        self._last_model = self._model
        api_model = self._model
        t0 = time.monotonic()
        response = client.chat.completions.create(
            model=api_model, messages=messages, temperature=0.7, max_tokens=8192,
        )
        duration_ms = int((time.monotonic() - t0) * 1000)
        tokens = getattr(response.usage, "total_tokens", 0) if getattr(response, "usage", None) else 0
        log.info("LLM: deepseek/%s (%dms, %d tokens)", self._model, duration_ms, tokens,
                 extra={"stage": "llm_generate", "duration_ms": duration_ms,
                        "metadata": {"provider": "deepseek", "model": self._model, "tokens": tokens}})
        content = response.choices[0].message.content
        if content is None:
            raise ValueError(f"DeepSeek returned empty (finish_reason={response.choices[0].finish_reason})")
        return content.strip()

    # --- Local (llama-swap / llama.cpp) ---

    def generate_local(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        client = OpenAI(api_key=self.local_api_key, base_url=self.local_base_url,
                        timeout=self.local_timeout, max_retries=0)
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        model = self._model if self._model in self.PROVIDER_MODELS["local"] else self.local_model
        self._last_provider, self._last_model = "local", model
        t0 = time.monotonic()
        response = client.chat.completions.create(
            model=model, messages=messages, temperature=0.7, max_tokens=8192,
            extra_body={"chat_template_kwargs": {"enable_thinking": self.local_thinking}},
        )
        duration_ms = int((time.monotonic() - t0) * 1000)
        tokens = getattr(response.usage, "total_tokens", 0) if getattr(response, "usage", None) else 0
        log.info("LLM: local/%s (%dms, %d tokens)", model, duration_ms, tokens,
                 extra={"stage": "llm_generate", "duration_ms": duration_ms,
                        "metadata": {"provider": "local", "model": model, "tokens": tokens}})
        content = response.choices[0].message.content
        if not content:
            raise ValueError(f"Local model returned empty (finish_reason={response.choices[0].finish_reason})")
        return content.strip()

    def get_used_provider(self) -> str:
        return self._last_provider or self._provider

    def get_used_model(self) -> str:
        return self._last_model or self._model

    def get_available_providers(self) -> Dict:
        available = {}
        if self.opencode_api_key:
            available["opencode"] = self.PROVIDER_MODELS["opencode"]
        available["openrouter"] = self.PROVIDER_MODELS["openrouter"]  # always available
        if self.nvidia_api_key:
            available["nvidia"] = self.PROVIDER_MODELS["nvidia"]
        if self.groq_api_key:
            available["groq"] = self.PROVIDER_MODELS["groq"]
        if self.deepseek_api_key:
            available["deepseek"] = self.PROVIDER_MODELS["deepseek"]
        if self._provider_enabled("local"):
            available["local"] = self.PROVIDER_MODELS["local"]
        return available

    # --- SEO-SPECIFIC (restricted to OpenCode Go) ---

    # Models trusted for SEO, in priority order.
    # nvidia/groq produce generic low-quality SEO — NEVER used.
    # qwen3.7-max excluded: returns 401 "not supported for format oa-compat"
    SEO_PREFERRED_MODELS = [
        ("deepseek", "deepseek-v4-pro"),
        ("opencode", "mimo-v2.5-pro"),
        ("opencode", "deepseek-v4-pro"),
    ]

    def generate_seo_text(self, prompt: str, system_instruction: Optional[str] = None, reasoning_effort: Optional[str] = None) -> str:
        """Generate text for SEO using ONLY OpenCode Go models.

        Priority: qwen3.7-max → mimo-v2.5-pro → deepseek-v4-pro.
        Never falls back to nvidia, groq, or ollama — bad SEO is worse
        than retrying later.

        Raises:
            RuntimeError: If all OpenCode Go models fail.
        """
        preferred = list(self.SEO_PREFERRED_MODELS)
        if getattr(self, "_provider", None) == "local":
            preferred.insert(0, ("local", self._model))
        available = [(provider, model) for provider, model in preferred
                     if provider in ("local", "deepseek", "opencode") and self._provider_enabled(provider)]
        if not available:
            raise RuntimeError("No SEO route: ai.provider=local or a DeepSeek/OpenCode API key required")
        call_options = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}

        errors = []
        for provider, model in available:
            if self._in_cooldown(provider):
                log.info("SEO: skipping %s/%s (cooldown)", provider, model)
                continue
            if not self._check_and_consume_token(provider, model):
                log.info("SEO: skipping %s/%s (rate-limited)", provider, model)
                continue
            try:
                res = self._call_provider(provider, prompt, system_instruction,
                                          prefer_model=model, **call_options)
                if res and res.strip():
                    self._record_success(provider)
                    self._last_provider = provider
                    self._last_model = model
                    self._log_cost(provider, model,
                                   len(prompt) + len(system_instruction or ""),
                                   len(res))
                    log.info("SEO LLM ok via %s/%s", provider, model)
                    return res.strip()
            except Exception as e:
                self._note_provider_error(provider, e)
                log.warning("SEO: %s/%s failed: %s", provider, model, e)
                errors.append(f"{provider}/{model}: {e}")

        # Retry round (ignore token bucket, respect cooldowns)
        for provider, model in available:
            if self._in_cooldown(provider):
                continue
            try:
                log.info("SEO Retry: %s/%s", provider, model)
                res = self._call_provider(provider, prompt, system_instruction,
                                          prefer_model=model, **call_options)
                if res and res.strip():
                    self._record_success(provider)
                    self._last_provider = provider
                    self._last_model = model
                    log.info("SEO LLM ok via %s/%s (retry)", provider, model)
                    return res.strip()
            except Exception as e:
                self._note_provider_error(provider, e)
                errors.append(f"{provider}/{model} (retry): {e}")

        raise RuntimeError(
            f"SEO generation failed — all models exhausted. "
            f"Errors: {'; '.join(errors)}"
        )

    def generate_image(self, prompt: str, output_path: str) -> bool:
        return False

    # --- OLLAMA ---

    def generate_ollama(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        full_prompt = prompt
        if system_instruction:
            full_prompt = f"System: {system_instruction}\n\nUser: {prompt}"
        payload = {"model": "llama3.2", "prompt": full_prompt, "stream": False}
        try:
            response = requests.post(self.ollama_url, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "").strip()
        except requests.ConnectionError:
            raise ConnectionError("Ollama connection refused")
        except requests.Timeout:
            raise TimeoutError("Ollama request timed out (>120s)")
        except requests.HTTPError as e:
            raise RuntimeError(f"Ollama HTTP error: {e}")
        except Exception as e:
            raise RuntimeError(f"Ollama error: {e}")

    # --- PARALLEL TEST ---

    def compare_models(self, prompt: str, system_instruction: Optional[str] = None) -> Dict:
        providers = {
            "nvidia": lambda: self.generate_nvidia(prompt, system_instruction),
            "ollama": lambda: self.generate_ollama(prompt, system_instruction),
        }
        results = {}
        with ThreadPoolExecutor(max_workers=len(providers)) as executor:
            futures = {executor.submit(fn): name for name, fn in providers.items()}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    output = future.result()
                    results[name] = {"success": True, "response": output}
                except Exception as e:
                    results[name] = {"success": False, "error": str(e)}
        return results


if __name__ == "__main__":
    ai = AIClient()
    prompt = "Explain black holes in simple words"
    results = ai.compare_models(prompt)
    for provider, data in results.items():
        print("\n" + "=" * 80)
        print(f"PROVIDER: {provider.upper()}")
        print("=" * 80)
        if data["success"]:
            print(data["response"])
        else:
            print("ERROR:", data["error"])
