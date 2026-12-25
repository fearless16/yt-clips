"""One process-wide gate for the local LLM's single request slot (spec point 5).

llama-swap serves Qwen4 with ``--parallel 1``: a second request only queues
inside the server, so wall-clock budgets that start at *submit* count queue
time, and a request abandoned by its caller keeps the slot busy for up to the
HTTP timeout. The gate fixes both for the callers that opt in:

- exactly one gated request is in flight (a priority ticket lock);
- the waiting requests are served by ``(priority, order)`` and then by arrival,
  never by thread timing: 0 editorial and captions (a render waits for them), 1 SEO,
  2 edit plan, 3 ranker; ties by ``(clip index, stage)``;
- a request's budget starts when it leaves the queue, and the HTTP timeout equals
  that budget, so no request outlives its budget (no orphan in the slot);
- responses are cached by a digest of (model, system, prompt, params, seed); only
  a finished, validated answer is cached, never a timeout or an error.

Callers opt in with :func:`scope` or :func:`stage_scope`; ``AIClient.generate_json``
reads the scope. A caller with its own HTTP code holds the slot with :func:`stage_slot`.
Every local call that can overlap the SEO threads must do one of these (edit plan,
captions); nothing changes for a caller that does neither.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

PRIORITY_CAPTIONS = 0
PRIORITY_SEO = 1
PRIORITY_EDIT_PLAN = 2
DEFAULTS = {"enabled": True, "seed": "derived", "temperature": None,
            "cache": True, "cache_dir": ".llm-cache"}


def settings(ai_cfg: Optional[dict]) -> dict:
    """Merge ``ai.llm_gate`` with the defaults. ``enabled: false`` keeps the old path."""
    raw = (ai_cfg or {}).get("llm_gate")
    merged = dict(DEFAULTS)
    if isinstance(raw, dict):
        merged.update(raw)
    elif raw is False:
        merged["enabled"] = False
    merged["enabled"] = bool(merged.get("enabled"))
    return merged


def derive_seed(source_fingerprint: Any, clip_id: str, stage: str) -> int:
    """D2: ``int(sha256(f"{fingerprint}|{clip_id}|{stage}")[:8], 16)``."""
    text = f"{json.dumps(source_fingerprint, sort_keys=True, default=str)}|{clip_id}|{stage}"
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _sortable(value: Any):
    """Total order over mixed ints/strings/tuples so a heap compare never raises."""
    if isinstance(value, (tuple, list)):
        return (2, tuple(_sortable(v) for v in value))
    if isinstance(value, (bool, int, float)):
        return (0, float(value))
    return (1, str(value))


class LLMGate:
    """A one-slot priority ticket lock. Callers run their request in their own thread."""

    def __init__(self):
        self._cv = threading.Condition()
        self._waiting: list[tuple] = []
        self._seq = itertools.count()
        self._busy = False
        self.in_flight = 0
        self.max_in_flight = 0
        self.served: deque = deque(maxlen=512)  # (label, priority, order, budget_s, waited_s)

    @contextmanager
    def slot(self, priority: int, order: Any = (), label: str = ""):
        """Hold the single slot. Yields the seconds spent waiting in the queue."""
        key = (int(priority), _sortable(order), next(self._seq))
        queued = time.monotonic()
        with self._cv:
            self._waiting.append(key)
            try:
                while self._busy or min(self._waiting) != key:
                    self._cv.wait()
            except BaseException:
                self._waiting.remove(key)
                self._cv.notify_all()
                raise
            self._waiting.remove(key)
            self._busy = True
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        waited = time.monotonic() - queued
        try:
            yield waited
        finally:
            with self._cv:
                self._busy = False
                self.in_flight -= 1
                self._cv.notify_all()

    def pending(self) -> int:
        with self._cv:
            return len(self._waiting)


_GATE = LLMGate()
_LOCAL = threading.local()


def get_gate() -> LLMGate:
    return _GATE


def reset_gate() -> LLMGate:
    """Fresh gate (tests only)."""
    global _GATE
    _GATE = LLMGate()
    return _GATE


def cache_digest(model: str, system: Optional[str], prompt: str, params: dict, seed: Optional[int]) -> str:
    payload = {"model": model, "system": system or "", "prompt": prompt,
               "params": params, "seed": seed}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Scope:
    """What one gated caller wants: priority, order, seed, temperature, cache."""

    def __init__(self, *, priority: int, order: Any = (), seed: Optional[int] = None,
                 temperature: Optional[float] = None, budget_s: Optional[float] = None,
                 total_s: Optional[float] = None, cache_dir: Optional[Path | str] = None, gate: Optional[LLMGate] = None,
                 label: str = ""):
        self.priority = priority
        self.order = order
        self.seed = seed
        self.temperature = temperature
        self.budget_s = budget_s          # one request
        self.total_s = total_s            # all requests of this scope together; waiting in the queue does not count
        self.used_s = 0.0
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.gate = gate
        self.label = label
        self.requests: list[dict] = []  # evidence: one entry per generate_json call

    # -- cache -----------------------------------------------------------------
    def _cache_path(self, digest: str) -> Optional[Path]:
        return self.cache_dir / f"{digest}.json" if self.cache_dir else None

    def _cache_get(self, digest: str) -> Optional[str]:
        path = self._cache_path(digest)
        if path is None:
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            content = entry.get("content") if entry.get("digest") == digest else None
            return content if isinstance(content, str) and content.strip() else None
        except (OSError, ValueError, AttributeError):
            return None

    def _cache_put(self, digest: str, model: str, content: str) -> None:
        path = self._cache_path(digest)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps({"digest": digest, "model": model, "seed": self.seed,
                                       "content": content}, ensure_ascii=False, sort_keys=True),
                           encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass  # a cache that cannot be written only costs a repeat call

    # -- the call --------------------------------------------------------------
    def call(self, *, model: str, system: Optional[str], prompt: str, params: dict,
             send: Callable[[float], str], default_budget_s: float) -> str:
        """Return a cached answer, or run ``send(budget_s)`` alone in the slot.

        ``send`` must make its HTTP timeout equal the budget it is given. Only a
        value ``send`` returned (a complete, validated answer) is cached; an
        exception, including a timeout, propagates and caches nothing.
        """
        digest = cache_digest(model, system, prompt, params, self.seed)
        cached = self._cache_get(digest)
        if cached is not None:
            self.requests.append({"digest": digest, "seed": self.seed, "cache": "hit"})
            return cached
        gate = self.gate or get_gate()
        budget = float(self.budget_s if self.budget_s else default_budget_s)
        with gate.slot(self.priority, self.order, self.label) as waited:
            # The budget starts here, when the request leaves the queue.
            if self.total_s:
                budget = min(budget, float(self.total_s) - self.used_s)
                if budget <= 0:
                    raise TimeoutError(f"the {self.total_s:.0f} s for all requests of {self.label or 'this scope'} are used up")
            started = time.monotonic()
            gate.served.append((self.label, self.priority, self.order, budget, waited))
            try:
                content = send(budget)
            finally:
                self.used_s += time.monotonic() - started
        self.requests.append({"digest": digest, "seed": self.seed, "cache": "miss",
                              "waited_s": round(waited, 3),
                              "service_s": round(time.monotonic() - started, 3)})
        self._cache_put(digest, model, content)
        return content

    def evidence(self) -> dict:
        """Stable fields only (no timings, no cache state): safe inside artifacts."""
        return {"gate": True, "priority": self.priority, "seed": self.seed,
                "temperature": self.temperature, "requests": len(self.requests)}


@contextmanager
def scope(**kwargs):
    """Route this thread's ``generate_json`` calls through the gate."""
    sc = Scope(**kwargs)
    previous = getattr(_LOCAL, "scope", None)
    _LOCAL.scope = sc
    try:
        yield sc
    finally:
        _LOCAL.scope = previous


def active_scope() -> Optional[Scope]:
    return getattr(_LOCAL, "scope", None)


def _stage_settings() -> Optional[dict]:
    """``ai.llm_gate`` when it is on, else None."""
    from utils.config import load_config
    merged = settings(load_config().get("ai"))
    return merged if merged["enabled"] else None


@contextmanager
def stage_scope(provider: str, *, priority: int, label: str, order: Any = (), budget_s: Optional[float] = None):
    """:func:`scope` for one pipeline stage, set up from ``ai.llm_gate``. Yields None, and changes nothing, when
    the gate is off, the provider is not the single-slot local server, or a scope is already open."""
    cfg = _stage_settings() if provider == "local" and active_scope() is None else None
    if cfg is None:
        yield None
        return
    fixed = cfg.get("seed")
    seed = fixed if isinstance(fixed, int) and not isinstance(fixed, bool) else derive_seed(None, label, "stage")
    with scope(priority=priority, order=order, seed=seed, budget_s=budget_s, label=label) as sc:
        yield sc


@contextmanager
def stage_slot(provider: str, *, priority: int, label: str, order: Any = ()):
    """Hold the slot for a request that does not go through ``AIClient``. Same on/off rules."""
    if provider != "local" or _stage_settings() is None:
        yield
        return
    with get_gate().slot(priority, order, label):
        yield
