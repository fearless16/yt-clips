"""Local LLM readiness (ai.provider=local).

Every LLM stage talks to llama-swap. When it is not running, each call fails at
once with ``APIConnectionError: Connection error`` and the run ends in
HEURISTIC_DRAFTS after minutes of download. ``ensure_ready`` checks llama-swap
before the run starts, launches it with ``ai.local_autostart_script`` when it
is down, and raises with the fix when it still does not answer.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
import urllib.request
from pathlib import Path

log = logging.getLogger("local_llm")

DEFAULT_BASE_URL = "http://127.0.0.1:8081/v1"

# True once this process launched llama-swap; release() then owns stopping it.
_started_here = False

# The server ensure_ready() checked. None outside a pipeline run, so free_gpu() does nothing there.
_base: str | None = None


def served_models(base_url: str, timeout: float = 3.0) -> set[str]:
    """Model ids llama-swap is configured to serve (listing does not load one)."""
    with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return {m.get("id") for m in data.get("data", []) if isinstance(m, dict)}


def _run_script(script: str) -> None:
    path = Path(script).expanduser()
    if not path.is_file():
        raise RuntimeError(f"script not found: {path}")
    command = (["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(path)]
               if path.suffix.lower() == ".ps1" else [str(path)])
    # No pipes: the detached llama-swap inherits them and the call would never
    # see EOF. The start script logs to llama-swap.log / llama-swap.err.log.
    subprocess.run(command, check=True, timeout=60, stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _launch(script: str) -> None:
    global _started_here
    log.warning("llama-swap is not answering; starting it with %s", script)
    _run_script(script)
    _started_here = True


def ensure_ready(cfg: dict) -> str | None:
    """Return the base URL once llama-swap serves the configured model.

    Returns None when the configured provider is not local. Raises RuntimeError
    with the command that fixes it when llama-swap stays unreachable or does not
    list the model.
    """
    global _base
    _base = None
    ai = cfg.get("ai", {}) or {}
    if ai.get("provider") != "local":
        return None
    base = os.getenv("LOCAL_LLM_BASE_URL", ai.get("local_base_url", DEFAULT_BASE_URL))
    model = ai.get("model") or "qwen4-35b-a3b"            # the key the calls use (utils/ai_client.py)
    script = ai.get("local_autostart_script") or ""
    try:
        ids = served_models(base)
    except (OSError, ValueError) as first:
        if not script:
            raise RuntimeError(
                f"llama-swap is not running at {base} ({first}). Start it with "
                "C:\\Users\\user\\llama.cpp\\start-llama-swap.ps1, or set ai.local_autostart_script"
            ) from first
        try:
            _launch(script)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"could not start llama-swap with {script}: {exc}") from exc
        deadline = time.monotonic() + float(ai.get("local_autostart_wait_seconds", 30))
        while True:
            try:
                ids = served_models(base)
                break
            except (OSError, ValueError) as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"llama-swap started but {base} still does not answer ({exc}); "
                        "see C:\\Users\\user\\llama.cpp\\llama-swap.err.log"
                    ) from exc
                time.sleep(1.0)
    if model not in ids:
        raise RuntimeError(
            f"llama-swap at {base} does not serve '{model}' (configured: {', '.join(sorted(ids)) or 'none'}); "
            "fix ai.model or ~/llama.cpp/llama-swap.yaml"
        )
    log.info("Local LLM ready: %s serves %s", base, model)
    _base = base
    return base


def _http(url: str, method: str = "GET", timeout: float = 5.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=timeout) as response:
        return response.read()


def free_gpu() -> bool:
    """Unload the idle LLM so that Whisper gets the whole GPU. Returns True when no LLM is on it now.

    Qwen4 holds ~29 of 32 GB, and Whisper beside it spills into shared memory: 45 s of audio took
    25.7 s with the model loaded and 10.9 s without (2026-12-12, same words). llama-swap loads the
    model again on the next LLM call (~12 s). A model that is answering someone (a SEO thread,
    OpenCode) is left alone. Works for a single module too, not only inside a pipeline run
    (owner's rule, 2026-12-13). Never raises: the worst case is a slow transcription.
    """
    root = (_base or os.getenv("LOCAL_LLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/").removesuffix("/v1")
    try:
        running = json.loads(_http(f"{root}/running")).get("running") or []
        if not running:
            return True
        for entry in running:
            if entry.get("state") != "ready":
                return False  # loading for a request that is waiting
            slots = json.loads(_http(f"{root}/upstream/{entry['model']}/slots"))
            if any(slot.get("is_processing") for slot in slots):
                log.info("GPU not freed for Whisper: %s is answering a request", entry["model"])
                return False
        _http(f"{root}/api/models/unload", "POST", timeout=30)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        if isinstance(getattr(exc, "reason", exc), ConnectionRefusedError):
            return True  # no server, no model
        log.warning("Could not unload the local LLM before Whisper: %r", exc)
        return False
    log.info("Local LLM unloaded so that Whisper gets the GPU (the next LLM call loads it again)")
    return True


def release(cfg: dict) -> bool:
    """Stop llama-swap (and its llama-server) at the end of a run.

    ``ai.local_autostop``: "started" (default) stops it only when this run
    started it, so a llama-swap that OpenCode was already using keeps running;
    "always" stops it after every run; "never" leaves it up. Never raises: a
    failed stop must not turn a finished run into a failure. Returns True when
    the stop script ran.
    """
    global _started_here, _base
    _base = None
    ai = cfg.get("ai", {}) or {}
    if ai.get("provider") != "local":
        return False
    mode = str(ai.get("local_autostop", "started")).lower()
    script = ai.get("local_stop_script") or ""
    if mode == "never" or not script or (mode == "started" and not _started_here):
        return False
    try:
        _run_script(script)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        log.warning("Could not stop llama-swap with %s: %s", script, exc)
        return False
    _started_here = False
    log.info("Local LLM stopped (llama-swap and llama-server freed)")
    return True
