"""Suite-wide guards."""

import pytest


@pytest.fixture(autouse=True)
def _no_local_llm_transcript_fix(monkeypatch, request):
    """transcript.fetch() and transcribe() run the local-LLM name fix; unit tests
    must never reach llama-swap through them. Opt in with
    ``@pytest.mark.real_name_fix`` (the test then supplies its own fake AI)."""
    if request.node.get_closest_marker("real_name_fix"):
        return
    from automation import transcript_fix
    monkeypatch.setattr(transcript_fix, "fix_transcript_names",
                        lambda segments, *a, **k: (segments, {"skipped": "unit test"}))


@pytest.fixture(autouse=True)
def _no_local_llm_preflight(monkeypatch, request):
    """orchestrator.run() starts and stops llama-swap; unit tests must not.
    tests/test_local_llm.py tests the real function and opts out by module name."""
    if request.module.__name__.endswith("test_local_llm"):
        return
    from utils import local_llm
    monkeypatch.setattr(local_llm, "ensure_ready", lambda cfg: None)
    monkeypatch.setattr(local_llm, "release", lambda cfg: False)
    monkeypatch.setattr(local_llm, "free_gpu", lambda: True)  # a test must not unload the owner's model


@pytest.fixture(autouse=True)
def _no_live_hinglish_llm(monkeypatch):
    """caption_engine's legacy Hinglish converter defaults to the live llama-swap
    with a different model (qwen3.8-27b). A test run beside a pipeline run then
    waits up to 90 s for the busy server and can make llama-swap swap the
    pipeline's model out. Point the default at a closed port: the real fallback
    path still runs, instantly, and never reaches the server."""
    from automation import caption_engine
    func = caption_engine.convert_hindi_to_hinglish_llm
    _, model, _ = func.__defaults__
    monkeypatch.setattr(func, "__defaults__",
                        ("http://127.0.0.1:1/v1/chat/completions", model, 1))
