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
