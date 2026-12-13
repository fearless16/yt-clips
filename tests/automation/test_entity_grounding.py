# -*- coding: utf-8 -*-
"""LLM-assisted entity grounding: contract tests."""

import json


import pytest


@pytest.fixture()
def grounding(monkeypatch):
    import automation.seo.entity_grounding as eg

    class FakeAI:
        def __init__(self, response):
            self.response = response

        def generate_text(self, prompt, system_instruction=None,
                          prefer_model=None, prefer_provider=None):
            return self.response

    def install(response):
        monkeypatch.setattr(eg, "AIClient", lambda: FakeAI(response))
        return eg

    return install


def test_audit_written_copy_llm_parses_and_fails_soft(grounding, monkeypatch):
    eg = grounding(json.dumps({
        "unsupported_entities": ["Ravindra Jadeja"],
        "supported_topics": ["Massive Target"],
    }))
    monkeypatch.setenv("YT_CLIPS_LLM_GROUNDING", "1")
    out = eg.audit_written_copy_llm(
        "c9", "india ne bada score banaya", title="India Huge Total",
        description="Ravindra Jadeja praised the innings.")
    assert out["unsupported_entities"] == ["Ravindra Jadeja"]
    assert out["supported_topics"] == ["massive target"]

    bad = grounding("no json here {{{")
    assert bad.audit_written_copy_llm(
        "c10", "t", title="T", description="D") == {
        "unsupported_entities": [], "supported_topics": []}


def test_kill_switch_disables_the_audit_call(grounding, monkeypatch):
    eg = grounding(json.dumps({"players": ["X"]}))
    monkeypatch.setenv("YT_CLIPS_LLM_GROUNDING", "0")
    assert eg.audit_written_copy_llm(
        "c11", "t", title="T", description="D")["unsupported_entities"] == []
