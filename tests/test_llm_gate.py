"""Single-slot LLM gate (spec point 5): priority, budget from dequeue, no orphan, cache, seed."""
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from utils import llm_gate
from utils.ai_client import AIClient
from utils.config import load_config


@pytest.fixture(autouse=True)
def fresh_gate():
    return llm_gate.reset_gate()


def _answer(title="Rohit Sharma ka six"):
    return json.dumps({"title": title, "cover_text": "Rohit Six",
                       "description": "Rohit Sharma ne six maara. Independent live commentary.",
                       "tags": ["rohit sharma", "six", "cricket", "india", "hinglish"],
                       "hashtags": ["#Rohit"]})


def _fake_openai(monkeypatch, *, sleep=0.0, content=None, log=None):
    """A fake llama-server: one request at a time is checked by the caller via `log`."""
    log = log if log is not None else []
    state = {"in_server": 0, "max_in_server": 0}
    lock = threading.Lock()

    class Fake:
        def __init__(self, **kwargs):
            self.timeout = kwargs["timeout"]
            self.chat = self.completions = self

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def create(self, **kwargs):
            with lock:
                state["in_server"] += 1
                state["max_in_server"] = max(state["max_in_server"], state["in_server"])
            started = time.monotonic()
            try:
                if sleep > self.timeout:  # the client gives up exactly at its timeout
                    time.sleep(self.timeout)
                    raise TimeoutError(f"fake HTTP timeout after {self.timeout}s")
                time.sleep(sleep)
                log.append({"timeout": self.timeout, "kwargs": kwargs, "started": started,
                            "prompt": kwargs["messages"][-1]["content"]})
                return SimpleNamespace(usage=None, choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=content or _answer()))])
            finally:
                with lock:
                    state["in_server"] -= 1

    monkeypatch.setattr("utils.ai_client.OpenAI", Fake)
    return log, state


def _ai():
    ai = AIClient()
    ai._provider, ai._model, ai._fallbacks = "local", "qwen4-35b-a3b", []
    ai.local_thinking = False
    return ai


# ── gate unit behaviour ─────────────────────────────────────────────────────────

def test_waiting_requests_are_served_by_priority_then_clip_order():
    gate = llm_gate.get_gate()
    served = []
    hold, release = threading.Event(), threading.Event()

    def blocker():
        with gate.slot(0, (0,), "blocker"):
            hold.set()
            release.wait(10)

    def waiter(label, priority, order):
        with gate.slot(priority, order, label):
            served.append(label)

    threading.Thread(target=blocker).start()
    assert hold.wait(5)
    jobs = [("edit-1", 2, (1, "edit")), ("seo-3", 1, (3, "seo")), ("seo-1", 1, (1, "seo")),
            ("plan", 4, (0, "plan")), ("seo-2", 1, (2, "seo")), ("editorial", 0, (9, "ed"))]
    threads = [threading.Thread(target=waiter, args=job) for job in jobs]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while gate.pending() < len(jobs) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert gate.pending() == len(jobs)
    release.set()
    for t in threads:
        t.join(10)
    assert served == ["editorial", "seo-1", "seo-2", "seo-3", "edit-1", "plan"]
    assert gate.max_in_flight == 1 and gate.in_flight == 0


def test_mixed_type_order_keys_never_raise():
    gate = llm_gate.get_gate()
    with gate.slot(1, ("clip", 2), "a"):
        pass
    with gate.slot(1, (2, "clip"), "b"):
        pass


def test_timeout_is_never_cached_and_next_call_resends(tmp_path):
    sent = []

    def timing_out(budget):
        sent.append(budget)
        raise TimeoutError("fake")

    sc = llm_gate.Scope(priority=1, cache_dir=tmp_path / "c", seed=1)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            sc.call(model="m", system="s", prompt="p", params={}, send=timing_out, default_budget_s=5)
    assert sent == [5.0, 5.0]
    assert not list((tmp_path / "c").glob("*")) if (tmp_path / "c").exists() else True
    assert llm_gate.get_gate().in_flight == 0

    ok = llm_gate.Scope(priority=1, cache_dir=tmp_path / "c", seed=1)
    assert ok.call(model="m", system="s", prompt="p", params={}, send=lambda b: '{"a": 1}',
                   default_budget_s=5) == '{"a": 1}'
    again = llm_gate.Scope(priority=1, cache_dir=tmp_path / "c", seed=1)

    def must_not_send(budget):
        raise AssertionError("cache hit expected")

    assert again.call(model="m", system="s", prompt="p", params={}, send=must_not_send,
                      default_budget_s=5) == '{"a": 1}'
    # any change of seed/params/prompt is a different key
    other = llm_gate.Scope(priority=1, cache_dir=tmp_path / "c", seed=2)
    assert other.call(model="m", system="s", prompt="p", params={}, send=lambda b: '{"a": 2}',
                      default_budget_s=5) == '{"a": 2}'


def test_derive_seed_is_stable_and_stage_specific():
    fp = ["/x/source.mp4", 10, 20]
    assert llm_gate.derive_seed(fp, "clip1", "seo") == llm_gate.derive_seed(list(fp), "clip1", "seo")
    assert llm_gate.derive_seed(fp, "clip1", "seo") != llm_gate.derive_seed(fp, "clip2", "seo")
    assert llm_gate.derive_seed(fp, "clip1", "seo") != llm_gate.derive_seed(fp, "clip1", "edit")
    assert 0 <= llm_gate.derive_seed(fp, "clip1", "seo") < 2 ** 32


def test_settings_defaults_and_disable():
    assert llm_gate.settings({})["enabled"] is True
    assert llm_gate.settings({"llm_gate": {"enabled": False}})["enabled"] is False
    assert llm_gate.settings({"llm_gate": False})["enabled"] is False


# ── generate_json hook: default behaviour unchanged ─────────────────────────────

def test_without_a_scope_no_seed_or_temperature_is_added(monkeypatch):
    log, _ = _fake_openai(monkeypatch)
    _ai().generate_json("p")
    assert "seed" not in log[0]["kwargs"] and "temperature" not in log[0]["kwargs"]
    assert log[0]["timeout"] >= _ai().local_timeout  # old behaviour: local timeout floor


def test_explicit_seed_and_temperature_pass_through_for_local(monkeypatch):
    log, _ = _fake_openai(monkeypatch)
    _ai().generate_json("p", seed=123, temperature=0)
    assert log[0]["kwargs"]["seed"] == 123 and log[0]["kwargs"]["temperature"] == 0


def test_scope_sends_seed_and_temperature_and_http_timeout_equals_budget(monkeypatch):
    log, _ = _fake_openai(monkeypatch)
    with llm_gate.scope(priority=1, seed=77, temperature=0.0, budget_s=12.5):
        _ai().generate_json("p", timeout=90)
    assert log[0]["kwargs"]["seed"] == 77 and log[0]["kwargs"]["temperature"] == 0.0
    assert log[0]["timeout"] == 12.5  # not max(timeout, local_timeout)


# ── R13: budget starts at dequeue, no orphan, deterministic order ───────────────

@pytest.mark.slow
def test_seo_budget_starts_at_dequeue_with_no_orphan_and_clip_order(monkeypatch, tmp_path):
    import export
    from automation.seo import seo
    log, server = _fake_openai(monkeypatch, sleep=0.25)
    monkeypatch.setattr(seo, "_ai", _ai())
    gate = llm_gate.get_gate()
    plan = {"seed": None, "temperature": 0.0, "cache": True, "cache_dir": tmp_path / ".llm-cache",
            "budget_s": 0.6, "fingerprint": ["/src.mp4", 1, 2]}
    ctx = {"video_title": "India vs NZ", "video_description": ""}
    hold, release = threading.Event(), threading.Event()

    def blocker():
        with gate.slot(0, (0,), "editorial"):
            hold.set()
            release.wait(10)

    threading.Thread(target=blocker).start()
    assert hold.wait(5)
    results = {}

    def run(clip_id):
        info = {"text": "Rohit Sharma ne six maara", "role": "primary"}
        results[clip_id] = export.seo_worker(clip_id, info, ctx, plan)

    threads = [threading.Thread(target=run, args=(cid,)) for cid in ("clip3", "clip2", "clip1")]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while gate.pending() < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.8)  # queue time (0.8s) is longer than the 0.6s budget: it must not count
    release.set()
    for t in threads:
        t.join(20)

    assert [label for label, *_ in gate.served if label.startswith("seo:")] == [
        "seo:clip1", "seo:clip2", "seo:clip3"]
    assert [entry["timeout"] for entry in log] == [0.6, 0.6, 0.6]  # HTTP timeout == budget at dequeue
    assert all(results[c]["seo_method"] == "llm" for c in results), {c: results[c].get("seo_error") for c in results}
    assert server["max_in_server"] == 1 and gate.max_in_flight == 1
    assert gate.in_flight == 0 and server["in_server"] == 0  # no orphaned in-flight request
    seeds = {c: results[c]["llm_gate"]["seed"] for c in results}
    assert len(set(seeds.values())) == 3 and all(entry["kwargs"]["seed"] in seeds.values() for entry in log)
    assert all(entry["kwargs"]["temperature"] == 0.0 for entry in log)


def test_service_over_budget_degrades_that_clip_only_and_frees_the_slot(monkeypatch, tmp_path):
    import export
    from automation.seo import seo
    log, server = _fake_openai(monkeypatch, sleep=0.3)
    monkeypatch.setattr(seo, "_ai", _ai())
    plan = {"seed": 5, "temperature": 0.0, "cache": True, "cache_dir": tmp_path / ".llm-cache",
            "budget_s": 0.1, "fingerprint": None}
    meta = export.seo_worker("clip1", {"text": "Rohit Sharma ne six maara"}, {"video_title": "t"}, plan)
    assert meta["seo_method"] == "template" and "TimeoutError" in meta["seo_error"]
    assert meta["llm_gate"]["seed"] == 5
    assert llm_gate.get_gate().in_flight == 0 and server["in_server"] == 0
    assert not (tmp_path / ".llm-cache").exists() or not list((tmp_path / ".llm-cache").iterdir())


def test_second_identical_run_is_a_byte_identical_cache_hit(monkeypatch, tmp_path):
    import export
    from automation.seo import seo
    log, _ = _fake_openai(monkeypatch)
    monkeypatch.setattr(seo, "_ai", _ai())
    plan = {"seed": None, "temperature": 0.0, "cache": True, "cache_dir": tmp_path / ".llm-cache",
            "budget_s": 5.0, "fingerprint": ["/src.mp4", 1, 2]}
    args = ("clip1", {"text": "Rohit Sharma ne six maara"}, {"video_title": "India vs NZ"}, plan)
    first = export.seo_worker(*args)
    second = export.seo_worker(*args)
    assert len(log) == 1  # the second run never reached the server
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_disabled_gate_keeps_the_old_path(monkeypatch, tmp_path):
    import export
    monkeypatch.setitem(load_config(), "ai", {**load_config().get("ai", {}), "llm_gate": {"enabled": False}})
    assert export.llm_gate_plan(tmp_path, "source.mp4") is None
    monkeypatch.setitem(load_config(), "ai", {**load_config().get("ai", {}), "llm_gate": {"enabled": True, "seed": 9}})
    plan = export.llm_gate_plan(tmp_path, "source.mp4")
    assert plan["seed"] == 9 and plan["cache_dir"] == tmp_path / ".llm-cache"

    from automation.seo import seo
    calls = []
    monkeypatch.setattr(seo, "build_metadata", lambda *a: calls.append(llm_gate.active_scope()) or {"title": "t"})
    assert export.seo_worker("clip1", {"text": "x"}, {}, None) == {"title": "t"}
    assert calls == [None]  # no scope, nothing gated


def test_export_all_writes_gated_metadata_for_every_clip_in_selection_order(monkeypatch, tmp_path):
    import export
    from automation.seo import seo
    monkeypatch.setitem(load_config(), "paths", {**load_config()["paths"], "shorts": str(tmp_path / "shorts")})
    monkeypatch.setitem(load_config(), "export", {**load_config()["export"], "composition": "portrait-caption-v1",
        "captions": {"enabled": False, "require_word_timing": False}, "max_workers": 3})
    monkeypatch.setitem(load_config(), "ai", {**load_config().get("ai", {}),
        "llm_gate": {"enabled": True, "seed": "derived", "temperature": 0, "cache": True, "cache_dir": ".llm-cache"}})
    monkeypatch.setattr(export, "analyze_clip", lambda *a, **k: {"export_strategy": {}})
    monkeypatch.setattr(export, "get_best_encoder", lambda: "libx264")
    monkeypatch.setattr(export, "validate_av_sync", lambda *a: True)
    monkeypatch.setattr(export, "export_clip",
                        lambda source, start, end, output, clip_id, **kw: Path(output).write_bytes(b"x" * 10) and output)
    log, server = _fake_openai(monkeypatch, sleep=0.05)
    monkeypatch.setattr(seo, "_ai", _ai())
    highlights = {f"clip{n}": {"start": 10 * n, "end": 10 * n + 8, "text": "Rohit Sharma ne six maara"}
                  for n in (1, 2, 3)}
    outputs = export.export_all(highlights, "source.mp4", generate_seo=True)
    assert [p.stem for p in outputs] == ["clip1", "clip2", "clip3"]
    for clip in outputs:
        meta = json.loads(clip.with_name(f"{clip.stem}_metadata.json").read_text(encoding="utf-8"))
        assert meta["seo_method"] == "llm" and meta["llm_gate"]["gate"] is True
    assert (outputs[0].parent / ".llm-cache").is_dir()
    assert server["max_in_server"] == 1 and llm_gate.get_gate().in_flight == 0


# -- the other callers that overlap the SEO threads ---------------------------------

def _held_slot():
    """A thread that holds the slot like a running SEO call; returns (release, thread)."""
    held, release = threading.Event(), threading.Event()

    def seo():
        with llm_gate.get_gate().slot(llm_gate.PRIORITY_SEO, (1, "seo"), "seo"):
            held.set()
            release.wait(10)

    thread = threading.Thread(target=seo)
    thread.start()
    assert held.wait(5)
    return release, thread


def _wait_pending(count=1):
    deadline = time.monotonic() + 5
    while llm_gate.get_gate().pending() < count and time.monotonic() < deadline:
        time.sleep(0.01)
    assert llm_gate.get_gate().pending() == count


def test_edit_plan_waits_for_the_slot_and_records_its_seed(monkeypatch):
    from automation import edit_plan
    budgets = []

    class AI:
        _provider, _model = "local", "fake"

        def generate_json(self, prompt, **kwargs):
            def send(budget):
                budgets.append((budget, release.is_set()))
                return '{"events": []}'
            return llm_gate.active_scope().call(model="fake", system=None, prompt=prompt, params={}, send=send,
                                                default_budget_s=1)

    words = [{"start": float(i), "end": i + .5, "text": f"w{i}"} for i in range(10)]
    release, holder = _held_slot()
    out = []
    job = threading.Thread(target=lambda: out.append(edit_plan.plan_with_llm(words, 10.0, {}, ai=AI(), seed="clip1")))
    job.start()
    _wait_pending()
    assert budgets == []                                          # queued, its budget has not started
    release.set()
    job.join(10), holder.join(10)
    assert budgets == [(300.0, True)] and out[0][1]["planner"] == "local LLM edit plan"
    assert out[0][1]["llm_gate"]["seed"] == llm_gate.derive_seed(None, "edit_plan:clip1", "stage")


def test_caption_request_waits_for_the_slot(monkeypatch):
    from automation import caption_hinglish
    sent = []

    def request(endpoint, key, body, timeout, count, provider, successor):
        sent.append(release.is_set())
        return {}, "{}", [{"id": 0, "roman": "kya", "uncertain": False, "reason": ""}], body["model"], False

    monkeypatch.setattr(caption_hinglish, "_request_entries", request)
    release, holder = _held_slot()
    job = threading.Thread(target=lambda: caption_hinglish.romanize_words_flash(
        [{"word": "क्या", "start": 0.0, "end": .4}], model="qwen4-35b-a3b"))
    job.start()
    _wait_pending()
    assert sent == []
    release.set()
    job.join(10), holder.join(10)
    assert sent == [True]


def test_stage_helpers_do_nothing_when_off_or_not_local(monkeypatch):
    with llm_gate.stage_scope("deepseek", priority=2, label="x") as sc:
        assert sc is None
    monkeypatch.setattr("utils.config.load_config", lambda *a: {"ai": {"llm_gate": {"enabled": False}}})
    with llm_gate.stage_scope("local", priority=2, label="x") as sc, \
            llm_gate.stage_slot("local", priority=0, label="y"):
        assert sc is None and llm_gate.get_gate().in_flight == 0
