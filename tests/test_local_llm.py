"""Run preflight for ai.provider=local (utils/local_llm.py)."""

import pytest

from utils import local_llm

CFG = {"ai": {"provider": "local", "local_base_url": "http://127.0.0.1:9/v1",
              "model": "qwen4-35b-a3b", "local_autostart_wait_seconds": 0}}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.setattr(local_llm, "_base", None)  # ensure_ready() sets it; put it back after the test


def _down(*_a, **_k):
    raise ConnectionRefusedError("refused")


def test_cloud_provider_is_not_checked(monkeypatch):
    monkeypatch.setattr(local_llm, "served_models", _down)
    assert local_llm.ensure_ready({"ai": {"provider": "deepseek"}}) is None


def test_ready_when_model_is_served(monkeypatch):
    monkeypatch.setattr(local_llm, "served_models", lambda *a, **k: {"qwen4-35b-a3b"})
    assert local_llm.ensure_ready(CFG) == "http://127.0.0.1:9/v1"


def test_down_without_autostart_raises_with_fix(monkeypatch):
    monkeypatch.setattr(local_llm, "served_models", _down)
    with pytest.raises(RuntimeError, match="not running.*start-llama-swap"):
        local_llm.ensure_ready(CFG)


def test_down_autostarts_then_ready(monkeypatch, tmp_path):
    script = tmp_path / "start.ps1"
    script.write_text("")
    state = {"started": False}
    monkeypatch.setattr(local_llm, "_launch", lambda s: state.update(started=True))
    monkeypatch.setattr(local_llm, "served_models",
                        lambda *a, **k: {"qwen4-35b-a3b"} if state["started"] else _down())
    cfg = {"ai": {**CFG["ai"], "local_autostart_script": str(script), "local_autostart_wait_seconds": 5}}
    assert local_llm.ensure_ready(cfg) == "http://127.0.0.1:9/v1"
    assert state["started"]


def test_still_down_after_autostart_raises(monkeypatch):
    monkeypatch.setattr(local_llm, "_launch", lambda s: None)
    monkeypatch.setattr(local_llm, "served_models", _down)
    cfg = {"ai": {**CFG["ai"], "local_autostart_script": "x.ps1"}}
    with pytest.raises(RuntimeError, match="still does not answer"):
        local_llm.ensure_ready(cfg)


def test_missing_model_raises(monkeypatch):
    monkeypatch.setattr(local_llm, "served_models", lambda *a, **k: {"gemma-4-31b-it"})
    with pytest.raises(RuntimeError, match="does not serve 'qwen4-35b-a3b'"):
        local_llm.ensure_ready(CFG)


def test_orchestrator_aborts_before_download(monkeypatch):
    from automation import orchestrator

    def _fail(cfg):
        raise RuntimeError("llama-swap is not running")

    monkeypatch.setattr(local_llm, "ensure_ready", _fail)
    called = []
    monkeypatch.setattr(orchestrator, "load_config", lambda: {"ai": {"provider": "local"}, "export": {}})
    import download
    monkeypatch.setattr(download, "download", lambda *a, **k: called.append(1))
    result = orchestrator.run("https://youtu.be/x")
    assert any("local LLM: llama-swap is not running" in f for f in result.failures)
    assert not called


STOP = {"ai": {**CFG["ai"], "local_stop_script": "stop.ps1"}}


@pytest.fixture
def stops(monkeypatch):
    ran = []
    monkeypatch.setattr(local_llm, "_run_script", lambda s: ran.append(s))
    monkeypatch.setattr(local_llm, "_started_here", False)
    return ran


def test_release_only_stops_what_this_run_started(stops):
    assert local_llm.release(STOP) is False      # already running before the run
    local_llm._started_here = True
    assert local_llm.release(STOP) is True
    assert stops == ["stop.ps1"] and local_llm._started_here is False


def test_release_always_and_never(stops):
    assert local_llm.release({"ai": {**STOP["ai"], "local_autostop": "never"}}) is False
    assert local_llm.release({"ai": {**STOP["ai"], "local_autostop": "always"}}) is True


def test_release_ignores_cloud_and_never_raises(monkeypatch, stops):
    assert local_llm.release({"ai": {"provider": "deepseek", "local_autostop": "always"}}) is False

    def boom(s):
        raise RuntimeError("script not found")

    monkeypatch.setattr(local_llm, "_run_script", boom)
    assert local_llm.release({"ai": {**STOP["ai"], "local_autostop": "always"}}) is False


def test_launch_marks_started(stops):
    local_llm._launch("start.ps1")
    assert local_llm._started_here is True


@pytest.mark.parametrize("crash", [False, True])
def test_orchestrator_releases_on_every_exit(monkeypatch, crash):
    from automation import orchestrator

    released = []
    monkeypatch.setattr(local_llm, "release", lambda cfg: released.append(1) or True)

    def _ready(cfg):
        if crash:
            raise KeyboardInterrupt
        raise RuntimeError("down")

    monkeypatch.setattr(local_llm, "ensure_ready", _ready)
    monkeypatch.setattr(orchestrator, "load_config", lambda: {"ai": {"provider": "local"}, "export": {}})
    if crash:
        with pytest.raises(KeyboardInterrupt):
            orchestrator.run("https://youtu.be/x")
    else:
        orchestrator.run("https://youtu.be/x")
    assert released == [1]


def test_orchestrator_skips_llm_preflight_when_no_llm_stage_runs(monkeypatch):
    from automation import orchestrator

    checked = []
    monkeypatch.setattr(local_llm, "ensure_ready", lambda cfg: checked.append(1))
    monkeypatch.setattr(orchestrator, "load_config", lambda: {"ai": {"provider": "local"}, "export": {}})
    import download
    monkeypatch.setattr(download, "download", lambda *a, **k: None)
    try:
        orchestrator.run("https://youtu.be/x", skip_highlight=True, skip_export=True, skip_seo=True)
    except Exception:
        pass  # later stages may fail on the stub config; only the preflight matters here
    assert not checked


@pytest.fixture
def swap(monkeypatch):
    """A fake llama-swap: `state` and `busy` describe the loaded model, `calls` what was asked."""
    import json
    fake = {"state": "ready", "busy": False, "calls": []}

    def http(url, method="GET", timeout=5.0):
        fake["calls"].append((method, url))
        if url.endswith("/running"):
            return json.dumps({"running": [{"model": "qwen4-35b-a3b", "state": fake["state"]}]
                               if fake["state"] else []}).encode()
        return json.dumps([{"is_processing": fake["busy"]}]).encode()

    monkeypatch.setattr(local_llm, "_http", http)
    monkeypatch.setattr(local_llm, "_base", "http://x:1/v1")
    return fake


def test_an_idle_model_leaves_the_gpu_to_whisper(swap):
    assert local_llm.free_gpu() is True
    assert swap["calls"][-1] == ("POST", "http://x:1/api/models/unload")


@pytest.mark.parametrize("change, free", [({"busy": True}, False), ({"state": "starting"}, False), ({"state": None}, True)])
def test_a_busy_loading_or_absent_model_is_not_unloaded(swap, change, free):
    swap.update(change)
    assert local_llm.free_gpu() is free
    assert all(method == "GET" for method, _ in swap["calls"])


def test_free_gpu_works_outside_a_run_and_never_raises(monkeypatch, swap):
    monkeypatch.setattr(local_llm, "_base", None)
    assert local_llm.free_gpu() is True
    assert swap["calls"][-1] == ("POST", local_llm.DEFAULT_BASE_URL.removesuffix("/v1") + "/api/models/unload")

    def broken(*_a, **_k):
        raise TimeoutError("no answer")
    monkeypatch.setattr(local_llm, "_http", broken)
    assert local_llm.free_gpu() is False


def test_no_server_means_the_gpu_is_free(monkeypatch):
    from urllib.error import URLError

    def refused(*_a, **_k):
        raise URLError(ConnectionRefusedError("refused"))
    monkeypatch.setattr(local_llm, "_http", refused)
    assert local_llm.free_gpu() is True


def test_only_a_run_on_the_local_model_enables_it(monkeypatch):
    monkeypatch.setattr(local_llm, "served_models", lambda base: {"qwen4-35b-a3b"})
    assert local_llm.ensure_ready(CFG) == local_llm._base
    local_llm.release({"ai": {**CFG["ai"], "local_autostop": "never"}})
    assert local_llm._base is None


def test_the_start_check_and_the_calls_read_the_same_model_key(monkeypatch):
    """docs/REVIEW-2026-12-23.md B12: a typo in ai.model passed the check and broke every call."""
    monkeypatch.setattr(local_llm, "served_models", lambda *a, **k: {"qwen4-35b-a3b"})
    with pytest.raises(RuntimeError, match="typo-model.*ai.model"):
        local_llm.ensure_ready({"ai": {**CFG["ai"], "model": "typo-model", "local_model": "qwen4-35b-a3b"}})
