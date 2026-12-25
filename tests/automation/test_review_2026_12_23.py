"""The bugs of docs/REVIEW-2026-12-23.md, one test each (B2-B12; B1, B4 and B22 have theirs elsewhere)."""
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import scheduler
import upload
from automation.clip_selection import pipeline
from automation.seo import seo
from utils import llm_gate
from utils.config import load_config


def words(*times):
    return [{"word": f"shabd{i}", "start": a, "end": b} for i, (a, b) in enumerate(times)]


# B2 - one bad word time stopped stages 3-5 of the whole stream.
def test_a_word_of_zero_length_keeps_its_place_and_the_stream_goes_on():
    segment = {"start": 10.0, "end": 12.0, "text": "a b c d",
               "words": words((10.0, 10.4), (10.4, 10.4), (10.42, 11.0), (12.0, 12.0))}
    pieces = pipeline._prepare_complete_thoughts(pipeline._split_segments_on_pauses([segment]))
    assert " ".join(p["text"] for p in pieces) == "shabd0 shabd1 shabd2 shabd3"
    kept = [w for p in pieces for w in p["words"]]
    assert {"word": "shabd1", "start": 10.4, "end": 10.42} in kept
    assert all(p["boundary_method"] == "source_words" for p in pieces)


# B3 - the first two won, not the best two, and the third was recorded nowhere.
def test_the_best_picks_get_the_places_and_no_pick_vanishes():
    from automation.editorial_planner import _finalize
    items = [{"start": 100.0 * i, "end": 100.0 * i + 12, "text": f"moment {i}"} for i in range(7)]
    pick = lambda number, score: {"candidate_id": number, "score": score, "complete_thought": True, "reason": "ok"}
    decision = {}
    selected, reserves = _finalize({"selected": [pick(1, 60), pick(2, 70), pick(3, 95)], "reserves": []},
                                   items, 2, decision)
    assert [c["ai_score"] for c in selected] == [95, 70] and [c["ai_score"] for c in reserves] == [60]
    selected, reserves = _finalize({"selected": [pick(i, 50 + i) for i in range(1, 7)], "reserves": [pick(7, 99)]},
                                   items, 2, decision)
    assert [c["ai_score"] for c in selected + reserves] == [56, 55, 54, 53, 52]
    assert [h["candidate_id"] for h in decision["held_selections"]] == [1, 7]
    assert all("better picks" in h["reason"] for h in decision["held_selections"])


# B5 - the config said true, YouTube got false.
@pytest.mark.parametrize("config,clip,sent", [(True, {}, True), (False, {}, False),
                                              (True, {"contains_synthetic_media": False}, False)])
def test_the_ai_disclosure_setting_reaches_youtube(monkeypatch, config, clip, sent):
    monkeypatch.setitem(load_config(), "youtube", {**load_config()["youtube"], "contains_synthetic_media": config})
    monkeypatch.setattr(upload, "_assignable_category_id", lambda *_a, **_k: "17")
    meta = {**seo._finish({"title": "t"}, "transcript", "", ""), **clip}
    assert upload._request_body(Mock(), meta, "t", "d", [])["status"]["containsSyntheticMedia"] is sent


# B6 - a clip that failed delivery QC blocked its moment in later runs.
def test_only_clips_that_passed_delivery_qc_block_their_moment(tmp_path, monkeypatch):
    from automation.stages import export, package
    clips = [tmp_path / "clip1.mp4", tmp_path / "clip2.mp4"]
    history = tmp_path / "m.dedupe_history.yaml"
    run = SimpleNamespace(
        cfg={"delivery_qc": {"enabled": True}}, dedupe_history=str(history), reserve_highlights=[],
        highlights=[{"id": "clip1", "start": 100.0, "end": 120.0}, {"id": "clip2", "start": 300.0, "end": 320.0}],
        options=SimpleNamespace(skip_highlight=False, skip_export=False),
        result=SimpleNamespace(exported=clips, failures=[], release_held=0))
    monkeypatch.setattr("automation.delivery_qc.check_delivery", lambda clip, _d: (
        {"status": "PASS", "errors": []} if clip.stem == "clip2" else {"status": "FAIL", "errors": ["too loud"]}))
    package.check_delivery_quality(run)
    export.remember_moments(run)
    from automation.clip_selection.dedupe import load_previous_windows
    assert [w["start"] for w in load_previous_windows(history)] == [300.0]


# B7 - every call of a clip got the whole budget again.
def test_all_requests_of_one_scope_share_its_time(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(llm_gate.time, "monotonic", lambda: clock["now"])
    given = []

    def slow(budget):
        given.append(budget)
        clock["now"] += min(budget, 150)
        return "{}"

    scope = llm_gate.Scope(priority=1, budget_s=390, total_s=390, gate=llm_gate.LLMGate(), label="seo:clip1")
    call = lambda n: scope.call(model="m", system=None, prompt=str(n), params={}, send=slow, default_budget_s=90)
    for n in range(3):
        call(n)
    with pytest.raises(TimeoutError, match="390 s.*seo:clip1.*used up"):
        call(3)
    assert given == [390, 240, 90] and clock["now"] == 390


# B8 - with three reserved times the best clip missed a free prime slot.
def test_the_best_clip_gets_a_free_prime_slot_beside_reserved_ones(monkeypatch):
    day = scheduler._as_ist(datetime(2026, 12, 9, 6, 0))
    monkeypatch.setattr(scheduler, "_now_ist", lambda: day)
    reserved = [day.replace(hour=hour) for hour in (12, 16, 19)]
    for _ in range(30):
        slots = dict(scheduler.assign_clips_to_slots(["best"], 1, schedule_config={}, occupied=reserved))
        assert scheduler.is_prime_time(slots["best"]) and slots["best"].date() == day.date()
        assert all(abs(slots["best"] - taken) >= timedelta(hours=1) for taken in reserved)


# B9 - the lock of a killed run blocked its clip for ever.
def test_the_lock_of_a_dead_process_is_taken_away_and_a_live_one_is_not(tmp_path):
    from automation.youtube_delivery import DeliveryIncompleteError, delivery_lock, process_is_alive
    gone = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)
    gone.wait(30)
    assert process_is_alive(os.getpid()) and not process_is_alive(gone.pid)
    lock = tmp_path / "clip_delivery.lock"
    lock.write_text(str(gone.pid))
    with delivery_lock(tmp_path / "clip.mp4"):
        assert lock.read_text() == str(os.getpid())
        with pytest.raises(DeliveryIncompleteError, match="locked by another run"):
            with delivery_lock(tmp_path / "clip.mp4"):
                pass
    assert [p.name for p in tmp_path.iterdir()] == [f"clip_delivery.lock.dead-{gone.pid}"]
    lock.write_text("")                                 # killed between making and filling it: a person decides
    with pytest.raises(DeliveryIncompleteError, match="delete that file"):
        with delivery_lock(tmp_path / "clip.mp4"):
            pass


# B10 - YouTube refuses < and > in a title or description.
def test_angle_brackets_never_reach_youtube(monkeypatch):
    monkeypatch.setattr(upload, "_assignable_category_id", lambda *_a, **_k: "17")
    assert seo._clean("RCB <b>jeet</b> gayi") == "RCB bjeet/b gayi"
    snippet = upload._request_body(Mock(), {}, "Kohli > Babar", "<link>", [])["snippet"]
    assert not set("<>") & set(snippet["title"] + snippet["description"])


# B13 - ffmpeg that waits for the keyboard hangs a run.
def test_every_ffmpeg_call_is_told_not_to_read_the_keyboard():
    import re
    root = Path(__file__).resolve().parents[2]
    files = [*root.glob("*.py"), *(root / "automation").rglob("*.py"), *(root / "utils").glob("*.py")]
    bad = [f"{path.name}: {match.group(0)[:60]}" for path in files
           for match in re.finditer(r'\[\s*"ffmpeg",[^\]]{0,200}', path.read_text(encoding="utf-8"))
           if '"-i"' in match.group(0) and "-nostdin" not in match.group(0)]
    assert bad == []
