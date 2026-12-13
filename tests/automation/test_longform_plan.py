import json

import numpy as np
import pytest

from automation.longform import plan as lp
from automation.longform.render import _stamp

CUES = [{"id": i, "start": i * 10.0, "end": i * 10.0 + 9.5, "text": f"line {i}"} for i in range(120)]


def test_prompt_numbers_cues_with_minutes():
    prompt = lp.build_prompt(CUES[:7], (12, 14))
    assert "c6@1:00 line 6" in prompt and "Target length: 12-14 minutes" in prompt


def test_check_plan_turns_cue_ranges_into_seconds_with_reasons():
    plan = {"segments": [
        {"from": 0, "to": 5, "chapter": "Intro take", "why": "x"},          # 59.5 s
        {"from": "c3", "to": "c8"},                                        # goes back in time
        {"from": 10, "to": 10},                                            # 9.5 s: too short
        {"from": 20, "to": 99},                                            # 799.5 s: too long
        {"from": 200, "to": 201},                                          # not in transcript
        {"from": "c30", "to": "c40", "chapter": "Bumrah ki pitai"}]}       # 109.5 s
    segments, rejected = lp.check_plan(plan, CUES, (2, 3))
    assert [(s["start"], s["end"], s["chapter"]) for s in segments] == [
        (0.0, 59.5, "Intro take"), (300.0, 409.5, "Bumrah ki pitai")]
    assert [r["reason"] for r in rejected] == [
        "overlaps or goes back in time", "10 s is outside 15-180 s",
        "800 s is outside 15-180 s", "cue ids not in the transcript"]


def test_check_plan_trims_an_overlong_plan_and_refuses_a_thin_one():
    plan = {"segments": [{"from": i * 10, "to": i * 10 + 8} for i in range(10)]}   # 10 x 89.5 s
    segments, rejected = lp.check_plan(plan, CUES, (10, 12))
    assert sum(s["end"] - s["start"] for s in segments) <= 12 * 60 * 1.1
    assert rejected[-1]["reason"] == "over the target length"
    with pytest.raises(ValueError, match="far under"):
        lp.check_plan({"segments": [{"from": 0, "to": 3}]}, CUES, (12, 14))


def test_plan_longform_uses_the_model_answer(tmp_path):
    transcript = tmp_path / "video.json"
    transcript.write_text(json.dumps({"segments": [
        {"start": str(c["start"]), "end": str(c["end"]), "text": c["text"]} for c in CUES]}))

    class FakeAI:
        _provider, _model = "local", "fake"

        def generate_json(self, prompt, **kwargs):
            return json.dumps({"title": "T", "hook": "H", "segments": [{"from": 0, "to": 11, "chapter": "A"}]})

    plan, evidence = lp.plan_longform(transcript, target_minutes=(2, 3), ai=FakeAI())
    assert plan["title"] == "T" and plan["segments"][0]["end"] == 119.5
    assert evidence["model"] == "local/fake" and evidence["cues"] == 120


def test_a_plan_that_is_too_short_gets_one_more_turn_with_the_reason(tmp_path):
    transcript = tmp_path / "video.json"
    transcript.write_text(json.dumps({"segments": [
        {"start": c["start"], "end": c["end"], "text": c["text"]} for c in CUES]}))
    prompts = []

    class FakeAI:
        def generate_json(self, prompt, **kwargs):
            prompts.append(prompt)
            top = kwargs["schema"]["properties"]["segments"]["items"]["properties"]["from"]["maximum"]
            assert top == len(CUES) - 1
            return json.dumps({"title": "T", "hook": "H", "segments": [{"from": 0, "to": 0 if len(prompts) == 1 else 14}]})

    plan, evidence = lp.plan_longform(transcript, target_minutes=(2, 3), ai=FakeAI())
    assert len(plan["segments"]) == 1 and len(prompts) == 2
    assert "far under" in prompts[1] and "outside" in prompts[1] and "plan rejected" in evidence["failed_attempts"][0]


def test_chapter_stamps():
    assert _stamp(0) == "0:00" and _stamp(75.9) == "1:15" and _stamp(3725) == "1:02:05"


def test_ffmetadata_values_are_escaped_to_one_line():
    from automation.longform.render import _meta
    assert _meta("#IPL; a=b\\c\nnext") == r"\#IPL\; a\=b\\c next"


def test_youtube_chapters_start_at_zero_and_fold_short_ones():
    from automation.longform.render import youtube_chapters
    chapters = [{"title": "A", "start": 0, "end": 9}, {"title": "B", "start": 9, "end": 60},
                {"title": "C", "start": 60, "end": 65}, {"title": "D", "start": 65, "end": 120}]
    assert youtube_chapters(chapters) == ["0:00 B", "1:05 D"]


def test_segment_evidence_keeps_the_verified_loudness(tmp_path, monkeypatch):
    """render.json kept only the input measurement, so nobody could see what loudness was delivered."""
    from automation.longform import render
    audio = {"measurement": {"input_i": -31.0}, "verified_lufs": -16.1, "verified_true_peak_dbtp": -1.6}
    monkeypatch.setattr(render, "source_audio_filter", lambda *a: ("anull", audio))
    monkeypatch.setattr(render.subprocess, "run", lambda *a, **k: None)
    assert render.prepare_segment("s.mp4", {"start": 0.0, "end": 10.0}, tmp_path / "raw.mp4") is audio


def test_cues_keep_the_words_as_transcribed(tmp_path):
    """A phonetic Roman copy made the model write "Poltier" for पॉल वाल्टर (plan of 2026-12-11)."""
    path = tmp_path / "video.json"
    path.write_text(json.dumps({"segments": [{"start": 0, "end": 2, "text": " पॉल वाल्टर का छक्का "},
                                             {"start": 2, "end": 3, "text": " "}]}), encoding="utf-8")
    assert lp.load_cues(path) == [{"id": 0, "start": 0.0, "end": 2.0, "text": "पॉल वाल्टर का छक्का"}]


def test_a_cue_with_a_slur_is_hidden_from_the_model_and_refused_in_a_segment():
    cues = [dict(c) for c in CUES[:20]]
    cues[4]["text"] = "woh chandaal hai"
    prompt = lp.build_prompt(cues, (12, 14))
    assert "chandaal" not in prompt and "c4@0:40 [DO NOT USE]" in prompt
    plan = {"segments": [{"from": 0, "to": 5, "chapter": "a"}, {"from": 6, "to": 15, "chapter": "b"}]}
    segments, rejected = lp.check_plan(plan, cues, (1, 2))
    assert len(segments) == 1 and "slur" in rejected[0]["reason"]


def _transcript(tmp_path, overhang=0.0):
    path = tmp_path / "video.json"
    path.write_text(json.dumps({"segments": [
        {"start": c["start"], "end": c["end"] + overhang, "text": c["text"]} for c in CUES]}))
    return path


def test_rolling_captions_do_not_make_neighbouring_segments_overlap(tmp_path):
    """YouTube cues end 2-6 s inside the next cue: 2 of 20 good picks were lost (2026-12-12)."""
    cues = lp.load_cues(_transcript(tmp_path, overhang=3.0))
    assert cues[5]["end"] == cues[6]["start"] == 60.0
    segments, rejected = lp.check_plan({"segments": [{"from": 0, "to": 5}, {"from": 6, "to": 11}]}, cues, (2, 3))
    assert len(segments) == 2 and not rejected


class _AI:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def generate_json(self, prompt, **kwargs):
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"title": "T", "hook": "H", "segments": [{"from": a, "to": b} for a, b in answer]})


def test_a_plan_that_finishes_short_gets_extra_segments_in_stream_order(tmp_path):
    ai = _AI([(0, 11), (30, 41), (60, 71)],          # 358 s picked: 6 min only until the pauses go
             [(35, 45), (80, 85), (15, 20)])         # the first one is already picked
    plan, evidence = lp.plan_longform(_transcript(tmp_path), target_minutes=(6, 8), ai=ai)
    assert [(s["from"], s["to"]) for s in plan["segments"]] == [(0, 11), (15, 20), (30, 41), (60, 71), (80, 85)]
    assert evidence["expected_seconds"] >= 360
    assert "Already picked: c0-c11, c30-c41, c60-c71" in ai.prompts[1]


@pytest.mark.parametrize("second", [RuntimeError("model down"), [], [(0, 11)]])
def test_a_short_plan_survives_when_no_extra_segments_come(tmp_path, second):
    ai = _AI([(0, 11), (30, 41)], second)
    plan, evidence = lp.plan_longform(_transcript(tmp_path), target_minutes=(5, 6), ai=ai)
    assert [(s["from"], s["to"]) for s in plan["segments"]] == [(0, 11), (30, 41)]
    assert len(ai.prompts) == 2 and "would finish at" in evidence["failed_attempts"][0]


def test_a_plan_that_is_long_enough_is_asked_once(tmp_path):
    ai = _AI([(0, 11), (30, 41), (60, 71)])
    _, evidence = lp.plan_longform(_transcript(tmp_path), target_minutes=(5, 7), ai=ai)
    assert len(ai.prompts) == 1 and evidence["failed_attempts"] == []


def test_an_old_edit_with_a_slur_is_not_reused(tmp_path):
    """Real case 2026-12-13: a long-form edit older than the word check was kept as "exists"."""
    from automation.stages.finish import _longform_slur
    transcript = tmp_path / "video.json"
    transcript.write_text(json.dumps({"segments": [
        {"start": 0, "end": 12, "text": "Bumrah ne kamaal kiya"},
        {"start": 10, "end": 25, "text": "ye चांडाल hai"},
        {"start": 20, "end": 40, "text": "Rohit ka sau"}]}), encoding="utf-8")
    plan = tmp_path / "plan.json"
    for start, end, found in ((0, 10, None), (20, 40, None), (0, 40, "चांडाल")):
        plan.write_text(json.dumps({"segments": [{"start": start, "end": end}]}), encoding="utf-8")
        assert _longform_slur(tmp_path / "longform.mp4", transcript) == found


def test_an_old_edit_with_a_broken_plan_does_not_stop_a_new_one(tmp_path):
    from automation.stages.finish import _longform_slur
    transcript = tmp_path / "video.json"
    transcript.write_text('{"segments": []}', encoding="utf-8")
    (tmp_path / "plan.json").write_text('{"segm', encoding="utf-8")
    assert "nobody can read" in _longform_slur(tmp_path / "longform.mp4", transcript)
