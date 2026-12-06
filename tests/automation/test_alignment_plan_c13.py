"""C13 regressions: whisper.cpp short-window speech loss must not zero a run.

Found in run 64af9b5f (RcwjmWblA-U): turbo on a +/-3 s window skipped the
opening line, the planner fell back to `small`, boundary review saw small's
worse words and rejected them as garbled, and 12 good proposals became 0.
Only the ASR and provider boundaries are substituted.
"""

import json
from unittest.mock import Mock

from automation import editorial_planner as planner
from automation.speech_alignment import align_candidate, alignment_plan, caption_coverage


def words(tokens, start=10.0, step=0.5):
    return [{"start": start+i*step, "end": start+i*step+.4, "word": t, "probability": .95}
            for i, t in enumerate(tokens)]


SPEECH = "rohit sharma jaise hi aaya na to vo baahubali bana hua hai yaar".split()


def config(retry=15.0):
    transcription = {"alignment_model": "large-v3-turbo", "alignment_fallback_model": "small",
                     "alignment_context_seconds": 2.0, "language": "hi"}
    if retry is not None:
        transcription["alignment_retry_context_seconds"] = retry
    return {"transcription": transcription,
            "clip_selection": {"output_min_duration": 1, "output_max_duration": 38,
                               "alignment_max_boundary_shift": 3}}


def candidate():
    return {"start": 10.0, "end": 16.5, "text": " ".join(SPEECH),
            "opening_phrase": "rohit sharma jaise", "closing_phrase": "hua hai yaar"}


def test_plan_widens_the_primary_window_before_changing_model():
    assert alignment_plan(config()) == [("large-v3-turbo", 3.0), ("large-v3-turbo", 15.0), ("small", 3.0)]
    assert alignment_plan(config(retry=None)) == [("large-v3-turbo", 3.0), ("small", 3.0)]
    assert alignment_plan(config(retry=1.0)) == [("large-v3-turbo", 3.0), ("small", 3.0)]  # not wider


def test_wide_window_retry_recovers_a_skipped_opening(tmp_path, monkeypatch):
    skipped = [{"words": words(SPEECH[5:], start=12.5)}]  # opening line dropped
    full = [{"words": words(SPEECH)}]
    asr = Mock(side_effect=[skipped, full])
    monkeypatch.setattr("automation.speech_alignment.transcribe_range", asr)
    result = align_candidate("source.mp4", candidate(), config(), tmp_path, allow_boundary_review=True)
    assert [(c.kwargs["model_name"], c.kwargs["context_seconds"]) for c in asr.call_args_list] == \
        [("large-v3-turbo", 3.0), ("large-v3-turbo", 15.0)]
    assert not result.get("boundary_review_required")
    assert result["text"].startswith("rohit sharma jaise")
    assert result["alignment_attempts"][-1] == {**result["alignment_attempts"][-1], "model": "large-v3-turbo",
                                                "context": 15.0, "issues": []}


def test_boundary_review_sees_the_best_covering_attempt_not_the_last(tmp_path, monkeypatch):
    # No attempt matches the quoted anchors, so editorial repair is needed.
    item = {**candidate(), "opening_phrase": "quoted wording differs", "closing_phrase": "also differs here"}
    good = [{"words": words(SPEECH)}]
    weak = [{"words": words(["garbled", "bits"], start=11)}]
    monkeypatch.setattr("automation.speech_alignment.transcribe_range", Mock(side_effect=[good, weak, weak]))
    result = align_candidate("source.mp4", item, config(), tmp_path, allow_boundary_review=True)
    assert result["boundary_review_required"] is True
    assert [w["word"] for w in result["boundary_words"]] == SPEECH
    assert result["boundary_evidence"]["model"] == "large-v3-turbo"
    assert result["boundary_evidence"]["context"] == 3.0
    assert len(result["alignment_attempts"]) == 3


def test_caption_coverage_orders_attempts_by_heard_speech():
    caption = " ".join(SPEECH)
    assert caption_coverage(caption, words(SPEECH)) == 1.0
    assert caption_coverage(caption, words(SPEECH[5:])) < caption_coverage(caption, words(SPEECH[1:]))
    assert caption_coverage("", words(SPEECH)) == 0.0


def test_boundary_prompt_payload_states_the_enforced_duration_bounds(tmp_path):
    aligned = [{"boundary_review_required": True, "proposed_source_range": [10, 20],
                "opening_phrase": "a", "closing_phrase": "b", "boundary_words": words(SPEECH),
                "speech_segments": [{"words": words(SPEECH)}]}]
    requests = Mock()
    requests.ask.return_value = {"cuts": [], "rejected": []}
    cfg = {"clip_selection": {"output_min_duration": 10, "output_max_duration": 38,
                              "alignment_max_boundary_shift": 3}}
    assert planner._repair_boundaries(aligned, requests, cfg, {"alignment_holds": []}) == []
    payload = requests.ask.call_args.args[1]
    assert payload["duration_bounds_seconds"] == [10.0, 38.0]
    assert payload["max_edge_shift_seconds"] == 3.0
    assert "duration_bounds_seconds" in planner._BOUNDARIES


def test_speech_recovery_continues_the_plan_instead_of_being_dead(tmp_path, monkeypatch):
    original = {"start": 10, "end": 20, "source_cue_ids": [1]}
    rejection = {"rejected": [{"candidate_id": 1, "reason": "Garbled ASR"}]}
    align = Mock(side_effect=ValueError("still bad"))
    monkeypatch.setattr(planner, "align_candidate", align)
    aligned = [{**original, "alignment_attempts": [{"model": "large-v3-turbo", "context": 3.0}]}]
    planner._recover_speech_rejections(rejection, aligned, [original], "s", config(), tmp_path, {})
    assert align.call_args.kwargs["plan"] == [("large-v3-turbo", 15.0), ("small", 3.0)]
    align.reset_mock()
    exhausted = [{**original, "alignment_attempts": [{"model": "large-v3-turbo", "context": 3.0},
                                                     {"model": "large-v3-turbo", "context": 15.0},
                                                     {"model": "small", "context": 3.0}]}]
    planner._recover_speech_rejections(rejection, exhausted, [original], "s", config(), tmp_path, {})
    align.assert_not_called()


def _curate(tmp_path, monkeypatch, responses, align, candidates, max_alignment=8):
    from tests.automation.test_transcript_curation import config as base, material, proposal
    cfg = base()
    cfg["clip_selection"]["editorial"]["max_alignment_candidates"] = max_alignment
    ai = Mock()
    ai.generate_json.side_effect = [json.dumps(r) for r in responses]
    monkeypatch.setattr(planner, "_get_ai", lambda: ai)
    monkeypatch.setattr(planner, "align_candidate", align)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"stable source identity")
    context = {}
    result = planner.curate_clips(material(), candidates, str(source), cfg, context, tmp_path / "c.json")
    return result, context, proposal


def test_proposals_lost_in_alignment_route_heuristic_drafts_to_the_owner(tmp_path, monkeypatch):
    from tests.automation.test_transcript_curation import proposal

    def align(video, item, cfg, cache, **kwargs):
        if item.get("opening_phrase"):
            raise ValueError("Speech alignment unresolved: anchor missing")
        return {**item, "speech_segments": [], "alignment_attempts": []}

    heuristic = [{"start": 100.0, "end": 115.0, "text": "loud window", "final_score": 80}]
    result, context, _ = _curate(tmp_path, monkeypatch,
        [{"proposals": [proposal(0)]}, {"proposals": [proposal(1)]}], align, heuristic)
    assert len(result) == 1
    assert result[0]["completeness"]["method"] == "heuristic_fallback"  # owner-only, never auto
    assert context["editorial_decision"]["fallback"]["trigger"] == "proposals_lost_in_alignment"
    assert context["selection_summary"]["status"] == "HEURISTIC_DRAFTS"


def test_budget_exhausted_proposals_are_recorded_not_silently_dropped(tmp_path, monkeypatch):
    from tests.automation.test_transcript_curation import proposal
    align = Mock(side_effect=ValueError("Speech alignment unresolved: x"))
    result, context, _ = _curate(tmp_path, monkeypatch,
        [{"proposals": [proposal(i) for i in range(3)]}, {"proposals": [proposal(3)]}],
        align, [], max_alignment=1)
    holds = context["editorial_decision"]["alignment_holds"]
    assert align.call_count == 1
    assert sum("budget exhausted" in h["reason"] for h in holds) == 3


def test_editorial_nothing_good_with_holds_is_an_empty_run_not_review(tmp_path, monkeypatch):
    from tests.automation.test_transcript_curation import proposal

    def align(video, item, cfg, cache, **kwargs):
        if item["source_cue_ids"][0] == 0:
            raise ValueError("Speech alignment unresolved: x")
        return {**item, "alignment_attempts": [{"model": "medium", "context": 3.0}]}

    reject = {"selected": [], "reserves": [], "rejected": [{"candidate_id": 1, "reason": "No payoff"}]}
    result, context, _ = _curate(tmp_path, monkeypatch,
        [{"proposals": [proposal(0), proposal(1)]}, reject, {"proposals": []}], align, [])
    assert result == []
    assert context["editorial_decision"]["alignment_holds"]
    assert context["selection_summary"]["status"] == "NO_PUBLISHABLE_CANDIDATES"


def _pending(n):
    return [{"boundary_review_required": True, "proposed_source_range": [10, 16.5],
             "opening_phrase": "a", "closing_phrase": "b", "boundary_words": words(SPEECH),
             "speech_segments": [{"words": words(SPEECH)}], "source_cue_ids": [7+i, 8+i]}
            for i in range(n)]


def test_boundary_rejections_and_omissions_are_recorded_not_silently_dropped():
    # 64af9b5f: 5 of 6 proposals rejected in boundary review, only 1 hold recorded.
    requests = Mock()
    requests.ask.return_value = {"cuts": [], "rejected": [
        {"candidate_id": 1, "reason": "unintelligible ASR"}, 2]}
    decision = {"alignment_holds": []}
    assert planner._repair_boundaries(_pending(3), requests, config(), decision) == []
    holds = {h["candidate_id"]: h for h in decision["alignment_holds"]}
    assert holds[1]["reason"] == "Boundary review rejected: unintelligible ASR"
    assert holds[1]["cue_range"] == [7, 8]
    assert holds[2]["reason"] == "Boundary review rejected: no reason given"
    assert holds[3]["reason"] == "Boundary review returned no cut or rejection"
    assert len(decision["alignment_holds"]) == 3


def test_invalid_edit_is_recorded_once_not_twice():
    requests = Mock()
    requests.ask.return_value = {"cuts": [{"candidate_id": 1, "first_word_id": 0,
                                           "last_word_id": 99, "reason": "x"}], "rejected": [1]}
    decision = {"alignment_holds": []}
    planner._repair_boundaries(_pending(1), requests, config(), decision)
    assert [h["reason"] for h in decision["alignment_holds"]] == ["Invalid word-ID boundary edit"]


def test_boundary_prompt_is_a_cut_edit_not_a_cricket_content_gate():
    # 64af9b5f rejected banter as "off-topic ... no clear cricket setup/payoff".
    prompt = planner._BOUNDARIES
    assert "Repair cricket" not in prompt
    assert "never reject a candidate for its content or topic" in prompt
    assert "banter" in prompt and "Answer EVERY candidate" in prompt


def test_ffmpeg_failure_becomes_a_runtime_error_per_clip(tmp_path, monkeypatch):
    import subprocess
    import pytest
    from automation import speech_alignment
    def fail(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd, stderr=b"moov atom not found")
    monkeypatch.setattr(speech_alignment.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="moov atom not found"):
        speech_alignment.transcribe_range("x.mp4", 10, 20, temp_dir=str(tmp_path))
    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 180)
    monkeypatch.setattr(speech_alignment.subprocess, "run", slow)
    with pytest.raises(RuntimeError, match="timed out"):
        speech_alignment.transcribe_range("x.mp4", 10, 20, temp_dir=str(tmp_path))


def test_ffmpeg_failure_on_one_range_holds_that_proposal_only(tmp_path, monkeypatch):
    import subprocess
    from automation import speech_alignment
    def fail(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd, stderr=b"decode error")
    monkeypatch.setattr(speech_alignment.subprocess, "run", fail)
    import pytest
    with pytest.raises(ValueError, match="Speech alignment unresolved: ffmpeg audio extraction failed"):
        align_candidate("source.mp4", candidate(), config(), tmp_path, allow_boundary_review=True)
