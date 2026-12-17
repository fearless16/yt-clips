"""Source-bound editing regressions; synthetic evidence is not audience validation."""

import json
import subprocess
from pathlib import Path

import pytest

from automation.clip_selection import pipeline
from utils.config import load_config


def words():
    return [
        {"start": 1.0, "end": 1.2, "word": "India", "probability": .99},
        {"start": 1.3, "end": 4.9, "word": "win!", "probability": .98},
        {"start": 5.0, "end": 5.2, "word": "Bumrah", "probability": .97},
        {"start": 5.3, "end": 6.0, "word": "brilliant.", "probability": .96},
    ]


def test_pause_split_preserves_word_evidence_and_never_bisects_word():
    evidence = words()
    result = pipeline._split_segments_on_pauses(
        [{"start": 0, "end": 7, "text": "India win! Bumrah brilliant.", "words": evidence}],
        max_block_seconds=3)
    assert [word for part in result for word in part["words"]] == evidence
    for part in result:
        assert part["start"] <= part["words"][0]["start"]
        assert part["end"] >= part["words"][-1]["end"]


def test_sentence_split_follows_word_punctuation_not_segment_token_ratios():
    evidence = words()
    # Text intentionally disagrees in token count: timing must follow word evidence.
    result = pipeline._prepare_complete_thoughts([{
        "start": 0, "end": 7, "text": "India win by a huge margin! Bumrah brilliant.",
        "words": evidence,
    }])
    assert result[0]["text"] == "India win!"
    assert result[0]["words"] == evidence[:2]
    assert result[0]["end"] <= result[1]["start"]
    assert result[0]["end"] >= 4.9
    assert result[1]["start"] <= 5.0
    assert all(part["boundary_method"] == "source_words" for part in result)


def test_pause_boundaries_are_not_merged_away():
    evidence = [
        {"start": 0, "end": 1, "word": "India"},
        {"start": 3, "end": 4, "word": "Bumrah"},
    ]
    split = pipeline._split_segments_on_pauses([
        {"start": 0, "end": 4, "text": "India Bumrah", "words": evidence}])
    prepared = pipeline._prepare_complete_thoughts(split)
    assert len(prepared) == 2
    assert all(part["boundary_method"] == "source_words" for part in prepared)


@pytest.mark.parametrize("limit", [0, -1])
def test_zero_discovery_budget_returns_nothing(limit):
    assert pipeline._select_diverse_windows([
        {"start": 0, "end": 10, "text": "India win", "score": 10}], limit) == []


def test_discovery_budget_keeps_quiet_late_alternative():
    windows = [{"start": i * 25, "end": i * 25 + 10, "text": str(i), "score": 100-i}
               for i in range(12)]
    windows.append({"start": 3600, "end": 3620, "text": "quiet analysis", "score": 1})
    result = pipeline._select_diverse_windows(windows, 4)
    assert windows[-1] in result
    assert len(result) == 4


def candidate(start, score=60, text="India win the cricket match!"):
    return {"start": start, "end": start+10, "text": text, "final_score": score, "agent_scores": {}}












@pytest.mark.parametrize("failure", ["extract", "read", "success"])
def test_rms_scratch_is_unique_and_removed_on_every_exit(tmp_path, monkeypatch, failure):
    monkeypatch.setitem(load_config()["paths"], "temp", str(tmp_path))
    unrelated = tmp_path / "audio_analysis.wav"
    unrelated.write_bytes(b"existing user scratch")
    captured = []

    def extract(cmd, **kwargs):
        path = Path(cmd[-1])
        captured.append(path)
        if failure == "success":
            import wave
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(b"\0\0" * 16000)
        else:
            path.write_bytes(b"partial")
        return subprocess.CompletedProcess(cmd, 1 if failure == "extract" else 0, "", "failed")

    monkeypatch.setattr(subprocess, "run", extract)
    pipeline._extract_audio_rms("source.mp4")
    assert captured[0] != unrelated
    assert not captured[0].exists()
    assert unrelated.read_bytes() == b"existing user scratch"
    assert list(tmp_path.iterdir()) == [unrelated]


def test_candidate_window_retains_cue_identity_and_word_provenance():
    thoughts = [{"start": 0, "end": 12, "text": "India score six runs in the cricket match.",
                 "score": 4, "words": words(), "source_cue_ids": [8], "boundary_method": "source_words"}]
    result = pipeline._build_livestream_windows(thoughts, 10, 30)
    assert result[0]["source_cue_ids"] == [8]
    assert result[0]["boundary_method"] == "source_words"
    assert result[0]["words"] == words()
    assert result[0]["complete_thought"] is None


def test_merging_cues_preserves_all_source_ids():
    result = pipeline._merge_caption_fragments([
        {"start": 0, "end": 2, "text": "India", "source_cue_ids": [1]},
        {"start": 2, "end": 4, "text": "win!", "source_cue_ids": [2]},
    ])
    assert result[0]["source_cue_ids"] == [1, 2]


@pytest.mark.parametrize("bounds", [(float("nan"), 4), (1, float("inf")), (-1, 4), (3, 2)])
def test_invalid_word_evidence_is_not_silently_replaced_by_partial_evidence(bounds):
    evidence = words() + [{"start": bounds[0], "end": bounds[1], "word": "invalid"}]
    with pytest.raises(ValueError, match="word"):
        pipeline._split_segments_on_pauses([
            {"start": 0, "end": 10, "text": "India win", "words": evidence}])


def test_actual_word_overlap_is_never_hidden_by_midpoint_cut():
    evidence = [{"start": 0, "end": 3, "word": "India!"},
                {"start": 2, "end": 4, "word": "win!"}]
    with pytest.raises(ValueError, match="word"):
        pipeline._prepare_complete_thoughts([
            {"start": 0, "end": 4, "text": "India! win!", "words": evidence}])






def test_evidence_retains_boundary_identity_and_ai_rejection(tmp_path):
    from automation.editorial_evidence import write_discovery_evidence
    transcript = tmp_path / "speech.json"
    transcript.write_text("[]")
    proposals = [{**candidate(0), "source_cue_ids": [7], "boundary_method": "source_words"}, candidate(20)]
    decision = {"considered_windows": [[0, 10], [20, 30]],
                "response": {"selected": [], "rejected": [{"candidate_id": 1, "reason": "payoff outside cut"}]}}
    path = write_discovery_evidence(str(tmp_path / "clips.yaml"), {"duration": 30}, str(transcript),
                                    [], proposals, [], decision)
    evidence = json.loads(path.read_text())
    assert evidence["candidates"][0]["source_cue_ids"] == [7]
    assert evidence["candidates"][0]["boundary_method"] == "source_words"
    assert evidence["candidates"][0]["editorial_rejection"] == "payoff outside cut"


def test_words_outside_parent_cue_are_not_clamped_into_clipped_speech():
    with pytest.raises(ValueError, match="word"):
        pipeline._split_segments_on_pauses([{
            "start": 2, "end": 5, "text": "India win", "words": words()}])










# --- H1: the four habit-loop beats are recorded (advisory; no clip is dropped) ---

def _beat_words():
    spoken = [("India", 10.0), ("ne", 10.5), ("toss", 10.9), ("jeeta", 11.4), ("Kya", 12.5), ("Bumrah", 12.9),
              ("khelega", 13.5), ("Haan", 15.0), ("Bumrah", 15.4), ("khelega", 15.9), ("Aur", 17.0), ("wo", 17.4),
              ("match", 17.7), ("jitayega", 18.3)]
    return [{"word": w, "start": s, "end": s + (1.5 if w == "jitayega" else .4), "probability": .99}
            for w, s in spoken]


def _beats(**over):
    raw = {"cue": "India ne toss jeeta", "craving": "Will Bumrah play?",
           "response": "Haan Bumrah khelega", "reward": "match jitayega"}
    raw.update(over)
    return raw


def _read(raw):
    from automation.beats import read_beats
    return read_beats(raw, _beat_words(), 10.0, 20.0)


def test_all_four_beats_in_place_has_no_flags():
    beats = _read(_beats())
    assert beats["flags"] == [] and beats["complete"] is True
    assert beats["craving"] == "Will Bumrah play?"


def test_cue_must_open_inside_the_first_two_seconds():
    assert "cue_late" in _read(_beats(cue="Kya Bumrah khelega"))["flags"]


def test_reward_must_land_in_the_last_second_and_a_half():
    beats = _read(_beats(response="Kya Bumrah khelega", reward="Haan Bumrah khelega"))
    assert beats["flags"] == ["reward_early"] and beats["complete"] is False


def test_a_quote_not_in_the_transcript_is_flagged():
    assert "not_quoted:reward" in _read(_beats(reward="Rohit ne century maari"))["flags"]


def test_beats_out_of_order_are_flagged():
    assert "out_of_order" in _read(_beats(cue="match jitayega", response="India ne toss jeeta"))["flags"]


def test_missing_beat_and_long_craving_are_flagged():
    raw = _beats(craving="one two three four five six seven eight nine ten eleven twelve thirteen")
    assert "craving_too_long" in _read(raw)["flags"]
    del raw["reward"]
    assert "missing_reward" in _read(raw)["flags"]


@pytest.mark.parametrize("broken", ["no_words", "word_without_start"])
def test_beats_without_word_times_never_count_as_a_closed_loop(broken):
    from automation.beats import read_beats
    text = " ".join(w["word"] for w in _beat_words())
    words = [] if broken == "no_words" else _beat_words()
    if words:
        words[0]["start"] = None  # used to crash _finalize and send the whole pick to the fallback
    beats = read_beats(_beats(), words, 10.0, 20.0, text)
    assert "untimed:cue" in beats["flags"] and beats["complete"] is False


@pytest.mark.parametrize("raw", [None, "", [], {}])
def test_an_old_answer_without_beats_still_works(raw):
    assert _read(raw) is None


def test_proposal_keeps_raw_beats_and_old_answers_still_parse():
    from automation.editorial_planner import _proposal
    script = "India ne toss jeeta. Kya Bumrah khelega?"
    raw = {"start_cue_id": 0, "end_cue_id": 0, "opening_phrase": "India ne toss", "closing_phrase": "Bumrah khelega",
           "score": 80, "reason": "setup and payoff"}
    cues = [{"start": 10, "end": 20, "text": script}]
    config = load_config()
    assert _proposal(raw, cues, {0}, config)["beats"] is None
    assert _proposal({**raw, "beats": _beats()}, cues, {0}, config)["beats"] == _beats()


def test_final_review_evaluates_beats_against_the_cut_and_never_drops_the_clip():
    from automation.editorial_planner import _finalize
    item = {"start": 10.0, "end": 20.0, "text": "India ne toss jeeta", "beats": _beats(reward="Rohit ne century maari"),
            "speech_segments": [{"start": 10, "end": 20, "words": _beat_words()}]}
    answer = {"selected": [{"candidate_id": 1, "score": 90, "complete_thought": True, "reason": "ok"}], "rejected": []}
    selected, _ = _finalize(answer, [item], 3, {})
    assert len(selected) == 1 and selected[0]["beats"]["flags"] == ["not_quoted:reward"]
    answer["selected"][0]["beats"] = _beats()  # the reviewer's own beats win
    selected, _ = _finalize(answer, [item], 3, {})
    assert selected[0]["beats"]["complete"] is True


def test_editorial_json_stores_the_beats_of_each_selected_clip(tmp_path):
    from automation.editorial_evidence import write_discovery_evidence
    transcript = tmp_path / "t.json"
    transcript.write_text("[]", encoding="utf-8")
    cue = {"start": 10.0, "end": 20.0, "text": "India ne toss jeeta"}
    picked = {**cue, "beats": {"cue": "India", "flags": [], "complete": True}}
    path = write_discovery_evidence(str(tmp_path / "out"), {"duration": 30}, str(transcript), [cue], [picked], [picked])
    assert json.loads(path.read_text(encoding="utf-8"))["selected"][0]["beats"]["complete"] is True


def test_the_highlights_file_carries_the_beats_export_reads_it_from(tmp_path):
    """Export and SEO get `info` from video.yaml, not from the curation json: no beats there, no craving on the cover."""
    import yaml
    video = tmp_path / "video.mp4"
    video.write_bytes(b"x")
    beats = {"cue": "India", "craving": "Will India win?", "complete": True, "flags": []}
    clip = {"start": 10.0, "end": 30.0, "text": "India ne toss jeeta", "speech_segments": []}
    out = tmp_path / "video.yaml"
    pipeline._write_highlights(str(out), [{**clip, "beats": beats}, {**clip, "start": 40.0, "end": 60.0}], [],
                               str(video), {})
    saved = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert saved["clip1"]["beats"] == beats
    assert "beats" not in saved["clip2"]
