"""C14: source-transcript text at ASR word times, and the local-LLM name fix."""

import json

import pytest

from automation.transcript_fix import check_fix, fix_transcript_names
from automation.transcript_words import TranscriptMismatch, transcript_text, transcript_words
from utils.config import load_config


def asr(*words):
    """ASR segment from (word, start, end) triples."""
    return [{"start": words[0][1], "end": words[-1][2], "text": " ".join(w for w, _, _ in words),
             "words": [{"word": w, "start": a, "end": b, "probability": 0.99} for w, a, b in words]}]


def cue(start, end, text):
    return {"start": start, "end": end, "text": text}


# ── transcript_words ──────────────────────────────────────────────────────────

def test_transcript_words_take_asr_times_and_keep_transcript_spelling():
    words, evidence = transcript_words(
        [cue(0, 6, "कोहली ने छक्का मारा")],
        asr(("कोहली", 0.5, 1.5), ("ने", 1.6, 2.0), ("छकका", 2.1, 3.0), ("मारा", 3.1, 4.0)), 0, 6)
    assert [w["word"] for w in words] == ["कोहली", "ने", "छक्का", "मारा"]
    assert words[0]["start"] == 0.5 and words[-1]["end"] == 4.0
    assert all(w["timing"] == "asr_letters" for w in words)
    assert evidence["coverage"] >= 0.5 and evidence["interpolated"] == 0


def test_word_asr_missed_is_interpolated_between_its_anchors_not_dropped():
    words, evidence = transcript_words(
        [cue(0, 8, "alpha bravo charlie delta")],
        asr(("alpha", 0.0, 1.0), ("charlie", 4.0, 5.0), ("delta", 5.1, 6.0)), 0, 8)
    assert [w["word"] for w in words] == ["alpha", "bravo", "charlie", "delta"]
    bravo = words[1]
    assert bravo["timing"] == "interpolated"
    assert 1.0 <= bravo["start"] < bravo["end"] <= 4.0
    assert evidence["interpolated"] == 1


def test_words_asr_skipped_without_a_gap_still_survive_in_order():
    words, _ = transcript_words(
        [cue(0, 4, "alpha bravo charlie delta echo")],
        asr(("alpha", 0.0, 1.0), ("delta", 1.0, 2.0), ("echo", 2.0, 3.0)), 0, 4)
    assert [w["word"] for w in words] == ["alpha", "bravo", "charlie", "delta", "echo"]
    for a, b in zip(words, words[1:]):
        assert a["start"] < a["end"] <= b["start"]


def test_swallowed_asr_word_is_never_an_anchor():
    words, _ = transcript_words(
        [cue(0, 14, "alpha bravo charlie delta")],
        asr(("alpha", 0.0, 1.0), ("bravo", 1.0, 11.0), ("charlie", 11.0, 12.0), ("delta", 12.0, 13.0)), 0, 14)
    bravo = words[1]
    assert bravo["word"] == "bravo" and bravo["timing"] == "interpolated"
    assert bravo["end"] - bravo["start"] < 5.0


def test_rolling_cues_are_clamped_to_the_next_cue_start():
    words, _ = transcript_words(
        [cue(0, 6, "alpha bravo charlie"), cue(3, 9, "delta echo")],
        asr(("alpha", 0.0, 1.0), ("bravo", 1.0, 2.0), ("charlie", 2.0, 3.0),
            ("delta", 3.5, 4.5), ("echo", 4.5, 5.5)), 0, 9)
    assert [w["word"] for w in words] == ["alpha", "bravo", "charlie", "delta", "echo"]


def test_unrelated_transcript_is_a_mismatch_and_falls_back_to_asr_text():
    cues = [cue(0, 6, "zebra quokka xylophone jumped")]
    segments = asr(("alpha", 0.0, 1.0), ("bravo", 1.0, 2.0), ("charlie", 2.0, 3.0))
    with pytest.raises(TranscriptMismatch):
        transcript_words(cues, segments, 0, 3)
    text, evidence = transcript_text(cues, segments, 0, 3)
    assert text == "alpha bravo charlie"
    assert evidence["text_source"] == "asr" and evidence["reason"]


def test_review_text_uses_transcript_and_is_recomputed_for_the_cut():
    from automation.editorial_planner import _review_text
    item = {"text": "chaar aur mein short run", "start": 0.0, "end": 6.0,
            "speech_segments": asr(("कोहली", 0.5, 1.5), ("ने", 1.6, 2.0), ("छकका", 2.1, 3.0), ("मारा", 3.1, 4.0))}
    text, source = _review_text(item, [cue(0, 6, "कोहली ने छक्का मारा")])
    assert (text, source) == ("कोहली ने छक्का मारा", "transcript")
    assert item["review_text_evidence"]["text_source"] == "transcript"
    assert _review_text({"text": "asr only", "start": 0, "end": 1}, None) == ("asr only", "asr")


# ── transcript_fix (local-LLM name fix) ───────────────────────────────────────

@pytest.mark.parametrize("before, after, reason", [
    # Measured on VG3Egu-Ip5Y with qwen4-35b-a3b (2026-12-06).
    ("उसने सैयद मुस्ताक अली में", "उसने सैयद मुश्ताक अली में", None),
    ("भाई प्रभु सिमरन को", "भाई प्रभसिमरन को", None),
    ("मोहसिन खान को मौका", "मोहम्मद खान को मौका", "not a sound-alike fix"),
    ("भाई प्रजुल एक बार", "भाई प्रजwal एक बार", "mixed-script word"),
    ("2028 टी20 वर्ल्ड कप", "2024 टी20 वर्ल्ड कप", "numbers changed"),
    ("क्या वाशिंगटन सुंदर", "वाशिंगटन सुंदर", "words added or removed"),
    ("सारे डब्ल्यूटीसी के मैचेस", "सारे वन डे ट्रिक्स के मैचेस", "not a sound-alike fix"),
    ("कोहली ने छक्का मारा", "Kohli hit a six", "script changed"),
    ("same line", "same line", "unchanged"),
])
def test_check_fix_accepts_only_sound_alike_respellings(before, after, reason):
    assert check_fix(before, after) == reason


class FakeAI:
    _provider, _model = "local", "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def generate_json(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return json.dumps(reply)


@pytest.mark.real_name_fix
def test_name_fix_applies_valid_fixes_and_records_rejections():
    segments = [{"text": "उसने सैयद मुस्ताक अली में"}, {"text": "मोहसिन खान को मौका"}, {"text": "  "},
                {"text": "शेन वर्न काफी पसंद"}]
    ai = FakeAI({"fixes": [{"i": 0, "text": "उसने सैयद मुश्ताक अली में"},
                           {"i": 1, "text": "मोहम्मद खान को मौका"}, {"i": 3, "text": "x"}]},
                {"fixes": [{"i": "3", "text": "शेन वार्न काफी पसंद"}]})
    segments, evidence = fix_transcript_names(segments, ai=ai, chunk_lines=2)
    assert [s["text"] for s in segments] == ["उसने सैयद मुश्ताक अली में", "मोहसिन खान को मौका", "  ",
                                             "शेन वार्न काफी पसंद"]
    assert len(evidence["applied"]) == 2 and evidence["chunks"] == 2
    assert {r["reason"] for r in evidence["rejected"]} == {"not a sound-alike fix", "line not in chunk"}
    assert all(call["thinking"] is False and call["temperature"] == 0 for call in ai.calls)
    assert "2: " not in ai.calls[0]["prompt"]  # blank lines are not sent


@pytest.mark.real_name_fix
def test_name_fix_survives_a_failed_chunk_and_stops_when_the_server_is_down():
    segments = [{"text": f"line {i}"} for i in range(5)]
    ai = FakeAI(ConnectionError("down"), {"fixes": []}, ConnectionError("down"), ConnectionError("down"))
    segments, evidence = fix_transcript_names(segments, ai=ai, chunk_lines=1)
    assert [s["text"] for s in segments] == [f"line {i}" for i in range(5)]
    assert evidence["failed_chunks"] == 3 and evidence["chunks"] == 4
    assert "in a row" in evidence["stopped"]


def test_fetch_takes_youtube_captions_first_and_fixes_them(monkeypatch):
    from automation import transcript, transcript_fix
    captions = {"segments": [{"start": 0, "end": 2, "text": "coaly hit a six"}],
                "language": "hi", "source": "youtube_api"}
    monkeypatch.setattr(transcript, "_fetch_via_youtube_data_api", lambda vid: json.loads(json.dumps(captions)))
    monkeypatch.setattr(transcript, "_fetch_via_api", lambda vid: pytest.fail("captions already found"))
    seen = []
    monkeypatch.setattr(transcript_fix, "fix_transcript_names",
                        lambda segs: (seen.append(segs) or segs, {"method": "fake"}))
    transcript.TRANSCRIPT_CACHE.clear()
    result = transcript.fetch("https://youtu.be/abcdefghijk", video_path="never-transcribed.mp4")
    assert result["source"] == "youtube_api"
    assert result["segments"][0]["text"] == "Kohli hit a six"  # spelling pass now covers youtube_api
    assert seen and result["name_fix"] == {"method": "fake"}

    monkeypatch.setattr(transcript, "_cfg_transcription", lambda: {"llm_name_fix": False})
    transcript.TRANSCRIPT_CACHE.clear()
    assert "name_fix" not in transcript.fetch("https://youtu.be/abcdefghijk")


# ── export: captions and packaging get transcript text, the cut keeps ASR ─────

def test_export_uses_transcript_words_for_captions_and_keeps_asr_edit_script(tmp_path, monkeypatch):
    import export
    monkeypatch.setitem(load_config()["export"], "composition", "portrait-caption-v1")
    monkeypatch.setitem(load_config(), "paths", {**load_config()["paths"], "shorts": str(tmp_path / "shorts")})
    monkeypatch.setitem(load_config(), "export", {**load_config()["export"], "max_workers": 1,
        "captions": {"enabled": True, "require_word_timing": True}})
    monkeypatch.setattr(export, "analyze_clip", lambda *a, **k: {
        "export_strategy": {}, "layout": {"layout_type": "solo"}})
    monkeypatch.setattr(export, "get_best_encoder", lambda: "libx264")
    monkeypatch.setattr(export, "validate_av_sync", lambda *a: True)
    captured = {}

    def render(source, start, end, output, *args, **kwargs):
        from pathlib import Path
        captured["segments"] = kwargs["transcript_segments"]
        Path(output).write_bytes(b"encoded test fixture")
        return output

    monkeypatch.setattr(export, "export_clip", render)
    heard = ["कोहली", "ने", "छकका", "मारा", "और", "जीत"]
    words = [(w, round(10.25 + i * 1.75, 3), round(10.25 + (i + 1) * 1.75, 3)) for i, w in enumerate(heard)]
    monkeypatch.setattr("automation.speech_alignment.transcribe_range", lambda *a, **k: asr(*words))
    path = tmp_path / "video.json"
    path.write_text(json.dumps({"segments": [cue(10.25, 20.75, "कोहली ने छक्का मारा और इंडिया जीत")]},
                               ensure_ascii=False), encoding="utf-8")
    outputs = export.export_all({"clip1": {"start_sec": 10.25, "end_sec": 20.75, "text": "proposal"}},
                                "source.mp4", transcript_path=str(path), generate_seo=False)
    edit = json.loads(outputs[0].with_name("clip1_edit.json").read_text(encoding="utf-8"))
    text = json.loads(outputs[0].with_name("clip1_text.json").read_text(encoding="utf-8"))
    assert edit["text"] == "कोहली ने छकका मारा और जीत"  # the cut's ASR words
    assert edit["display_text"] == text["text"] == "कोहली ने छक्का मारा और इंडिया जीत"
    # ASR left no gap for "इंडिया": it shares the span ASR gave "और" (17.25-19.0).
    assert text["text_source"] == "transcript" and text["interpolated"] == 2
    caption_words = captured["segments"][0]["words"]
    shared = [w for w in caption_words if w["word"] in ("और", "इंडिया")]
    assert all(17.25 <= w["start"] < w["end"] <= 19.0 for w in shared)
    assert [w["word"] for w in caption_words] == "कोहली ने छक्का मारा और इंडिया जीत".split()
    assert caption_words[0]["start"] == 10.25 and caption_words[-1]["end"] == 20.75


def test_fix_cli_keeps_the_first_original_as_backup(tmp_path):
    from automation.transcript_fix import main
    path = tmp_path / "video.json"
    original = {"segments": [{"start": 0, "end": 1, "text": "original"}], "source": "youtube_api"}
    path.write_text(json.dumps(original), encoding="utf-8")
    assert main([str(path)]) == 0
    assert main([str(path)]) == 0  # already fixed: no second pass
    assert main([str(path), "--force"]) == 0
    assert json.loads((tmp_path / "video.json.bak").read_text(encoding="utf-8")) == original
    assert "name_fix" in json.loads(path.read_text(encoding="utf-8"))


def test_youtube_profanity_mask_never_becomes_caption_words():
    words, _ = transcript_words(
        [cue(0, 6, "कोहली ने [ __ ] मारा")],
        asr(("कोहली", 0.5, 1.5), ("ने", 1.6, 2.0), ("मारा", 3.1, 4.0)), 0, 6)
    assert [w["word"] for w in words] == ["कोहली", "ने", "मारा"]


def test_a_name_asr_split_across_a_pause_does_not_swallow_the_pause():
    # Run 41de83aa: "जॉर्जी" matched "जोर" and, after a silence, "जी"; the 5.4 s "word" lost the clip.
    from automation.speech_alignment import alignment_issues
    words, _ = transcript_words(
        [cue(0, 8, "जॉर्जी नाम के चांडाल")],
        asr(("जोर", 0.1, 4.0), ("जी", 5.2, 5.5), ("नाम", 5.5, 5.8), ("के", 5.8, 6.0), ("चान्डाल", 6.0, 7.5)), 0, 8)
    assert words[0]["word"] == "जॉर्जी" and words[0]["end"] <= 4.0
    assert alignment_issues([{"start": 0, "end": 8, "words": words}], 0, 8) == []
