import pytest
from unittest.mock import patch
from pathlib import Path
import json


def test_decode_whisper_output_accepts_valid_utf8():
    from transcribe import decode_whisper_output

    payload = json.dumps(
        {"transcription": [{"offsets": {"from": 0, "to": 500}, "text": "नमस्कार"}]},
        ensure_ascii=False,
    ).encode("utf-8")
    data, warnings = decode_whisper_output(payload)
    assert warnings == []
    assert data["transcription"][0]["text"] == "नमस्कार"


def test_decode_whisper_output_survives_truncated_multibyte():
    """whisper.cpp's JSON writer can cut a multibyte char mid-sequence when a
    token crosses an internal boundary; strict decoding must not fall back to
    cp1252/latin-1 (which silently destroys Devanagari into mojibake)."""
    from transcribe import decode_whisper_output

    # Truncate ONE trailing byte of the last multibyte char ("ो") while the
    # surrounding JSON structure stays intact.
    doc_prefix = (
        '{"transcription": [{"offsets": {"from": 0, "to": 500}, "text": "'
    ).encode("ascii")
    broken = doc_prefix + "नमस्कार तो".encode("utf-8")[:-1] + b'"}]}'
    data, warnings = decode_whisper_output(broken)
    assert any("utf-8" in w.lower() for w in warnings)
    assert data["transcription"][0]["text"].startswith("नमस्कार")


def test_decode_whisper_output_never_falls_back_to_single_byte_codecs():
    from transcribe import decode_whisper_output

    raw = b'{"transcription": [{"text": "\xe0\xa4\x95\xe0\xa4"}]}'  # cut char
    try:
        data, warnings = decode_whisper_output(raw)
    except ValueError:
        return  # hard failure is acceptable; silent mojibake is not
    assert "\xfffd" not in json.dumps(data, ensure_ascii=False)
    assert any("utf-8" in w.lower() for w in warnings)

from transcribe import correct_segments_with_llm, transcribe
from automation.transcript import fetch

@pytest.mark.real_name_fix
def test_correct_segments_with_llm_success():
    """Whisper backup path: the same validated local-LLM name fix as captions."""
    mock_segments = [
        {"start": 0.0, "end": 2.0, "text": "kohly hit a six"},
        {"start": 2.0, "end": 4.0, "text": "bumra bowled a fast delivery"}
    ]
    with patch("utils.ai_client.AIClient") as MockAIClient:
        instance = MockAIClient.return_value
        instance.generate_json.return_value = json.dumps({"fixes": [
            {"i": 0, "text": "Kohli hit a six"}, {"i": 1, "text": "Bumrah bowled a fast delivery"}]})

        corrected = correct_segments_with_llm(mock_segments)
        assert corrected[0]["text"] == "Kohli hit a six"
        assert corrected[1]["text"] == "Bumrah bowled a fast delivery"
        assert instance.generate_json.call_args.kwargs["thinking"] is False


@pytest.mark.real_name_fix
def test_correct_segments_with_llm_failure_recovery():
    mock_segments = [
        {"start": 0.0, "end": 2.0, "text": "kohly hit a six"}
    ]
    with patch("utils.ai_client.AIClient") as MockAIClient:
        instance = MockAIClient.return_value
        instance.generate_json.side_effect = Exception("API error")

        corrected = correct_segments_with_llm(mock_segments)
        assert corrected[0]["text"] == "kohly hit a six"

def _fake_asr(monkeypatch, segments=None, backend="rocm", language="hi", error=None):
    """Stub the audio extract and whisper.cpp run; the real CLI never starts in unit tests."""
    import transcribe
    from utils import whisper_cpp
    seen = {}

    def run(wav, **kwargs):
        seen.update(kwargs, wav=wav)
        if error:
            raise error
        return {"segments": segments or [], "language": language, "backend": backend, "model": "ggml-x.bin"}

    monkeypatch.setattr(whisper_cpp, "run_whisper_cli", run)
    monkeypatch.setattr(transcribe, "_extract_audio", lambda video, wav: Path(wav).write_bytes(b"wav"))
    monkeypatch.setattr(transcribe, "correct_segments_with_llm", lambda x: x)
    return seen


def test_cricket_terms_substitution(tmp_path, monkeypatch):
    output_file = tmp_path / "transcript.json"
    _fake_asr(monkeypatch, [{"start": 0.0, "end": 2.0, "text": "coaly and bumra and sky did well", "words": []}])

    transcribe("mock_video.mp4", str(output_file))

    data = json.loads(output_file.read_text(encoding="utf-8"))
    # "sky" is intentionally NOT uppercased: ordinary English word (false-positive guard).
    assert data["segments"][0]["text"] == "Kohli and Bumrah and sky did well"
    assert data["source"] == "whisper-rocm"
    assert data["language"] == "hi"


def test_transcribe_passes_configured_model_language_and_beam(tmp_path, monkeypatch):
    import transcribe as module
    seen = _fake_asr(monkeypatch, [{"start": 0, "end": 1, "text": "x", "words": []}])
    monkeypatch.setattr(module, "load_config", lambda: {"paths": {"temp": str(tmp_path)},
                                        "transcription": {"model": "large-v3-turbo", "language": "hi",
                                                          "beam_size": 3, "processors": 2}})
    module.transcribe("v.mp4", str(tmp_path / "t.json"))
    assert (seen["model_name"], seen["language"], seen["beam_size"], seen["processors"]) == ("large-v3-turbo", "hi", 3, 2)


def test_transcribe_failure_raises_real_reason_and_writes_nothing(tmp_path, monkeypatch):
    from utils.whisper_cpp import WhisperCppError
    out = tmp_path / "t.json"
    _fake_asr(monkeypatch, error=WhisperCppError("whisper-cli exited 3: HIP error: out of memory"))
    with pytest.raises(WhisperCppError, match="out of memory"):
        transcribe("v.mp4", str(out))
    assert not out.exists()


def test_transcribe_never_imports_faster_whisper(tmp_path, monkeypatch):
    import sys
    _fake_asr(monkeypatch, [{"start": 0, "end": 1, "text": "x", "words": []}])
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # any import now raises ImportError
    transcribe("v.mp4", str(tmp_path / "t.json"))


def test_fetch_unified_path_fallback(tmp_path, monkeypatch):
    video_path = tmp_path / "test_video.mp4"
    video_path.write_bytes(b"dummy video content")
    output_path = tmp_path / "fetched_transcript.json"

    from automation.transcript import TRANSCRIPT_CACHE
    TRANSCRIPT_CACHE.clear()
    _fake_asr(monkeypatch, [{"start": 1.0, "end": 3.0, "text": "local transcription text", "words": []}], language="en")

    with patch("automation.transcript._fetch_via_youtube_data_api", return_value=None),          patch("automation.transcript._fetch_via_api", return_value=None),          patch("automation.transcript._fetch_via_ytdlp", return_value=None):
        res = fetch("https://www.youtube.com/watch?v=12345678901",
                    output_path=str(output_path), video_path=str(video_path))

    assert res["source"] == "local_whisper"
    assert res["segments"][0]["text"] == "local transcription text"
    assert output_path.exists()
