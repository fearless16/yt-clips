"""The words a clip really contains: checked timing from ASR, better text from the transcript."""

from __future__ import annotations

from pathlib import Path

from automation.artifacts import atomic_json
from utils.config import load_config



def spoken_words(video_path: str, clip_id: str, start: float, end: float, segments: list,
                 source_segments: list | None, out_dir: Path) -> tuple[list, str, str]:
    """Return ``(segments, display_text, asr_text)`` for the cut and write its speech evidence.

    Raises ``ValueError`` when the words cannot be aligned: captions need real word times.
    """
    cfg = load_config()
    from automation.speech_alignment import alignment_issues, transcribe_range, words_in_range
    from automation.transcript_words import TranscriptMismatch, transcript_words

    relevant = [s for s in segments if s["end"] > start and s["start"] < end]
    # Cue-only input needs ASR. Mixed/invalid word evidence instead
    # goes to validation so reviewed corrections cannot be overwritten.
    if not relevant or not any(s.get("words") for s in relevant):
        transcription = cfg.get("transcription", {})
        segments = transcribe_range(
            video_path, start, end,
            model_name=transcription.get("alignment_model", "medium"),
            language=transcription.get("language", "hi"),
            temp_dir=cfg.get("paths", {}).get("temp", "temp"),
            context_seconds=transcription.get("alignment_context_seconds", 2.0),
        )
    atomic_json(out_dir / f"{clip_id}_speech.json", {
        "source_range": [start, end], "segments": segments,
        "verification": "ASR estimates; listening review required",
    })
    issues = alignment_issues(segments, start, end)
    if issues:
        raise ValueError("Speech alignment held: " + "; ".join(issues))

    # Contextual ASR segments can contain speech outside the cut. SEO
    # must describe retained words, not the surrounding argument.
    asr_text = display_text = " ".join(str(w.get("word", w.get("text", ""))).strip()
                                       for w in words_in_range(segments, start, end))
    # C14: the source transcript reads far better than range ASR. Its
    # words, timed by the ASR above, drive captions and packaging; the
    # cut itself was already checked on the ASR words.
    try:
        words, evidence = transcript_words(source_segments, segments, start, end)
        text = " ".join(w["word"] for w in words)
        retimed = [{"start": start, "end": end, "text": text, "words": words}]
        issues = alignment_issues(retimed, start, end)
        if issues:  # the ASR words passed above: keep them, never lose the clip here
            raise TranscriptMismatch("Transcript words failed the timing check: " + "; ".join(issues))
        display_text, segments = text, retimed
        evidence["text_source"] = "transcript"
    except TranscriptMismatch as exc:
        evidence = {"text_source": "asr", "reason": str(exc)}
    atomic_json(out_dir / f"{clip_id}_text.json", {
        "source_range": [start, end], "text": display_text, **evidence,
        "verification": "Transcript text at ASR word times; listening review required"})
    return segments, display_text, asr_text
