"""Local word-timestamp ASR for shortlisted source ranges, not guessed cue timing."""

import subprocess
import math
import tempfile
import threading
import copy
import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path

from utils import whisper_cpp

log = logging.getLogger(__name__)
_LOCK = threading.Lock()  # one GPU: serialize whisper-cli runs
# whisper.cpp is the only engine. max_context=0 decodes each range independently (no
# previous-text conditioning), which reduced degenerate/zero-length words in the recorded
# fast-Hindi failure. These are decoding options, not timing repair. The dict feeds the
# cache identity, so timings from any other engine/option set are never reused.
# word_times: the engine's own word times were up to 3 s early (words placed in silence);
# edges now come from its attention (DTW) and the audio, see automation/word_timing.py.
ASR_DECODING = {"engine": "whisper.cpp", "max_context": 0, "word_segments": "ml1-sow",
                "word_times": "dtw+loudness-v2"}


def _fingerprint(video_path):
    path = Path(video_path).resolve()
    try:
        stat = path.stat()
        return [str(path), stat.st_size, stat.st_mtime_ns]
    except OSError:
        return [str(path), None, None]


def _anchor_key(text):
    """Script-neutral key: Devanagari is romanised so caption Hinglish and
    Whisper Devanagari compare on the same alphabet."""
    from utils.devanagari import to_roman
    text = to_roman(unicodedata.normalize("NFKC", str(text)))
    return "".join(c for c in text.casefold() if c.isalnum())


# Below this similarity a phrase is not the quoted speech; above it, a
# different transliteration of the same words (e.g. "bhai"/"bhaai").
ANCHOR_MIN_SIMILARITY = 0.8
ANCHOR_TIE_MARGIN = 0.03


def _anchor_span(words, phrase, *, closing=False):
    """Best unique fuzzy match of a quoted phrase against word-timed ASR."""
    from difflib import SequenceMatcher
    key = _anchor_key(phrase)
    if not key:
        raise ValueError("Missing source phrase anchor")
    keys = [_anchor_key(w.get("word", "")) for w in words]
    scored = []
    for i in range(len(words)):
        if not keys[i]:
            continue
        joined = ""
        for j in range(i, len(words)):
            joined += keys[j]
            if len(joined) >= len(key) * 0.6:
                ratio = 1.0 if joined == key else SequenceMatcher(None, joined, key, autojunk=False).ratio()
                scored.append((ratio, i, j))
            if len(joined) >= len(key) * 1.4:
                break
    if not scored:
        raise ValueError("Missing or ambiguous source phrase anchor: " + str(phrase))
    best = max(scored)
    rivals = [s for s in scored if s[0] >= best[0] - ANCHOR_TIE_MARGIN
              and (s[2] < best[1] or s[1] > best[2])]  # non-overlapping competitor
    if best[0] < ANCHOR_MIN_SIMILARITY or rivals:
        raise ValueError("Missing or ambiguous source phrase anchor: " + str(phrase))
    return best[2] if closing else best[1]


def alignment_plan(config: dict) -> list[tuple[str, float]]:
    """Ordered fresh-ASR attempts as (model, decode context seconds).

    whisper.cpp turbo on a short window skips whole stretches of speech, most
    often the opening line (C13, run 64af9b5f: cues 1083-1084 missing from a
    32 s window, present in a 50 s one). The first retry therefore widens the
    decode window on the primary model; only then does the model change.
    Context is decoding input only: anchors still search range +/- shift.
    """
    transcription = config.get("transcription", {})
    shift = float(config.get("clip_selection", {}).get("alignment_max_boundary_shift", 3))
    base = max(float(transcription.get("alignment_context_seconds", 2)), shift)
    primary = transcription.get("alignment_model", "medium")
    plan = [(primary, base)]
    wide = transcription.get("alignment_retry_context_seconds")
    if wide is not None and math.isfinite(float(wide)) and float(wide) > base:
        plan.append((primary, float(wide)))
    plan.append((transcription.get("alignment_fallback_model", "large-v3-turbo"), base))
    return list(dict.fromkeys(plan))


def caption_coverage(caption_text: str, words: list[dict]) -> float:
    """Share (0-1) of the caption's letters that the ASR words also contain, in order.

    Used only to choose WHICH raw attempt a reviewer sees; it never passes or
    holds a cut.
    """
    from difflib import SequenceMatcher
    key = _anchor_key(caption_text)
    if not key:
        return 0.0
    heard = "".join(_anchor_key(w.get("word", "")) for w in words)
    blocks = SequenceMatcher(None, key, heard, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks) / len(key)


def align_candidate(video_path: str, candidate: dict, config: dict, cache_dir, *,
                    allow_boundary_review: bool = False, plan=None) -> dict:
    """Resolve proposed cuts to real ASR words; semantic approval is invalidated.

    Raw attempts are immutable, source/config keyed artifacts. Supplied word
    evidence is never retranscribed. Fresh ASR follows ``alignment_plan`` (or the
    given ``plan``). When every attempt misses, boundary review gets the attempt
    whose words best cover the caption text, not simply the last (weakest) one.
    No deletion of invalid words, confidence inflation or proportional timing.
    """
    from automation.artifacts import atomic_json
    from shorts_intelligence.completeness import set_completeness

    start, end = float(candidate["start"]), float(candidate["end"])
    if not all(math.isfinite(t) for t in (start, end)) or start < 0 or end <= start:
        raise ValueError("Invalid alignment source range")
    transcription = config.get("transcription", {})
    selection = config.get("clip_selection", {})
    shift = float(selection.get("alignment_max_boundary_shift", 3))
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("Invalid alignment boundary shift")
    supplied = candidate.get("speech_segments")
    steps = [("supplied", None)] if supplied is not None else list(plan or alignment_plan(config))
    if not steps:
        raise ValueError("Empty alignment plan")
    phrases = bool(candidate.get("opening_phrase") or candidate.get("closing_phrase"))
    attempts, review_pool = [], []
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for attempt, (model, context) in enumerate(steps):
        identity = {"version": 2, "source": _fingerprint(video_path), "range": [start, end],
                    "model": model, "context": context, "language": transcription.get("language", "hi"),
                    "decoding": dict(ASR_DECODING)}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = cache_dir / f"speech-{key}.json"
        segments, nearby = None, []
        try:
            if supplied is not None:
                segments = copy.deepcopy(supplied)
            elif path.exists():
                segments = json.loads(path.read_text(encoding="utf-8"))["segments"]
            else:
                segments = transcribe_range(video_path, start, end, model_name=model,
                    language=transcription.get("language", "hi"),
                    temp_dir=config.get("paths", {}).get("temp", "temp"), context_seconds=context)
                atomic_json(path, {"identity": identity, "segments": segments,
                                   "verification": "ASR estimates; not listening approval"})
            # Validate every raw interval before using any anchor. Do not
            # silently discard zero-length/overlapping hallucinated words.
            all_words = []
            for segment in segments:
                raw_words = segment.get("words")
                if not raw_words:
                    if segment.get("end", end) > start and segment.get("start", start) < end:
                        raise ValueError("Missing word timestamps inside proposed range")
                    continue
                for word in raw_words:
                    a, b = float(word["start"]), float(word["end"])
                    if not all(math.isfinite(t) for t in (a, b)) or a < 0:
                        raise ValueError("Invalid word timestamp")
                    all_words.append({**word, "start": a, "end": b})
            all_words.sort(key=lambda w: (w["start"], w["end"]))
            if not all_words:
                raise ValueError("No word-timed speech")
            nearby = [w for w in all_words if w["end"] > max(0, start-shift)
                      and w["start"] < end+shift]
            needs_review = False
            if phrases:
                try:
                    first = _anchor_span(nearby, candidate.get("opening_phrase"))
                    last = _anchor_span(nearby, candidate.get("closing_phrase"), closing=True)
                    if last < first:
                        raise ValueError("Source phrase anchors are reversed")
                    resolved_start, resolved_end = nearby[first]["start"], nearby[last]["end"]
                except ValueError:
                    # Fresh ASR tries every plan step first; editorial repair then
                    # gets the best-covering attempt (after the loop).
                    if not allow_boundary_review or supplied is None:
                        raise
                    needs_review = True
            if not phrases or needs_review:
                if any(w["end"] <= w["start"] and start <= w["start"] <= end for w in nearby):
                    raise ValueError("Invalid word timestamp inside proposed range")
                retained = [w for w in nearby if w["end"] > start and w["start"] < end]
                if not retained:
                    raise ValueError("No retained source words")
                resolved_start, resolved_end = retained[0]["start"], retained[-1]["end"]
            if resolved_start < start-shift or resolved_end > end+shift:
                raise ValueError("Source phrase anchor exceeds boundary repair limit")
            duration = resolved_end-resolved_start
            if not float(selection.get("output_min_duration", 1)) <= duration <= float(selection.get("output_max_duration", 60)):
                raise ValueError("Aligned duration outside configured bounds")
            issues = alignment_issues(segments, resolved_start, resolved_end)
            if issues:
                raise ValueError("; ".join(issues))
            longest = float(selection.get("output_max_duration", 60))
            finished = finish_breath(segments, resolved_end, max_end=resolved_start + longest)
            if not alignment_issues(segments, resolved_start, finished):
                resolved_end = finished
            retained = words_in_range(segments, resolved_start, resolved_end)
            resolved_start, resolved_end = with_room(
                segments, resolved_start, resolved_end,
                max_duration=longest)
            attempts.append({"model": model, "context": context, "path": str(path), "issues": []})
            result = copy.deepcopy(candidate)
            result.update(start=resolved_start, end=resolved_end, speech_segments=segments,
                          text=" ".join(str(w.get("word", "")).strip() for w in retained),
                          boundary_method="source_words", alignment_attempts=attempts)
            if needs_review:
                result.update(boundary_review_required=True, boundary_words=nearby,
                              proposed_source_range=[start, end])
            set_completeness(result, "UNVERIFIED")
            result["semantic_review"] = "NOT CHECKED"
            return result
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            attempts.append({"model": model, "context": context, "path": str(path), "issues": [str(exc)]})
            if supplied is None and nearby and segments is not None:
                retained = [w for w in nearby if w["end"] > start and w["start"] < end]
                review_pool.append((caption_coverage(candidate.get("text", ""), retained), -attempt,
                                    attempt, segments, nearby))
    if allow_boundary_review and phrases and review_pool:
        # Cue edges are proposals, not final cuts. A malformed word or
        # oversized context at an edge may be excluded by a fresh, contiguous
        # word-ID edit. Preserve ALL raw evidence; _repair_boundaries validates
        # every word in the actual span before final review or export. The
        # reviewer sees the attempt that heard most of the caption speech
        # (ties: earlier plan step), never just the last fallback.
        coverage, _, chosen, segments, nearby = max(review_pool, key=lambda r: (r[0], r[1]))
        result = copy.deepcopy(candidate)
        result.update(speech_segments=segments, boundary_review_required=True,
            boundary_words=nearby, proposed_source_range=[start, end],
            boundary_method="pending_source_word_review", alignment_attempts=attempts,
            boundary_evidence={"attempt": chosen, "model": attempts[chosen]["model"],
                               "context": attempts[chosen]["context"], "caption_coverage": round(coverage, 3)})
        set_completeness(result, "UNVERIFIED")
        result["semantic_review"] = "NOT CHECKED"
        return result
    raise ValueError("Speech alignment unresolved: " + "; ".join(a["issues"][0] for a in attempts))


def words_in_range(segments: list[dict], start: float, end: float) -> list[dict]:
    """Validate source word intervals, then retain the selected range only.

    A small rounding tolerance is not permission to reconstruct clipped speech.
    Callers must supply contextual ASR or reviewed source word evidence.
    """
    if not all(math.isfinite(t) for t in (start, end)) or start < 0 or end <= start:
        raise ValueError("Invalid speech source range")
    words = []
    wordless_overlap = False
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("Invalid speech segment")
        raw_words = segment.get("words")
        if not raw_words:
            try:
                segment_start, segment_end = float(segment["start"]), float(segment["end"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("Missing word timestamps") from None
            if not all(math.isfinite(t) for t in (segment_start, segment_end)) or segment_end <= segment_start:
                raise ValueError("Invalid segment timestamp")
            # Whisper emits wordless segments over crowd noise or music. They
            # hold no speech to cut through, so they are not a defect unless the
            # range has no word timing at all (cue-only input, not alignment).
            if segment_end > start and segment_start < end:
                if any(c.isalnum() for c in str(segment.get("text", ""))):
                    # Text without word timing is untimed speech: captions would drop it.
                    raise ValueError("Missing word timestamps inside selected range")
                wordless_overlap = True
            continue
        if not isinstance(raw_words, list):
            raise ValueError("Invalid word timestamps")
        for word in raw_words:
            try:
                word_start, word_end = float(word["start"]), float(word["end"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("Invalid word timestamp") from None
            if not all(math.isfinite(t) for t in (word_start, word_end)) or word_start < 0:
                raise ValueError("Invalid word timestamp")
            # Context is not retained speech. A known, finite malformed word
            # strictly outside the cut cannot invalidate an otherwise valid cut.
            # Inside/at the cut it remains a hard failure; raw evidence is kept.
            if word_end <= word_start:
                if max(word_start, word_end) < start-.02 or min(word_start, word_end) > end+.02:
                    continue
                raise ValueError("Invalid word timestamp")
            if word_end <= start or word_start >= end:
                continue
            if word_start < start - 0.02 or word_end > end + 0.02:
                raise ValueError("Cut straddles a spoken word; adjust source boundary")
            words.append({**word, "start": max(start, word_start), "end": min(end, word_end)})
    if not words and wordless_overlap:
        raise ValueError("Missing word timestamps inside selected range")
    words.sort(key=lambda word: (word["start"], word["end"]))
    for previous, current in zip(words, words[1:]):
        if current["start"] < previous["end"] - 0.02:
            raise ValueError("Overlapping word timestamps require alignment review")
    return words


# A cut exactly on a word's edge clips its first consonant or its last vowel. The room is
# the cut rule of the shorts-cut-quality skill: about 0.1 s before and 0.25 s after.
HEAD_ROOM = 0.10
TAIL_ROOM = 0.25
# Words closer than this are one breath. A clip that stops inside a breath ends abruptly
# even when the cut sits exactly on a word's edge, so the rest of the breath stays in when
# it is this short. Measured on 6 real endings: three sentences really ended 0.15, 0.27 and
# 0.53 s later ("trade has been | done bhai"); one run-on of 1.29 s was the next thing. Longer run-ons stay cut where the editor chose (the cut check flags them).
SAME_BREATH = 0.12
FINISH_BREATH = 0.6


def finish_breath(segments: list[dict], end: float, *, max_end: float) -> float:
    """`end` moved to the next breath when the speaker does not pause there, else `end`."""
    words = sorted((float(w["start"]), float(w["end"])) for s in segments for w in s.get("words") or [])
    stop, limit = end, min(max_end, end + FINISH_BREATH)
    for a, b in words:
        if a < end - 0.02:
            continue
        if a - stop >= SAME_BREATH:
            return round(stop, 3)
        if b > limit:
            return end
        stop = max(stop, b)
    return end                     # the words end inside the breath: nobody heard a pause


def with_room(segments: list[dict], start: float, end: float, *, max_duration: float) -> tuple[float, float]:
    """Word-edge cut plus a little of the silence around it, never any of the next word."""
    words = [(float(w["start"]), float(w["end"])) for s in segments for w in s.get("words") or []]
    head = min([HEAD_ROOM, start] + [start - b for a, b in words if a < start and b <= start + 0.02])
    tail = min([TAIL_ROOM] + [a - end for a, b in words if b > end and a >= end - 0.02])
    head, tail = max(0.0, head), max(0.0, tail)
    spare = max(0.0, max_duration - (end - start))
    tail = min(tail, spare)
    head = min(head, spare - tail)
    roomy = round(start - head, 3), round(end + tail, 3)
    return (start, end) if alignment_issues(segments, *roomy) else roomy


def alignment_issues(segments: list[dict], start: float, end: float) -> list[str]:
    """Hard cut-integrity defects only: invalid/straddled/overlapping words,
    no speech, swallowed speech (one word over MAX_WORD_SECONDS), or dead air
    at the hook/payoff. Pauses inside the clip and ASR
    confidence are review flags (alignment_flags), never cut-killers: a wicket
    roar or stunned silence is often the best beat of the clip."""
    try:
        words = words_in_range(segments, start, end)
    except (TypeError, ValueError) as exc:
        return [str(exc)]
    if not words:
        return ["No word-timed speech"]
    issues = []
    if words[0]["start"] - start > EDGE_GAP_SECONDS:
        issues.append(f"Dead air at opening exceeds {EDGE_GAP_SECONDS}s")
    if end - words[-1]["end"] > EDGE_GAP_SECONDS:
        issues.append(f"Dead air at ending exceeds {EDGE_GAP_SECONDS}s")
    swallowed = max(words, key=lambda w: w["end"] - w["start"])
    if swallowed["end"] - swallowed["start"] > MAX_WORD_SECONDS:
        issues.append(f"Swallowed speech: one ASR word spans "
                      f"{swallowed['end'] - swallowed['start']:.1f}s at {swallowed['start']:.1f}s "
                      f"(over {MAX_WORD_SECONDS}s); captions would drop that speech")
    probabilities = _probabilities(words)
    if probabilities and sum(probabilities) / len(probabilities) < MIN_MEAN_PROBABILITY:
        issues.append(f"ASR mean confidence below {MIN_MEAN_PROBABILITY}: speech unintelligible to ASR")
    return issues


# Edge dead air ruins the hook; interior pauses do not. The confidence floor
# only rejects ASR output that is effectively noise. Both are unmeasured on
# real Hinglish sources (cancer register C2): measure before tightening.
EDGE_GAP_SECONDS = 1.5
MIN_MEAN_PROBABILITY = 0.4
# One whisper.cpp "word" covering many seconds is speech the ASR swallowed
# (C14 run 0c8e1325: "भी" spanned 16.8 s and hid a whole example, so burned
# captions skipped it). Measured 2026-12-06 over 187 cached attempts / 15,229
# words: p99 2.12 s, 56 words > 5 s and 41 > 8 s (hallucinated repeats or
# swallowed stretches). A held shout stays well under 5 s.
MAX_WORD_SECONDS = 5.0
FLAG_GAP_SECONDS = 2.0
FLAG_MEAN_PROBABILITY = 0.75


def _probabilities(words):
    values = []
    for word in words:
        try:
            p = float(word["probability"])
        except (KeyError, TypeError, ValueError):
            return []
        if not (math.isfinite(p) and 0 <= p <= 1):
            return []
        values.append(p)
    return values


def alignment_flags(segments: list[dict], start: float, end: float) -> list[str]:
    """Advisory caption/pacing notes shown to the reviewer. Never a hold."""
    try:
        words = words_in_range(segments, start, end)
    except (TypeError, ValueError):
        return []
    flags = []
    gaps = [round(c["start"] - p["end"], 2) for p, c in zip(words, words[1:])
            if c["start"] - p["end"] > FLAG_GAP_SECONDS]
    if gaps:
        flags.append(f"{len(gaps)} pause(s) over {FLAG_GAP_SECONDS}s (longest {max(gaps)}s): reaction beat or trim")
    probabilities = _probabilities(words)
    if not probabilities:
        flags.append("ASR confidence unavailable: check caption words")
    else:
        mean = sum(probabilities) / len(probabilities)
        low = [w["word"].strip() for w in words if float(w["probability"]) < 0.5]
        if mean < FLAG_MEAN_PROBABILITY or len(low) / len(words) > 0.15:
            flags.append(f"Low ASR confidence (mean {mean:.2f}); check captions: {' '.join(low[:12])}")
    skipped = max((s.get("skipped_speech_seconds") or 0.0 for s in segments if isinstance(s, dict)), default=0.0)
    if skipped >= SKIPPED_SPEECH_SECONDS:
        flags.append(f"About {skipped:.0f}s of sound has no caption words: listen for missing speech")
    return flags


# A window that skipped this much audible speech is decoded again at the other width
# (the two widths of the alignment plan); whichever heard more is kept. Neither width is
# always better: on real ranges the narrow one skipped 45 of 99 words once, the wide one 40 of 89.
SKIPPED_SPEECH_SECONDS = 1.5
WIDE_CONTEXT = 15.0
NARROW_CONTEXT = 3.0


def transcribe_range(video_path: str, start: float, end: float, *, model_name="medium",
                     language="hi", temp_dir="temp", context_seconds=2.0) -> list[dict]:
    best, least = None, math.inf
    other = WIDE_CONTEXT if context_seconds < WIDE_CONTEXT else NARROW_CONTEXT
    for context in (context_seconds, other):
        try:
            segments, skipped = _transcribe_window(video_path, start, end, model_name=model_name,
                language=language, temp_dir=temp_dir, context_seconds=context)
        except (ValueError, RuntimeError, OSError):
            if best is None:
                raise
            break  # the first window is still a valid transcript
        if best is None or skipped < least - 0.5:
            best, least = segments, skipped
        if skipped < SKIPPED_SPEECH_SECONDS:
            break
    for segment in best:
        segment["skipped_speech_seconds"] = round(least, 1)
    return best


def _transcribe_window(video_path, start, end, *, model_name, language, temp_dir, context_seconds):
    """(segments in source seconds, seconds of audible speech in the range without words)."""
    if not all(math.isfinite(t) for t in (start, end, context_seconds)) or start < 0 or end <= start or context_seconds <= 0:
        raise ValueError("Invalid ASR source range")
    context_start, context_end = max(0.0, start - context_seconds), end + context_seconds
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="clip-asr-", dir=temp_dir) as folder:
        audio = Path(folder) / "speech.wav"
        try:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{context_start:.6f}", "-i", video_path,
                            "-t", f"{context_end-context_start:.6f}",
                            "-vn", "-ac", "1", "-ar", "16000", str(audio)],
                           capture_output=True, check=True, timeout=180)
        except subprocess.CalledProcessError as exc:
            # SubprocessError is not a RuntimeError/OSError: unwrapped, one bad
            # range escaped every per-clip handler and aborted the run (A2).
            tail = (exc.stderr or b"").decode("utf-8", "replace").strip()[-300:]
            raise RuntimeError(f"ffmpeg audio extraction failed (exit {exc.returncode}): {tail}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"ffmpeg audio extraction timed out after {exc.timeout}s") from exc
        with _LOCK:
            asr = whisper_cpp.run_whisper_cli(
                audio, model_name=model_name, language=language or "hi", scratch=Path(folder),
                beam_size=5, max_context=ASR_DECODING["max_context"], timeout=180, dtw=True)
        skipped = 0.0
        spoken = [w for segment in asr["segments"] for w in segment.get("words") or []]
        if spoken and all(w.get("dtw") is not None for w in spoken):
            from automation.word_timing import drop_echo, loudness, refine, unheard
            levels = loudness(audio)
            refined = refine(spoken, levels)
            kept = drop_echo(refined)
            if len(kept) < len(spoken):
                log.info("ASR wrote %d words twice near %.1fs: the copy is dropped", len(spoken) - len(kept), start)
                refined = refine([spoken[i] for i in kept], levels)
            spoken = refined
            asr["segments"] = whisper_cpp.group_words(spoken)
            skipped = unheard(spoken, levels, start - context_start, end - context_start)
        # Retain surrounding speech to expose boundary-crossing words; no VAD.
        result = []
        for segment in asr["segments"]:
            words = []
            for word in segment.get("words") or []:
                item = {"start": float(context_start + word["start"]), "end": float(context_start + word["end"]),
                        "word": word["word"]}
                if "probability" in word:  # absent stays absent: alignment_flags reports it
                    item["probability"] = float(word["probability"])
                words.append(item)
            result.append({"start": float(context_start + segment["start"]),
                           "end": float(context_start + segment["end"]),
                           "text": segment["text"], "words": words,
                           "requested_range": [start, end],
                           "requested_context_range": [context_start, context_end],
                           "timing_method": "asr_attention+audio" if words and "dtw" in (segment["words"][0])
                                            else "local_asr_word_estimates"})
    if not any(segment["words"] for segment in result):
        raise ValueError("Local ASR produced no word timestamps; hold for review")
    return result, skipped
