"""Transcript words for a cut, timed from ASR words.

The source transcript (YouTube's own caption track for uploaded streams) reads far
better than whisper.cpp's range ASR: whisper joins words ("यहबंदाहांकैसेटीम"),
mishears numbers ("चार ओवर में 64 रन" -> "chaar aur mein short run") and can
swallow seconds of speech into one word. ASR is still the only word clock we have.

So the words come from the transcript and the times come from ASR: both sides are
reduced to the same romanised letters, matched letter by letter, and each
transcript word takes the time span of the ASR letters it matched. Words with too
few matched letters (a number ASR spelled out, a word ASR missed) are interpolated
between their matched neighbours and marked ``timing: "interpolated"``.

This only changes TEXT. Cut boundaries and cut-integrity checks
(``speech_alignment.alignment_issues``) still run on the ASR words. When the two
sources disagree too much to trust the match, ``TranscriptMismatch`` is raised and
callers keep the ASR words (recorded, never silent).
"""

import math
from difflib import SequenceMatcher

from automation.speech_alignment import MAX_WORD_SECONDS, _anchor_key

# Share of the retained transcript letters that must match ASR letters before
# transcript text replaces ASR text. Below this the two sources likely describe
# different speech (wrong transcript, offset, or ASR noise). Unmeasured on a large
# sample: C14 measures it per run in the speech evidence ("coverage").
MIN_COVERAGE = 0.5
# A word counts as anchored when this share of its letters matched ASR letters.
MIN_WORD_MATCH = 0.5
# Transcript and ASR context read around the cut so edge words can be matched.
CONTEXT_SECONDS = 4.0
MIN_WORD_SECONDS = 0.04
# Spoken length given to a word ASR did not hear. Measured 2026-12-06 over
# 12,897 cached whisper.cpp words (<=5 s): median 0.052 s per romanised letter.
SECONDS_PER_LETTER = 0.052
MIN_INTERPOLATED_SECONDS = 0.2
# A pause this long inside one word means its letters matched two separate ASR words.
MAX_PAUSE_IN_WORD = 0.5


class TranscriptMismatch(ValueError):
    """Transcript text cannot be trusted for this range; keep ASR text."""


def _cue_tokens(cues, start, end):
    """Transcript tokens near [start, end] with an estimated time from their cue.

    YouTube auto-captions roll: a cue's end runs into the next cue's speech, so
    a cue is taken to end where the next one starts.
    """
    usable = []
    for cue in cues or []:
        try:
            a, b = float(cue["start"]), float(cue["end"])
        except (KeyError, TypeError, ValueError):
            continue
        text = str(cue.get("text", "")).strip()
        if text and math.isfinite(a) and math.isfinite(b) and b > a:
            usable.append((a, b, text))
    usable.sort()
    tokens = []
    for i, (a, b, text) in enumerate(usable):
        if i + 1 < len(usable) and a < usable[i + 1][0] < b:
            b = usable[i + 1][0]
        if b <= start - CONTEXT_SECONDS or a >= end + CONTEXT_SECONDS:
            continue
        # No letters, nothing to say: YouTube's profanity mask "[ __ ]" would
        # otherwise reach captions as the words "[", "__" and "]".
        words = [w for w in text.split() if _anchor_key(w)]
        if not words:
            continue
        weights = [max(1, len(_anchor_key(w))) for w in words]
        total, done = sum(weights), 0
        for word, weight in zip(words, weights):
            tokens.append({"word": word, "estimate": (a + (b - a) * done / total,
                                                      a + (b - a) * (done + weight) / total)})
            done += weight
    return tokens


def _asr_words(segments, start, end):
    words = []
    for segment in segments or []:
        for word in segment.get("words") or []:
            try:
                a, b = float(word["start"]), float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            # A swallowed word (C14) has no usable letter timing: never anchor to it.
            if (math.isfinite(a) and math.isfinite(b) and 0 < b - a <= MAX_WORD_SECONDS
                    and b > start - CONTEXT_SECONDS and a < end + CONTEXT_SECONDS):
                words.append({"key": _anchor_key(word.get("word", "")), "start": a, "end": b})
    words.sort(key=lambda w: (w["start"], w["end"]))
    return [w for w in words if w["key"]]


def _letter_times(asr):
    """Start and end time of every ASR letter, spread evenly inside its word."""
    starts, ends = [], []
    for word in asr:
        step = (word["end"] - word["start"]) / len(word["key"])
        for i in range(len(word["key"])):
            starts.append(word["start"] + i * step)
            ends.append(word["start"] + (i + 1) * step)
    return starts, ends


def _spoken_span(letters, asr_word, letter_start, letter_end):
    """Time of one transcript word from the ASR letters it matched.

    ASR can split a name in two ("जॉर्जी" -> "जोर" ... "जी") with silence between the
    parts. One word never holds that silence: it keeps the ASR word that matched most
    of its letters (run 41de83aa lost a good clip to a "word" of 5.4 s).
    """
    letters = sorted(letters)
    pause = max((letter_start[b] - letter_end[a] for a, b in zip(letters, letters[1:])), default=0.0)
    first, last = letters[0], letters[-1]
    if pause > MAX_PAUSE_IN_WORD or letter_end[last] - letter_start[first] > MAX_WORD_SECONDS:
        parts = {}
        for letter in letters:
            parts.setdefault(asr_word[letter], []).append(letter)
        best = max(parts.values(), key=len)
        first, last = best[0], best[-1]
    return letter_start[first], letter_end[last]


def transcript_words(cues, asr_segments, start, end):
    """Transcript words retained in [start, end], timed from ASR.

    Returns (words, evidence). Words are ``{"word", "start", "end", "timing"}``,
    sorted, non-overlapping and inside the cut. Raises TranscriptMismatch when
    there is no transcript text, no ASR words, or the match covers too little.
    """
    start, end = float(start), float(end)
    tokens = _cue_tokens(cues, start, end)
    asr = _asr_words(asr_segments, start, end)
    if not tokens:
        raise TranscriptMismatch("No transcript text near the cut")
    if not asr:
        raise TranscriptMismatch("No ASR words near the cut")
    keys = [_anchor_key(t["word"]) for t in tokens]
    owner = [i for i, key in enumerate(keys) for _ in key]
    asr_text = "".join(w["key"] for w in asr)
    letter_start, letter_end = _letter_times(asr)
    asr_word = [i for i, w in enumerate(asr) for _ in w["key"]]
    matched = [[] for _ in tokens]
    blocks = SequenceMatcher(None, "".join(keys), asr_text, autojunk=False).get_matching_blocks()
    for block in blocks:
        for offset in range(block.size):
            matched[owner[block.a + offset]].append(block.b + offset)
    for token, key, letters in zip(tokens, keys, matched):
        if key and len(letters) / len(key) >= MIN_WORD_MATCH:
            token["time"] = _spoken_span(letters, asr_word, letter_start, letter_end)
            token["timing"] = "asr_letters"
    anchored = [i for i, t in enumerate(tokens) if "time" in t]
    if not anchored:
        raise TranscriptMismatch("Transcript and ASR share no words near the cut")
    for i, token in enumerate(tokens):
        if "time" in token:
            continue
        before = next((j for j in reversed(anchored) if j < i), None)
        after = next((j for j in anchored if j > i), None)
        if before is not None and after is not None:
            # Spread the unanchored run across the gap between its anchors. When
            # ASR left no gap (it skipped those words), the run shares the
            # preceding anchor's span instead of collapsing to zero length.
            run = list(range(before + 1, after))
            lo, hi = tokens[before]["time"][1], tokens[after]["time"][0]
            if hi - lo < MIN_WORD_SECONDS * len(run):
                run = [before] + run
                lo = tokens[before]["time"][0]
            # Natural spoken lengths from the previous anchor on, squeezed only
            # when the gap is shorter: never stretch one word across a pause.
            lengths = [max(MIN_INTERPOLATED_SECONDS, SECONDS_PER_LETTER * len(keys[k])) for k in run]
            scale, cursor = min(1.0, (hi - lo) / sum(lengths)), lo
            for k, length in zip(run, lengths):
                tokens[k].update(time=(cursor, cursor + length * scale), timing="interpolated")
                cursor += length * scale
        else:
            # Outside the anchored stretch: shift the cue estimate by the
            # nearest anchor's offset from its own cue estimate.
            ref = tokens[before if before is not None else after]
            offset = ref["time"][0] - ref["estimate"][0]
            token["time"] = (token["estimate"][0] + offset, token["estimate"][1] + offset)
        token["timing"] = "interpolated"
    retained = [{"word": t["word"], "start": max(start, t["time"][0]), "end": min(end, t["time"][1]),
                 "timing": t["timing"], "_letters": len(key), "_matched": len(letters)}
                for t, key, letters in zip(tokens, keys, matched)
                if start <= (t["time"][0] + t["time"][1]) / 2 <= end]
    if not retained:
        raise TranscriptMismatch("No transcript words inside the cut")
    # Make the words sorted and non-overlapping without dropping any: push
    # forward, then pull back from the cut end.
    previous = start
    for word in retained:
        word["start"] = max(word["start"], previous)
        word["end"] = max(word["end"], word["start"] + MIN_WORD_SECONDS)
        previous = word["end"]
    following = end
    for word in reversed(retained):
        word["end"] = min(word["end"], following)
        word["start"] = min(word["start"], word["end"] - MIN_WORD_SECONDS)
        following = word["start"]
    if retained[0]["start"] < start - 1e-6:
        raise TranscriptMismatch("Too many transcript words for the cut length")
    for word in retained:
        word["start"], word["end"] = round(word["start"], 3), round(word["end"], 3)
    letters = sum(w["_letters"] for w in retained)
    coverage = sum(min(w["_matched"], w["_letters"]) for w in retained) / letters if letters else 0.0
    for word in retained:
        del word["_letters"], word["_matched"]
    evidence = {"method": "transcript text, ASR letter-matched timing",
                "coverage": round(coverage, 3), "words": len(retained),
                "interpolated": sum(w["timing"] == "interpolated" for w in retained)}
    if coverage < MIN_COVERAGE:
        raise TranscriptMismatch(f"Transcript matches only {coverage:.0%} of ASR letters in the cut "
                                 f"(need {MIN_COVERAGE:.0%})")
    return retained, evidence


def transcript_text(cues, asr_segments, start, end):
    """(text, evidence) for the cut: transcript words when they match ASR,
    otherwise the ASR words with the reason recorded in evidence."""
    from automation.speech_alignment import words_in_range
    try:
        words, evidence = transcript_words(cues, asr_segments, start, end)
        return " ".join(w["word"] for w in words), {**evidence, "text_source": "transcript"}
    except TranscriptMismatch as exc:
        words = words_in_range(asr_segments, start, end)
        return (" ".join(str(w.get("word", "")).strip() for w in words),
                {"text_source": "asr", "reason": str(exc)})
