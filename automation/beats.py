"""The four habit-loop beats of a Short (cue, craving, response, reward), recorded as evidence.

Advisory only: flags describe a clip, they never drop one. The cue and reward are quotes
from the clip; the craving is the viewer's question in at most 12 words. Which clips pass
does not change until the study in docs/PLAN-2026-12-17.md (H0) says it should.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

BEATS = ("cue", "craving", "response", "reward")
CUE_WINDOW_SECONDS = 2.0
REWARD_WINDOW_SECONDS = 1.5
CRAVING_MAX_WORDS = 12
_QUOTES = ("cue", "response", "reward")


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", str(text).casefold())


def _timed(word: dict) -> bool:
    try:
        return float(word["start"]) <= float(word["end"])
    except (KeyError, TypeError, ValueError):
        return False


def _locate(phrase: str, words: list[dict], minimum: float = 0.8):
    """(first, last) word index of the best window of `words` that matches `phrase`, else None."""
    want = _tokens(phrase)
    have = [_tokens(w.get("word", "")) for w in words]
    flat = [(i, t) for i, group in enumerate(have) for t in group]
    if not want or len(flat) < len(want):
        return None
    key, best = " ".join(want), (0.0, None)
    for at in range(len(flat) - len(want) + 1):
        window = flat[at:at + len(want)]
        ratio = SequenceMatcher(None, key, " ".join(t for _, t in window), autojunk=False).ratio()
        if ratio > best[0]:
            best = (ratio, (window[0][0], window[-1][0]))
    return best[1] if best[0] >= minimum else None


def read_beats(raw, words, start: float, end: float, text: str = ""):
    """Clean the model's beats and flag what is wrong with them. None when there are none."""
    if not isinstance(raw, dict) or not raw:
        return None
    from automation.editorial_planner import _phrase_quoted  # late: the planner imports this module
    beats = {name: str(raw.get(name) or "").strip() for name in BEATS}
    clip_text = " ".join(str(w.get("word", "")) for w in words) if words else str(text)
    # Only words with a time can place a beat; a word without one must never break the review.
    words = [w for w in words or [] if _timed(w)]
    flags = [f"missing_{name}" for name in BEATS if not beats[name]]
    if len(beats["craving"].split()) > CRAVING_MAX_WORDS:
        flags.append("craving_too_long")
    spans = {}
    for name in _QUOTES:
        if not beats[name]:
            continue
        if not _phrase_quoted(beats[name], clip_text):
            flags.append(f"not_quoted:{name}")
        elif span := _locate(beats[name], words):
            spans[name] = span
        else:  # quoted, but no timed words show where: its place in the clip is unchecked
            flags.append(f"untimed:{name}")
    if len(spans) == len(_QUOTES) and not (spans["cue"][0] <= spans["response"][0] <= spans["reward"][0]):
        flags.append("out_of_order")
    if "cue" in spans and float(words[spans["cue"][0]]["start"]) - start > CUE_WINDOW_SECONDS:
        flags.append("cue_late")
    if "reward" in spans and end - float(words[spans["reward"][1]]["end"]) > REWARD_WINDOW_SECONDS:
        flags.append("reward_early")
    return {**beats, "flags": flags, "complete": not flags}


def evaluate(item: dict, raw):
    """read_beats for a selected clip: its retained words, start and end."""
    words = [w for cue in item.get("speech_segments") or [] for w in cue.get("words") or []]
    return read_beats(raw, words, float(item.get("start", 0)), float(item.get("end", 0)), str(item.get("text", "")))


def cover_craving(item: dict) -> str:
    """The question the cover asks: only a closed loop (all four beats, no flag) may promise it."""
    beats = item.get("beats")
    return beats["craving"] if isinstance(beats, dict) and beats.get("complete") and beats.get("craving") else ""
