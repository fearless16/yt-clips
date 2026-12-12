"""Hook metrics from a clip's own timed words. Pure CPU, no LLM, no I/O except an optional
read of config.yaml for the duration bounds (pass min_duration/max_duration to avoid it).

Words are the effects_layer shape, in clip seconds: [{"text": str, "start": s, "end": s}].
Every constant below is an OPINION-derived starting value (see weights.json 'basis').
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from automation.ranker.rank import RankerInputError

FIRST_WINDOW_S = 2.0      # OPINION: "viewer decides within 1-2 s" is UNVERIFIED vendor advice.
CUE_WINDOW_S = 3.0        # OPINION: the first 3 s, the same window the guides use for a hook.
TAIL_GAP_MAX_S = 1.0      # OPINION: longer dead air after the last word is not "ends on a word".
END_EPSILON_S = 0.05      # timing noise allowed when a word ends exactly at the clip end.
CUE_WORDS = 3             # effects_layer matches a cue against 3 joined words (_windows size).

_ROOT = Path(__file__).resolve().parents[2]
_CUES: list | None = None


def _cue_patterns() -> list[tuple[str, re.Pattern]]:
    """(label, compiled regex) for effects_layer.MEME_CUES + STOCK_CUES, read-only and lazy."""
    global _CUES
    if _CUES is None:
        from automation import effects_layer  # lazy: it pulls numpy and the stadium layout
        _CUES = [(f"{group}:{pattern}", re.compile(rf"(?:{pattern})\b"))
                 for group, table in (("meme", effects_layer.MEME_CUES), ("stock", effects_layer.STOCK_CUES))
                 for pattern, *_ in table]
    return _CUES


def duration_bounds(config_path: Path | None = None) -> tuple[float, float]:
    """clip_selection.output_min_duration / output_max_duration from config.yaml."""
    path = Path(config_path or _ROOT / "config.yaml")
    try:
        import yaml
        section = yaml.safe_load(path.read_text(encoding="utf-8"))["clip_selection"]
        return float(section["output_min_duration"]), float(section["output_max_duration"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RankerInputError("clip_selection.output_min_duration",
                               f"cannot read duration bounds from {path}: {type(exc).__name__}: {exc}") from exc


def _validated(words) -> list[dict]:
    if not isinstance(words, list) or not words:
        raise RankerInputError("words", "need a non-empty list of {text,start,end}")
    out = []
    for i, word in enumerate(words):
        if not isinstance(word, dict) or not isinstance(word.get("text"), str):
            raise RankerInputError(f"words[{i}].text", "need a string")
        for key in ("start", "end"):
            value = word.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise RankerInputError(f"words[{i}].{key}", f"need a finite number, got {value!r}")
        if word["end"] < word["start"]:
            raise RankerInputError(f"words[{i}].end", "ends before it starts")
        out.append(word)
    return sorted(out, key=lambda w: (w["start"], w["end"]))


def hook_metrics(words: list[dict], duration: float, *, min_duration: float | None = None,
                 max_duration: float | None = None) -> dict:
    """first_word_latency_s, words_in_first_2s, hook_token_hits, ends_on_word_edge, duration_fit."""
    words = _validated(words)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) \
            or not math.isfinite(duration) or duration <= 0:
        raise RankerInputError("duration", f"need a positive number, got {duration!r}")
    if min_duration is None or max_duration is None:
        cfg_min, cfg_max = duration_bounds()
        min_duration = cfg_min if min_duration is None else min_duration
        max_duration = cfg_max if max_duration is None else max_duration
    if not 0 < min_duration <= max_duration:
        raise RankerInputError("min_duration", f"bounds {min_duration}..{max_duration} are invalid")

    in_first = [w for w in words if w["start"] < FIRST_WINDOW_S]
    hits = set()
    for index, word in enumerate(words):
        if word["start"] >= CUE_WINDOW_S:
            break
        text = " ".join(w["text"] for w in words[index:index + CUE_WORDS]).lower()
        hits.update(label for label, pattern in _cue_patterns() if pattern.match(text))

    last_end = max(w["end"] for w in words)
    ends_on_word = last_end <= duration + END_EPSILON_S and duration - last_end <= TAIL_GAP_MAX_S

    if min_duration <= duration <= max_duration:
        fit = 1.0
    elif duration < min_duration:
        fit = max(0.0, 1.0 - (min_duration - duration) / min_duration)
    else:
        fit = max(0.0, 1.0 - (duration - max_duration) / max_duration)

    return {
        "first_word_latency_s": float(words[0]["start"]),
        "words_in_first_2s": len(in_first),
        "hook_token_hits": len(hits),
        "ends_on_word_edge": bool(ends_on_word),
        "duration_fit": round(fit, 6),
    }
