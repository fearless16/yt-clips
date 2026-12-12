"""Long-form plan: the local LLM picks the best stretches of a stream, code checks them.

The model reads the whole transcript as numbered cues and answers with cue
ranges, a chapter title and a reason for each. It never gives timestamps.
Code checks every range (cues exist, in order, no overlap, length bounds) and
the total length, and turns cue ranges into source seconds.
"""

import json
import logging
import time

from automation.language_check import banned_word

log = logging.getLogger(__name__)

SYSTEM = """You are the editor of a Hindi/Hinglish cricket YouTube channel. The streamer
watches a match live and talks to the chat. From one stream's transcript, cut a long-form
video of the best parts: a match reaction recap the viewer can follow from start to end.

Rules:
- Pick segments by cue id ranges ("from", "to", inclusive). Keep the stream's order.
- Each segment is one complete thought: it starts where the claim or story starts and ends
  on its payoff or conclusion. Never start mid-sentence or end before the point lands.
- Keep: strong opinions, predictions, reactions to wickets/sixes/results, funny moments,
  tactical breakdowns, roasts, stories. Skip: greetings, "like and subscribe", reading chat
  names, donations, ads, setup/tech talk, long silences, repeated points, off-topic chatter.
- Never put a cue marked [DO NOT USE] inside a segment, not even in the middle.
- Each segment 20-150 seconds. Total close to the target length.
- The transcript is automatic speech recognition, mostly in Devanagari. Write title, hook and
  chapters in Roman letters the way viewers type Hinglish; English words and player or team
  names get their normal English spelling.
- A chapter title per segment: 2-6 words, Hinglish, specific ("Bumrah ki pitai", not "Part 2").
- Also a video title (Hinglish, under 70 characters, no clickbait lies) and a 1-line hook.
Answer only JSON:
{"title": "...", "hook": "...", "segments": [{"from": <cue id>, "to": <cue id>,
  "chapter": "...", "why": "<short reason quoting the words>"}]}"""


def _seconds(value):
    return float(value)


def load_cues(transcript_path):
    """[{"id", "start", "end", "text"}] from a transcripts/<id>/video.json.

    The text stays as transcribed. A letter-by-letter Roman copy hides the words from the
    model, which then repeats the broken spelling in titles ("Poltier" for पॉल वाल्टर).
    """
    data = json.loads(open(transcript_path, encoding="utf-8").read())
    cues = []
    for segment in data.get("segments", []):
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        cues.append({"id": len(cues), "start": _seconds(segment["start"]),
                     "end": _seconds(segment["end"]), "text": text})
    return cues


def build_prompt(cues, target_minutes):
    lines = [f"c{c['id']}@{int(c['start'] // 60)}:{int(c['start'] % 60):02d} "
             + ("[DO NOT USE]" if banned_word(c["text"]) else c["text"]) for c in cues]
    return (f"Target length: {target_minutes[0]}-{target_minutes[1]} minutes.\n"
            f"Stream length: {cues[-1]['end'] / 60:.0f} minutes.\nTranscript (cue id@mm:ss text):\n"
            + "\n".join(lines))


def answer_schema(cues):
    """JSON schema of the answer: the local server can then only write cue ids that exist."""
    cue, text = {"type": "integer", "minimum": 0, "maximum": len(cues) - 1}, {"type": "string"}
    segment = {"from": cue, "to": cue, "chapter": text, "why": text}
    return {"type": "object", "required": ["title", "hook", "segments"], "additionalProperties": False,
            "properties": {"title": text, "hook": text, "segments": {"type": "array", "items": {
                "type": "object", "properties": segment, "required": list(segment),
                "additionalProperties": False}}}}


def _cue_id(value):
    if isinstance(value, str):
        value = value.strip().lstrip("cC")
        value = int(value) if value.isdigit() else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def check_plan(plan, cues, target_minutes, *, min_seconds=15, max_seconds=180):
    """(segments, rejected). Segments get source start/end; bad items get reasons."""
    items = plan.get("segments") if isinstance(plan, dict) else None
    if not isinstance(items, list):
        raise ValueError("plan has no segments list")
    segments, rejected, last_end = [], [], -1.0
    for item in items:
        lo, hi = (_cue_id(item.get("from")), _cue_id(item.get("to"))) if isinstance(item, dict) else (None, None)
        if lo is None or hi is None or not 0 <= lo <= hi < len(cues):
            rejected.append({"item": item, "reason": "cue ids not in the transcript"})
            continue
        start, end = cues[lo]["start"], cues[hi]["end"]
        if start < last_end:
            rejected.append({"item": item, "reason": "overlaps or goes back in time"})
            continue
        if any(banned_word(c["text"]) for c in cues[lo:hi + 1]):
            rejected.append({"item": item, "reason": "contains a slur or strong abuse"})
            continue
        if not min_seconds <= end - start <= max_seconds:
            rejected.append({"item": item, "reason": f"{end - start:.0f} s is outside {min_seconds}-{max_seconds} s"})
            continue
        segments.append({"from": lo, "to": hi, "start": start, "end": end,
                         "chapter": str(item.get("chapter") or f"Part {len(segments) + 1}")[:60],
                         "why": str(item.get("why", ""))[:200]})
        last_end = end
    total = sum(s["end"] - s["start"] for s in segments)
    while segments and total > target_minutes[1] * 60 * 1.1:   # too long: drop from the end
        dropped = segments.pop()
        total -= dropped["end"] - dropped["start"]
        rejected.append({"item": dropped, "reason": "over the target length"})
    if total < target_minutes[0] * 60 * 0.6:
        why = "; ".join(f"{json.dumps(r['item'], ensure_ascii=False)[:120]}: {r['reason']}" for r in rejected[:12])
        raise ValueError(f"plan totals {total / 60:.1f} min, far under the {target_minutes[0]} min target"
                         + (f"; rejected segments: {why}" if why else ""))
    return segments, rejected


def plan_longform(transcript_path, *, target_minutes=(12, 14), ai=None):
    """(plan dict, evidence). Raises when the model's plan cannot be used."""
    cues = load_cues(transcript_path)
    if not cues:
        raise ValueError("empty transcript")
    if ai is None:
        from utils.ai_client import AIClient
        ai = AIClient()
    started, prompt, attempts = time.monotonic(), build_prompt(cues, target_minutes), []
    schema = answer_schema(cues)
    for thinking in (True, False):  # a long transcript can exhaust the thinking budget
        try:
            raw = ai.generate_json(prompt, system_instruction=SYSTEM, max_tokens=32768, schema=schema,
                                   timeout=3600, temperature=0.3, thinking=thinking)
            break
        except Exception as exc:
            attempts.append(f"thinking={thinking}: {type(exc).__name__}: {exc}"[:200])
            if not thinking or "finish_reason=length" not in str(exc):
                raise
            log.warning("Long-form plan: %s; retrying without thinking", attempts[-1])
    plan = json.loads(raw)
    try:
        segments, rejected = check_plan(plan, cues, target_minutes)
    except ValueError as exc:  # one more turn with the reason, before the stream loses its long video
        attempts.append(f"plan rejected: {exc}"[:400])
        log.warning("Long-form plan: %s; asking once more", attempts[-1])
        plan = json.loads(ai.generate_json(
            f"{prompt}\n\nYour previous answer:\n{raw}\n\nCode rejected it: {exc}\n"
            "Answer again with the full corrected JSON that follows every rule.",
            system_instruction=SYSTEM, max_tokens=32768, schema=schema, timeout=3600,
            temperature=0.3, thinking=False))
        segments, rejected = check_plan(plan, cues, target_minutes)
    evidence = {"model": f"{getattr(ai, '_provider', '?')}/{getattr(ai, '_model', '?')}",
                "seconds": round(time.monotonic() - started, 1), "cues": len(cues),
                "proposed": len(plan.get("segments", [])), "rejected": rejected,
                "failed_attempts": attempts,
                "total_seconds": round(sum(s["end"] - s["start"] for s in segments), 1)}
    return {"title": str(plan.get("title", ""))[:100], "hook": str(plan.get("hook", ""))[:200],
            "segments": segments}, evidence
