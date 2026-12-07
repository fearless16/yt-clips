"""Local-LLM fix of misheard cricket names in a source transcript (C14).

The source transcript is YouTube's caption track first (``transcript.fetch``),
whisper.cpp only when no captions exist. Captions read well but still mishear
proper nouns ("प्रभु सिमरन" for Prabhsimran). The local model (llama-swap,
``ai.provider: local``) reads the transcript in chunks and returns only the lines
it would change; every change is checked before it is applied:

* the line index exists in the chunk,
* the line keeps its numbers and its script, adds or drops no words, and no new
  word mixes scripts ("प्रजwal"), and
* every changed word sounds like the word it replaces: their romanised letters
  are ``MIN_NAME_SIMILARITY`` alike ("मुस्ताक" -> "मुश्ताक" 0.94), which a swap to
  another person fails ("मोहसिन" -> "मोहम्मद" 0.59),

so a model that rewrites, translates or swaps one name for another cannot change
the transcript.
A failed call leaves those lines as they were; two failed calls in a row stop the
pass (the local server is down), so it never blocks the pipeline. Every applied and
rejected change is returned as evidence and stored with the transcript.
"""

import json
import logging
import re
import time
from difflib import SequenceMatcher

from automation.speech_alignment import _anchor_key

log = logging.getLogger("transcript_fix")

CHUNK_LINES = 100
# Set 2026-12-06 from 10 hand-labelled Devanagari pairs (real mishearing fixes
# 0.83-0.94, wrong-person swaps and model garbage 0.31-0.67). Small sample (A7):
# applied/rejected counts are stored with every transcript to re-measure it.
MIN_NAME_SIMILARITY = 0.75
MAX_CONSECUTIVE_FAILURES = 2

SYSTEM = (
    "You fix speech-recognition errors in the caption transcript of a Hindi/English "
    "cricket livestream. Fix ONLY misheard or misspelt cricket proper nouns: player "
    "names, team names, venues and tournaments. Keep everything else exactly as it is: "
    "the same script (Devanagari stays Devanagari), the same other words, the same "
    "numbers, no translation, no rewording, no added words. Lines are numbered. "
    'Return JSON {"fixes": [{"i": <line number>, "text": "<the whole corrected line>"}]} '
    'listing ONLY lines you changed; {"fixes": []} when nothing needs fixing.'
)

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_DIGITS = re.compile(r"\d+")


def _devanagari_share(text):
    letters = [c for c in text if c.isalpha()]
    return sum(bool(_DEVANAGARI.match(c)) for c in letters) / len(letters) if letters else 0.0


def check_fix(before, after):
    """Reason the fix is rejected, or None when it only re-spells sound-alike words."""
    after = (after or "").strip()
    if not after:
        return "empty line"
    if after == before.strip():
        return "unchanged"
    if sorted(_DIGITS.findall(after)) != sorted(_DIGITS.findall(before)):
        return "numbers changed"
    if _devanagari_share(after) < _devanagari_share(before) - 0.3:
        return "script changed"
    old_words, new_words = before.split(), after.split()
    matcher = SequenceMatcher(None, old_words, new_words, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace":
            return "words added or removed"
        for word in new_words[j1:j2]:
            letters = [c for c in word if c.isalpha()]
            if any(_DEVANAGARI.match(c) for c in letters) and any(c.isascii() for c in letters):
                return "mixed-script word"
        old, new = _anchor_key("".join(old_words[i1:i2])), _anchor_key("".join(new_words[j1:j2]))
        if old != new and SequenceMatcher(None, old, new, autojunk=False).ratio() < MIN_NAME_SIMILARITY:
            return "not a sound-alike fix"
    return None


def fix_transcript_names(segments, ai=None, chunk_lines=CHUNK_LINES):
    """Return (segments, evidence). Segments are changed in place only by
    validated fixes; evidence lists every applied and rejected change."""
    evidence = {"method": "local LLM cricket-name fix", "chunks": 0, "applied": [],
                "rejected": [], "failed_chunks": 0, "seconds": 0.0}
    lines = [i for i, s in enumerate(segments or []) if str(s.get("text", "")).strip()]
    if not lines:
        return segments, evidence
    if ai is None:
        from utils.ai_client import AIClient
        ai = AIClient()
    evidence["model"] = f"{getattr(ai, '_provider', '?')}/{getattr(ai, '_model', '?')}"
    started, failures = time.monotonic(), 0
    for offset in range(0, len(lines), chunk_lines):
        chunk = lines[offset:offset + chunk_lines]
        evidence["chunks"] += 1
        prompt = "Transcript lines:\n" + "\n".join(f"{i}: {segments[i]['text']}" for i in chunk)
        try:
            raw = ai.generate_json(prompt, system_instruction=SYSTEM, max_tokens=4096,
                                   timeout=300, thinking=False, temperature=0)
            fixes = json.loads(raw).get("fixes")
            if not isinstance(fixes, list):
                raise ValueError("no fixes list")
            failures = 0
        except Exception as exc:  # a failed chunk keeps its lines; the pass goes on
            evidence["failed_chunks"] += 1
            failures += 1
            log.warning("Transcript name fix: chunk %d failed: %s", evidence["chunks"], exc)
            if failures >= MAX_CONSECUTIVE_FAILURES:
                evidence["stopped"] = f"{failures} chunks failed in a row: {exc}"
                break
            continue
        allowed = set(chunk)
        for fix in fixes:
            index = fix.get("i") if isinstance(fix, dict) else None
            if isinstance(index, str) and index.strip().isdigit():
                index = int(index)
            if index not in allowed:
                evidence["rejected"].append({"i": index, "reason": "line not in chunk"})
                continue
            before, after = segments[index]["text"], str(fix.get("text", ""))
            reason = check_fix(before, after)
            if reason == "unchanged":
                continue
            if reason:
                evidence["rejected"].append({"i": index, "before": before, "after": after, "reason": reason})
                continue
            segments[index]["text"] = after.strip()
            evidence["applied"].append({"i": index, "before": before, "after": after.strip()})
    evidence["seconds"] = round(time.monotonic() - started, 1)
    log.info("Transcript name fix: %d applied, %d rejected, %d/%d chunks failed in %.0fs",
             len(evidence["applied"]), len(evidence["rejected"]), evidence["failed_chunks"],
             evidence["chunks"], evidence["seconds"])
    return segments, evidence


def main(argv=None):
    """Fix a saved transcript file in place (the first original is kept as .bak)."""
    import argparse
    import shutil
    from pathlib import Path
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--force", action="store_true", help="run again even if already fixed")
    args = parser.parse_args(argv)
    data = json.loads(args.transcript.read_text(encoding="utf-8"))
    if data.get("name_fix") and not args.force:
        print("Already fixed; use --force to run again")
        return 0
    segments, evidence = fix_transcript_names(data.get("segments") or [])
    if evidence.get("stopped"):
        print("Stopped:", evidence["stopped"])
        return 1
    backup = args.transcript.with_suffix(args.transcript.suffix + ".bak")
    if not backup.exists():  # keep the first original; --force must not overwrite it
        shutil.copy2(args.transcript, backup)
    data.update(segments=segments, name_fix=evidence)
    args.transcript.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in evidence.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
