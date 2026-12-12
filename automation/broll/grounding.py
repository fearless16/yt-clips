"""What an end-of-clip card may show: only tokens the clip's own words contain.

Hard rule (owner): every number on a card appears verbatim as a token in the clip's
output words. No inference, no number-word to digit conversion, no invented values.
`words` everywhere is `post_edit.output_words(...)` / the effects-layer list:
[{"start": s, "end": s, "text": roman}] in output seconds; a word id is its list index.
"""

from __future__ import annotations

import re
from collections import Counter

# Punctuation an ASR token may carry at its edges. "-" is NOT stripped: "-9" must stay "-9".
EDGE = ".,;:!?\"'()[]{}।…“”‘’"
NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")
DIGIT_RUN = re.compile(r"\d+")
CONTEXT_WORDS = 4


class GroundingError(ValueError):
    """A card value is not in the clip's words."""


def token(text: str) -> str:
    """The word as shown on a card: edge punctuation removed, nothing else changed."""
    return str(text).strip().strip(EDGE)


def is_roman(text: str) -> bool:
    """Roman Hinglish only: Latin letters, digits and basic punctuation (no Devanagari leak)."""
    return all(ord(ch) < 0x250 for ch in text)


def is_number_token(text: str) -> bool:
    return bool(NUMBER.fullmatch(token(text)))


def _context(words: list[dict], indexes) -> list[tuple[int, str]]:
    """Roman, digit-free neighbours in order; stops at the first digit-bearing or non-roman word."""
    out = []
    for i in indexes:
        tok = token(words[i]["text"])
        if not tok or DIGIT_RUN.search(tok) or not is_roman(tok):
            break
        out.append((i, tok))
    return out


def extract_facts(words: list[dict]) -> list[dict]:
    """Every pure-number token with +-4 words of context, verbatim, in time order.

    {"word_id", "token", "start", "end", "before": [(id, text)...], "after": [(id, text)...]}.
    Number words ("sixty four") are never converted: they are not facts here."""
    facts = []
    for i, word in enumerate(words):
        if not is_number_token(word["text"]):
            continue
        before = _context(words, range(i - 1, max(-1, i - 1 - CONTEXT_WORDS), -1))[::-1]
        after = _context(words, range(i + 1, min(len(words), i + 1 + CONTEXT_WORDS)))
        facts.append({"word_id": i, "token": token(word["text"]), "start": float(word["start"]),
                      "end": float(word["end"]), "before": before, "after": after})
    return facts


def digit_runs(text: str) -> list[str]:
    return DIGIT_RUN.findall(text)


def verify_grounding(spec, words: list[dict]) -> None:
    """Raise GroundingError unless the card is made only of the clip's own tokens.

    1. every number in spec.numbers equals the token of one of spec.source_word_ids;
    2. every digit run shown in spec.lines belongs to spec.numbers;
    3. every shown token is one of the source tokens (multiset), so no word is invented."""
    ids = list(spec.source_word_ids)
    if any(not 0 <= i < len(words) for i in ids):
        raise GroundingError(f"source_word_ids {ids} outside the clip's {len(words)} words")
    source = [token(words[i]["text"]) for i in ids]
    for number in spec.numbers:
        if number not in source:
            raise GroundingError(f"number {number!r} is not a token of its source words {source}")
    allowed_runs = {run for number in spec.numbers for run in digit_runs(number)}
    shown = [t for line in spec.lines for t in (token(p) for p in line.split())
             if t and t not in ("…", "...")]
    for line in spec.lines:
        for run in digit_runs(line):
            if run not in allowed_runs:
                raise GroundingError(f"digits {run!r} on the card are not in the clip's words")
    extra = Counter(shown) - Counter(source)
    if extra:
        raise GroundingError(f"card text {sorted(extra)} is not in the clip's words")
