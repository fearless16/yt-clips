"""Fixed spellings for caption words, applied after the model has romanized them.

Every rule is a small table of mistakes seen in real Shorts, so a new one is one more line.
Word times never change: joined initials keep the first word's start and the last word's end.
"""

from __future__ import annotations

# Spoken letter by letter; the ASR sometimes writes each letter as its own word.
INITIALS = {("के", "एल"): "KL", ("एम", "एस"): "MS", ("ए", "बी"): "AB", ("एम", "आई"): "MI",
            ("आर", "सी", "बी"): "RCB", ("सी", "एस", "के"): "CSK", ("के", "के", "आर"): "KKR",
            ("एस", "आर", "एच"): "SRH", ("जी", "टी"): "GT", ("डी", "आर", "एस"): "DRS",
            ("आई", "पी", "एल"): "IPL", ("आई", "सी", "सी"): "ICC", ("बी", "सी", "सी", "आई"): "BCCI"}
# Player names the Hindi ASR writes as another sound. Only non-words belong here.
NAMES = {"यासन": "Jansen", "यानसन": "Jansen", "यान्सन": "Jansen", "यानसेन": "Jansen", "जानसेन": "Jansen"}
# One spelling for words the model writes two ways, or confuses with a neighbour (भले / भोले).
SPELLING = {"नहीं": "nahi", "यह": "yeh", "वो": "woh", "वह": "woh", "भले": "bhale", "भोले": "bhole",
            "कुछ": "kuch", "पहली": "pehli", "नीचे": "neeche", "जाएगी": "jayegi", "जाएगा": "jayega"}
# "100 की सीधी बात" is the idiom "sau ki seedhi baat", not a score.
SAU = {("100", "की", "सीधी", "बात"), ("100", "बात", "की", "एक")}
_EDGE = "।,.!?\"' "


def _source(word):
    return str(word.get("word", word.get("text", ""))).strip().strip(_EDGE)


def _spelled(word, roman):
    """`roman` with the sentence mark the model gave the word."""
    old = str(word["roman"]).rstrip()
    return roman + (old[-1] if old[-1:] in ".,!?" else "")


def tidy(words):
    """(words, corrections). Words are dicts with start, end, word and roman; the input is not changed."""
    out, corrections, i = [], [], 0
    sources = [_source(w) for w in words]
    while i < len(words):
        size = next((len(key) for key in sorted(INITIALS, key=len, reverse=True)
                     if tuple(sources[i:i + len(key)]) == key), 0)
        # Letters are said in one breath; "ke ... L" across a pause is something else.
        if size and all(b["start"] - a["end"] <= .25 for a, b in zip(words[i:i + size], words[i + 1:i + size])):
            first, last = words[i], words[i + size - 1]
            word = {**first, "end": last["end"], "word": " ".join(sources[i:i + size]),
                    "roman": _spelled(last, INITIALS[tuple(sources[i:i + size])])}
        else:
            size, word = 1, dict(words[i])
            source = sources[i]
            fixed = NAMES.get(source) or SPELLING.get(source)
            if tuple(sources[i:i + 4]) in SAU:
                fixed = "sau"
            if fixed:
                word["roman"] = _spelled(word, fixed)
        before = " ".join(str(w["roman"]) for w in words[i:i + size])
        if word["roman"].casefold() != before.casefold():
            corrections.append({"id": i, "from": before, "to": word["roman"], "start": word["start"]})
        out.append(word)
        i += size
    return out, corrections
