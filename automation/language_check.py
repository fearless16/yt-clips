"""Words that must never go out in a Short or the long-form edit: slurs against a caste, community,
race or gender, and the strongest sexual abuse.

Owner decision 2026-12-12, after a caste slur about a player reached the top pick of a real run.
The streamer's everyday roughness ("saala", "kutta", "pichwada") is his style and stays. Measured
on 15 saved streams (198,462 words): 7 words match, so the check costs next to no clips.
"BC" is left out: the ASR writes the same letters for BCCI.

Whole words only, and Devanagari is matched as written: `\\b` breaks a Hindi word at its vowel signs.
"""

from __future__ import annotations

import re

# Stems match any ending (चांडाल, चांडालों); exact words would also start harmless ones.
_STEMS = ("चांडाल", "चाण्डाल", "चंडाल", "चण्डाल", "चमार", "भंगी", "चूहड़", "कटुआ", "कटुए", "कटुओं", "हब्शी", "हबशी",
          "चिंकी", "हिजड़", "हिंजड़", "मादरचो", "मादरजा", "बहनचो", "बहेनचो", "भेनचो", "बेनचो", "चूतिय", "चुतिय",
          "रंडी", "रण्डी", "भोसड़", "भोसडी",
          "chandaal", "chandal", "chaandaal", "chamaar", "bhangi", "chuhda", "katua", "katue", "habshi", "hijda",
          "hijra", "madarchod", "maderchod", "behenchod", "bhenchod", "bahenchod", "benchod", "chutiya", "chutiye",
          "bhosdi", "nigga", "nigger")
_EXACT = frozenset(("chamar", "chamars", "chinki", "randi"))
_STRONG = re.compile("|".join(re.escape(stem) for stem in _STEMS), re.IGNORECASE)


def banned_word(text) -> str | None:
    """The first word that must not be published, or None."""
    for word in re.split(r"[\s।,.!?\"'()\[\]:;/-]+", str(text or "")):
        if word and (_STRONG.match(word) or word.casefold() in _EXACT):
            return word
    return None


def require_clean(text) -> None:
    word = banned_word(text)
    if word:
        raise ValueError(f"contains a slur or strong abuse: {word}")
