"""Words that must never go out in a Short or the long-form edit: slurs against a caste, community,
race or gender, and the strongest sexual abuse.

Owner decision 2026-12-12, after a caste slur about a player reached the top pick of a real run.
The streamer's everyday roughness ("saala", "kutta", "pichwada") is his style and stays. Measured
on 15 saved streams (198,462 words): 7 words match, so the check costs next to no clips.
"BC" is left out: the ASR writes the same letters for BCCI.

Whole words only (`\\b` breaks a Hindi word at its vowel signs). Spelling is folded first: one sound
has several Unicode spellings (ड़ is one codepoint or two, ण्ड is also ंड) and transcripts mix them.
"""

from __future__ import annotations

import re
import unicodedata

# Stems match any ending (चांडाल, चांडालों); exact words would also start harmless ones.
_STEMS = ("चांडाल", "चंडाल", "चमार", "भंगी", "चूहड़", "चुहड़", "कटुआ", "कटुए", "कटुओं", "हब्शी", "हबशी",
          "चिंकी", "हिजड़", "हिंजड़", "मादरचो", "मादरजा", "बहनचो", "बहेनचो", "भेनचो", "बेनचो", "चूतिय", "चुतिय", "चुत्य", "चूत्य",
          "रंडी", "भोसड़",
          "chandaal", "chandal", "chaandaal", "chamaar", "bhangi", "chuhda", "chuhra", "choohra", "katua", "katue",
          "habshi", "hijda", "hijra", "madarchod", "maderchod", "behenchod", "bhenchod", "bahenchod", "benchod",
          "chutiya", "chutiye", "chootiya", "chootiye", "bhosdi", "nigga", "nigger")
_EXACT = frozenset(("chamar", "chamars", "chinki", "randi"))
# One abuse heard as two words. Only the abusive verb itself counts: "बहन चोट" is an injured sister.
# Roman "ben chod" is left out: it is also Ben (Stokes) and a dropped catch.
_SPLIT = re.compile(r"(?:मादर|बहन|बहेन|भेन|बेन) चोद|(?:madar|mader|behen|bhen|bahen) chod")
_NAME = re.compile(r"(?:चमारी|chamaari) (?:अट्?टा|अत्?ता|अथाप|att?ap|athap)")  # Chamari Athapaththu, Sri Lanka
_WORD = re.compile("[\\wऀ-ॣ॰-ॿ‌‍]+")


def _fold(text: str) -> str:
    """One spelling per sound: no nukta, no joiners, a nasal before a consonant as anusvara."""
    text = re.sub("[़‌‍]", "", unicodedata.normalize("NFD", text)).casefold()
    return re.sub("ँ|[ङञण]्(?=[क-ह])", "ं", text)


_STRONG = re.compile("|".join(re.escape(_fold(stem)) for stem in _STEMS))


def banned_word(text) -> str | None:
    """The first word (or split pair) that must not be published, or None."""
    words = _WORD.findall(str(text or ""))
    folded = [_fold(word) for word in words]
    for index, word in enumerate(folded):
        pair = " ".join(folded[index:index + 2])
        if _SPLIT.match(pair):
            return " ".join(words[index:index + 2])
        if (_STRONG.match(word) or word in _EXACT) and not _NAME.match(pair):
            return words[index]
    return None


def require_clean(text) -> None:
    word = banned_word(text)
    if word:
        raise ValueError(f"contains a slur or strong abuse: {word}")
