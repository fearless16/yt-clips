"""hinglish_converter.py — High-fidelity Hindi to Hinglish transliteration.

Converts Devanagari Hindi text (e.g., from YouTube auto-generated captions)
into natural, conversational, modern Roman-script Hinglish
(e.g., "Ye kya hai yaar", "Aur bhai kya scene", "Picchle match me jo nar-sanhaar hua tha").

Uses local high-speed LLM (via llama-swap at 127.0.0.1:8081/v1) with a fast,
robust rule-based phonetic fallback if LLM is unavailable.
"""

import logging
import re

from utils.devanagari import to_display_roman

log = logging.getLogger("hinglish_converter")

# Common cricket & conversational Hindi terms mapped for clean, standard Hinglish
COMMON_TERMS = {
    "नरसंहार": "nar-sanhaar",
    "पलटवार": "palat-waar",
    "ताजातन": "taaza",
    "ताजा": "taaza",
    "एपिसोड": "episode",
    "क्रिकेट": "cricket",
    "मैच": "match",
    "न्यूजीलैंड": "New Zealand",
    "इंडिया": "India",
    "भारतीय": "Bhartiya",
    "खिलाड़ी": "khilaadi",
    "विकेट": "wicket",
    "गेंदबाज": "gendbaaz",
    "बल्लेबाज": "ballebaaz",
    "छक्का": "chhakka",
    "चौका": "chauka",
    "ओवर": "over",
    "रन": "run",
    "कप्तान": "captain",
    "इंतजार": "intezaar",
    "हाजिर": "haazir",
    "स्वस्थ": "swasth",
    "मस्त": "mast",
    "टेलीकास्ट": "telecast",
    "रिपीट": "repeat",
    "ब्रेक": "break",
    "दिन": "din",
    "घड़ी": "ghadi",
    "साल": "saal",
    "आज": "aaj",
    "कल": "kal",
    "भाई": "bhai",
    "नमस्कार": "namaskar",
    "यार": "yaar",
}

# Devanagari to Roman phonetic mapping table for offline fallback
_PUNCTUATION = "।॥.,!?;:\"'()[]-…"
_BARE_END = re.compile("[क-ह]़?$")


def rule_based_transliterate(text: str) -> str:
    """Readable Roman text without an LLM: known words first, the rest from utils.devanagari."""
    words = []
    for word in str(text or "").split():
        bare = word.strip(_PUNCTUATION)
        known = COMMON_TERMS.get(bare)
        if known is not None:
            words.append(word.replace(bare, known).replace("।", "."))
            continue
        roman = to_display_roman(word)
        # Hindi does not speak the "a" of a last bare consonant: पंत is "pant", not "panta".
        if _BARE_END.search(bare) and len(bare) > 1:
            roman = re.sub(r"(?<=[a-z])a(?=[^a-z]*$)", "", roman)
        words.append(roman)
    return " ".join(words)
