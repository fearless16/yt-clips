"""Devanagari -> Roman (Hinglish) transliteration.

Whisper transcribes Hindi commentary in Devanagari script, but every
downstream signal in this repo — emotion/cricket keyword lists, the
content-angle classifier, SEO grounding aliases — operates on Roman-Hinglish
text. Transliterate once at transcript load so the whole system sees the same
script the channel actually speaks.

Scheme: pragmatic huntergian-free Hinglish (schwa dropped word-finally,
aspiration preserved: छ->chh, ठ->th), matching how the audience types.

Guarantee: ``to_roman(x)`` never contains a character in U+0900-097F.

``to_display_roman`` is for text a viewer READS (titles, covers): English
loanwords spoken in Hindi (ट्रेड, न्यूज़, बीसीसीआई ...) come out as the real
English spelling instead of phonetic Hinglish. The table only SPELLS what was
said, it never translates (बल्लेबाज is "ballebaaz", not "batter").
"""

import re
import unicodedata

# Independent vowels
_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    # candra / short vowels used for English sounds (ऑफिशियल, बैट, ऍक्शन)
    "ऑ": "o", "ऍ": "e", "ऎ": "e", "ऒ": "o", "ॲ": "a", "ऄ": "a",
    "ऌ": "li", "ॠ": "ri", "ॡ": "li", "ॐ": "om",
}

# Consonants (inherent 'a' handled by vowel-sign logic below)
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
    # rare letters that NFD leaves as-is (ज्ञ-style extras, Sindhi/Kashmiri)
    "ॹ": "z", "ॺ": "g", "ॻ": "g", "ॼ": "j", "ॾ": "d", "ॿ": "b",
}

# consonant + nukta (U+093C). NFD turns U+0958-095F into these pairs.
_NUKTA = "़"
_NUKTA_CONSONANTS = {
    "क": "q", "ख": "kh", "ग": "g", "ज": "z", "फ": "f", "ड": "r", "ढ": "rh",
    "न": "n", "र": "r", "ळ": "l",
}

# Vowel signs (matras)
_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ृ": "ri",
    "ॉ": "o", "ॅ": "e", "ॊ": "o",
    "ं": "n", "ँ": "n", "ः": "h", "़": "",
    "ॕ": "e", "ॖ": "u", "ॗ": "u", "ॢ": "li", "ॣ": "li", "ॄ": "ri",
    "ऀ": "n", "ॆ": "e",
}

# These follow a vowel, they are not one: पंत is p+a+n+t, so the inherent 'a' stays.
_POST_VOWEL = {"ऀ", "ँ", "ं", "ः"}

# Other symbols that must not leak as Devanagari.
_SYMBOLS = {"।": ".", "॥": ".", "॰": ".", "ऽ": ""}
_DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}

_NUKTA_ABBREVIATIONS = _NUKTA
_KEEP = {"्"}  # virama handled explicitly


def _is_consonant(ch: str) -> bool:
    return ch in _CONSONANTS


def _transliterate_word(word: str) -> str:
    word = unicodedata.normalize("NFD", word)
    out: list[str] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if ch == "्":  # virama: suppress inherent vowel
            i += 1
            continue
        if ch in _VOWELS:
            out.append(_VOWELS[ch])
            i += 1
            continue
        if ch in _CONSONANTS:
            base = _CONSONANTS[ch]
            i += 1
            if i < n and word[i] == _NUKTA:  # ज़ -> z, फ़ -> f ...
                base = _NUKTA_CONSONANTS.get(ch, base)
                i += 1
                while i < n and word[i] == _NUKTA:
                    i += 1
            nxt = word[i] if i < n else ""
            # implicit 'a' unless virama or matra follows
            if nxt == "्":
                out.append(base)
                i += 1
                continue
            if nxt in _MATRAS and nxt not in _POST_VOWEL:
                out.append(base + _MATRAS[nxt])
                i += 1
            else:
                out.append(base + "a")
            # nasal/visarga signs sit on the vowel, written or inherent
            while i < n and word[i] in _POST_VOWEL:
                out.append(_MATRAS[word[i]])
                i += 1
            continue
        if ch in _MATRAS:  # stray matra (word start) — rare
            out.append(_MATRAS[ch])
        elif ch in _DIGITS:
            out.append(_DIGITS[ch])
        elif ch in _SYMBOLS:
            out.append(_SYMBOLS[ch])
        elif "ऀ" <= ch <= "ॿ" or ch in "‌‍":
            pass  # accent marks, unknown letters, joiners: never leak Devanagari
        else:
            out.append(ch)  # latin/digits/punctuation untouched
        i += 1
    return "".join(out)


_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]+")
# A spoken word: Devanagari (joiners allowed inside) plus glued ASCII digits ("टी20").
_WORD_RE = re.compile(r"[ऀ-ॿ][ऀ-ॿ‌‍]*[0-9]*")


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(str(text or "")))


def to_roman(text: str) -> str:
    """Transliterate every Devanagari token; leave Latin text untouched."""
    src = str(text or "")
    if not _DEVANAGARI_RE.search(src):
        return src
    return _WORD_RE.sub(lambda m: _transliterate_word(m.group(0)), src)


# Letters that spell one sound in Roman Hinglish ("Capitals"/"kaipitalsa", "Walter"/"vaaltara").
# Aspirates stay apart from a plain letter + "h", so "khel" never sounds like "Kohli".
_SOUNDS = (("chh", "C"), ("ch", "C"), ("sh", "S"), ("kh", "K"), ("gh", "G"), ("th", "t"), ("dh", "d"),
           ("ph", "f"), ("bh", "B"), ("jh", "J"), ("ck", "k"), ("c", "k"), ("q", "k"), ("x", "ks"),
           ("w", "v"), ("z", "s"))


def sound_key(word: str) -> str:
    """Consonant frame of one word, the same for its Devanagari and its English spelling.

    For COMPARING only: गुजरात and "Gujarat" both give "gjrt". Vowels are dropped because
    that is where the two spellings differ (inherent 'a', matra length).
    """
    text = re.sub(r"[^a-z]", "", to_roman(word).casefold())
    for letters, sound in _SOUNDS:
        text = text.replace(letters, sound)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiouy]", "", text))


# ── English loanwords spoken in Hindi → real English spelling ────────────────

_LOANWORDS_RAW = {
    # news / transfers / board
    "ट्रेड": "trade", "ट्रेडिंग": "trading", "ट्रांसफर": "transfer", "डील": "deal",
    "न्यूज़": "news", "न्यूज": "news", "अपडेट": "update", "ब्रेकिंग": "breaking",
    "वायरल": "viral", "ट्रेंडिंग": "trending", "लाइव": "live", "वीडियो": "video",
    "बीसीसीआई": "BCCI", "आईसीसी": "ICC", "आईपीएल": "IPL", "डीआरएस": "DRS",
    "एलबीडब्ल्यू": "LBW", "टी20": "T20", "टी10": "T10", "वनडे": "one day", "ओडीआई": "ODI",
    "ऑफिशियल": "official", "ऑफिशियली": "officially", "अनाउंस": "announce",
    "अनाउंसमेंट": "announcement", "क्लियर": "clear", "बोर्ड": "board",
    "मैनेजमेंट": "management", "डिसीजन": "decision", "कंट्रोवर्सी": "controversy",
    "फ्रेंचाइजी": "franchise", "रिटेन": "retain", "रिटेंशन": "retention",
    "रिलीज": "release", "ऑक्शन": "auction", "मेगा": "mega", "ट्विस्ट": "twist",
    "शॉक": "shock", "सरप्राइज": "surprise", "प्रेशर": "pressure", "इंजरी": "injury",
    "इंजर्ड": "injured", "रिटायर": "retire", "रिटायरमेंट": "retirement",
    "रिकॉर्ड": "record", "सेलेक्शन": "selection", "सिलेक्शन": "selection",
    "सेलेक्टर": "selector", "सिलेक्टर": "selector", "स्क्वाड": "squad",
    "फिटनेस": "fitness", "फॉर्म": "form", "डेब्यू": "debut", "रिएक्शन": "reaction",
    "कमेंट्री": "commentary", "कमेंट": "comment", "हाइलाइट्स": "highlights",
    "फैन": "fan", "फैंस": "fans",
    # players / roles
    "प्लेयर": "player", "प्लेयर्स": "players", "कैप्टन": "captain", "कोच": "coach",
    "बॉलर": "bowler", "बैटर": "batter", "बैट्समैन": "batsman", "बल्लेबाज": "ballebaaz",
    "ओपनर": "opener", "ऑलराउंडर": "allrounder", "कीपर": "keeper",
    "विकेटकीपर": "wicketkeeper", "स्पिनर": "spinner", "पेसर": "pacer",
    "फील्डर": "fielder", "अंपायर": "umpire", "क्रिकेटर": "cricketer", "क्रिकेट": "cricket",
    # match words
    "मैच": "match", "मैचेस": "matches", "टीम": "team", "स्कोर": "score", "रन": "run",
    "रन्स": "runs", "आउट": "out", "रिव्यू": "review", "कैच": "catch", "ड्रॉप": "drop",
    "विकेट": "wicket", "विकेट्स": "wickets", "ओवर": "over", "ओवर्स": "overs",
    "सिक्स": "six", "फोर": "four", "सेंचुरी": "century", "फिफ्टी": "fifty",
    "फाइनल": "final", "सेमीफाइनल": "semifinal", "सेमी": "semi", "सीरीज": "series",
    "टॉस": "toss", "पिच": "pitch", "बॉल": "ball", "बाउंड्री": "boundary",
    "इनिंग्स": "innings", "बैटिंग": "batting", "बॉलिंग": "bowling",
    "फील्डिंग": "fielding", "टेस्ट": "Test", "पावरप्ले": "powerplay", "यॉर्कर": "yorker",
    "बाउंसर": "bouncer", "स्पिन": "spin", "वाइड": "wide", "हैट्रिक": "hattrick",
    "लीग": "league", "प्लेऑफ": "playoff", "प्लेऑफ्स": "playoffs", "क्वालीफायर": "qualifier",
    "एलिमिनेटर": "eliminator", "चेज": "chase", "टारगेट": "target",
    "पार्टनरशिप": "partnership", "स्टेडियम": "stadium", "ग्राउंड": "ground",
    "ट्रॉफी": "trophy", "चैंपियन": "champion", "चैंपियंस": "champions",
    "वर्ल्ड": "world", "कप": "cup",
}


def _lex_key(word: str) -> str:
    """NFD, no nukta/punctuation/joiners, so ASR spelling variants meet one key."""
    word = unicodedata.normalize("NFD", word)
    return re.sub(r"[़।॥॰‌‍]", "", word)


_LOANWORDS = {_lex_key(k): v for k, v in _LOANWORDS_RAW.items()}


def to_display_roman(text: str) -> str:
    """Roman text for READING: loanwords become English, the rest falls back to to_roman.

    Latin text is unchanged. Every Devanagari part comes out as ASCII.
    """
    src = str(text or "")
    if not _DEVANAGARI_RE.search(src):
        return src

    def _sub(match: re.Match) -> str:
        word = match.group(0)
        english = _LOANWORDS.get(_lex_key(word))
        if english is not None:
            trail = "." if re.search(r"[।॥]$", word) else ""
            return english + trail
        return _transliterate_word(word)

    return _WORD_RE.sub(_sub, src)
