# -*- coding: utf-8 -*-
"""Devanagari->Roman transliteration contract tests."""

import pytest

from utils.devanagari import has_devanagari, sound_key, to_roman


def test_latin_text_passes_through():
    assert to_roman("Pant OUT hote hi pudiya band!") == "Pant OUT hote hi pudiya band!"


def test_has_devanagari_detection():
    assert has_devanagari("ये छक्का था")
    assert not has_devanagari("ye chhakka tha")


def test_cricket_vocabulary_becomes_searchable():
    roman = to_roman("छक्का विकेट चौका शतक")
    assert "chhaka" in roman or "chhakkaa" in roman
    assert "vike" in roman          # विकेट -> vikeTa/viket
    assert "shatak" in roman


def test_player_names_transliterate():
    roman = to_roman("विराट कोहली ने बुमराह को छक्का मारा")
    assert "viraa" in roman.replace(" ", "")[:8] or "viraat" in roman
    assert "bumaraa" in roman or "bumrah" in roman


def test_mixed_script_line():
    roman = to_roman("ये DEBATE बेकार है")
    assert "DEBATE" in roman            # latin preserved verbatim
    assert not has_devanagari(roman)


def test_cluster_kya_reads_like_hinglish():
    roman = to_roman("क्या बात है")
    assert roman.startswith("ky")


def test_empty_and_none_safe():
    assert to_roman("") == ""
    assert to_roman(None) == ""


# ── nukta, candra vowels, no-leak guarantee ─────────────────────────────────

import unicodedata

from utils.devanagari import to_display_roman

# Built from code points so no editor/tool can normalise the inputs under test.
NUKTA = chr(0x093C)
JA, JA_NUKTA = chr(0x091C), chr(0x095B)          # ज and the precomposed ज़
RA, U_MATRA, UU_MATRA = chr(0x0930), chr(0x0941), chr(0x0942)
NYUU = chr(0x0928) + chr(0x094D) + chr(0x092F) + UU_MATRA     # न्यू
ZARUUR = JA_NUKTA + RA + UU_MATRA + RA                        # ज़रूर (precomposed)


def _no_devanagari(text: str) -> bool:
    return not any("\u0900" <= ch <= "\u097F" for ch in text)


def test_precomposed_nukta_letter_u095b_is_transliterated():
    assert to_roman(JA_NUKTA) == "za"
    assert to_roman(NYUU + JA_NUKTA) == to_roman(NYUU + JA + NUKTA)   # precomposed == decomposed
    assert _no_devanagari(to_roman("".join(chr(c) for c in range(0x0958, 0x0960))))


def test_nukta_consonant_keeps_its_vowel():
    assert to_roman(ZARUUR) == "zaroora"              # inherent vowel kept, like आज -> aaja
    assert to_roman(JA + NUKTA + RA + UU_MATRA + RA) == "zaroora"
    assert to_roman(chr(0x095E)) == "fa"              # फ़
    assert to_roman(chr(0x0915) + NUKTA) == "qa"      # क़
    assert to_roman(chr(0x095C) + chr(0x0940)) == "ree"   # ड़ + ी


def test_independent_candra_vowels():
    assert to_roman(chr(0x0911)) == "o"
    assert to_roman(chr(0x090D)) == "e"
    assert to_roman(chr(0x090E)) == "e"
    assert to_roman(chr(0x0912)) == "o"
    assert to_roman(chr(0x0911) + chr(0x092B)).startswith("o")


def test_existing_scheme_unchanged_for_plain_input():
    assert to_roman("आज") == "aaja"
    assert to_roman("क्या") == "kyaa"


def test_every_devanagari_code_point_is_removed():
    for cp in range(0x0900, 0x0980):
        ch = chr(cp)
        for sample in (ch, "क" + ch, ch + "क", "क" + ch + "ा", f"a {ch} b"):
            assert _no_devanagari(to_roman(sample)), hex(cp)
            assert _no_devanagari(to_display_roman(sample)), hex(cp)
    everything = "".join(chr(cp) for cp in range(0x0900, 0x0980))
    assert _no_devanagari(to_roman(everything))
    assert _no_devanagari(to_roman(unicodedata.normalize("NFD", everything)))


def test_danda_and_digits_become_ascii():
    assert to_roman("हाँ" + chr(0x0964)).endswith(".")
    assert to_roman("१२३") == "123"


# ── display roman (English loanwords) ───────────────────────────────────────

def test_display_roman_maps_loanwords_to_english():
    assert to_display_roman("ट्रेड") == "trade"
    assert to_display_roman(NYUU + JA_NUKTA) == "news"
    assert to_display_roman(NYUU + JA) == "news"
    assert to_display_roman("बीसीसीआई") == "BCCI"
    assert to_display_roman("ऑफिशियल") == "official"
    assert to_display_roman("ऑफिशियली") == "officially"
    assert to_display_roman("क्लियर") == "clear"
    assert to_display_roman("प्लेयर") == "player"
    assert to_display_roman("मैच") == "match"
    assert to_display_roman("वर्ल्ड कप") == "world cup"
    assert to_display_roman("टी20") == "T20"


def test_display_roman_ignores_punctuation_and_nukta_variants():
    assert to_display_roman("ट्रेड" + chr(0x0964)) == "trade."
    assert to_display_roman(NYUU + JA + NUKTA) == "news"       # decomposed nukta
    assert to_display_roman(NYUU + JA_NUKTA) == "news"         # precomposed nukta


def test_display_roman_falls_back_to_phonetic_and_keeps_latin():
    assert to_display_roman("आज") == "aaja"
    assert to_display_roman("Pant OUT hote hi") == "Pant OUT hote hi"
    assert to_display_roman("ये BCCI है") == to_roman("ये") + " BCCI " + to_roman("है")
    assert to_display_roman("") == "" and to_display_roman(None) == ""


def test_display_roman_is_ascii_for_the_bad_real_transcript():
    bad = f"ट्रेड {NYUU + JA_NUKTA} बीसीसीआई ऑफिशियली क्लियर अ प्लेयर ट्रेड"
    out = to_display_roman(bad)
    assert out == "trade news BCCI officially clear a player trade"
    assert out.isascii()


def test_nasal_and_visarga_keep_the_inherent_vowel():
    """पंत came out as "pnta": the nasal sign was treated as a vowel sign."""
    for source, roman in (("पंत", "panta"), ("पंड्या", "pandyaa"), ("रंग", "ranga"), ("संजू", "sanjoo"),
                          ("हँस", "hansa"), ("दुःख", "duhkha"), ("अतः", "atah"), ("मैं", "main"),
                          ("नहीं", "naheen"), ("टाइटंस", "taaitansa")):
        assert to_roman(source) == roman, source


@pytest.mark.parametrize("spoken, written", [
    ("गुजरात", "Gujarat"), ("टाइटंस", "Titans"), ("कैपिटल्स", "Capitals"), ("वॉरियर्स", "Warriorz"),
    ("कोहली", "Kohli"), ("बुमराह", "Bumrah"), ("वाल्टर", "Walter"), ("सूर्यवंशी", "Suryavanshi"),
])
def test_sound_key_is_the_same_for_both_scripts(spoken, written):
    assert sound_key(spoken) == sound_key(written) != ""


def test_sound_key_keeps_different_words_apart():
    assert sound_key("खेल") != sound_key("Kohli")
    assert sound_key("गुजरात") != sound_key("Punjab")
