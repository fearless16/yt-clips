import pytest

from automation.caption_words import tidy
from automation.language_check import banned_word, require_clean
from automation.marker_caption import group_words


@pytest.mark.parametrize("text, found", [
    ("वो चांडालों जैसा है", True), ("bhai CHAMAAR bol diya", True), ("behenchod!", True),
    ("saala kutta kya khela", False), ("BC CI ne bola", False), ("Chandigarh ka match", False), ("", False), (None, False),
])
def test_slurs_are_found_as_whole_words(text, found):
    assert bool(banned_word(text)) is found
    if found:
        with pytest.raises(ValueError, match="slur"):
            require_clean(text)
    else:
        require_clean(text)


@pytest.mark.parametrize("text, found", [
    ("wo \u091a\u0942\u0939\u0921\u093c\u093e hai", True), ("wo \u091a\u0942\u0939\u095c\u093e hai", True),   # ड़ as two codepoints, as one
    ("wo \u091a\u0942\u0939\u0921\u093e hai", True), ("\u0939\u093f\u091c\u095c\u093e", True),                  # and without its dot
    ("चाण्डाल कहीं का", True), ("भङ्गी बोला", True), ("\u201cchutiya\u201d bola", True),
    ("अबे बहन चोद क्या है", True), ("behen chod kya hai", True), ("chootiya hai", True),
    ("मेरी बहन चोट खा गई", False), ("Ben chod diya catch", False), ("मेरी बहन छोड़ गई", False), ("चूड़ा पहना", False),
    ("चमारी अट्टापट्टू ने रन बनाए", False), ("Chamari Athapaththu ka sau", False), ("वो चमारी आती है", True),
])
def test_every_spelling_of_a_slur_is_one_word_and_a_players_name_is_not_one(text, found):
    assert bool(banned_word(text)) is found


def _word(source, roman, start, end):
    return {"word": source, "roman": roman, "start": start, "end": end}


def test_split_initials_join_and_keep_their_time():
    said = [_word("के", "ke", 1.0, 1.1), _word("एल", "L", 1.15, 1.3), _word("राहुल", "Rahul", 1.35, 1.7)]
    words, changes = tidy(said)
    assert [(w["roman"], w["start"], w["end"]) for w in words] == [("KL", 1.0, 1.3), ("Rahul", 1.35, 1.7)]
    assert changes[0]["to"] == "KL" and said[0]["roman"] == "ke"
    apart = [_word("के", "ke", 1.0, 1.1), _word("एल", "L", 1.6, 1.8)]
    assert [w["roman"] for w in tidy(apart)[0]] == ["ke", "L"]


def test_names_idioms_and_marks():
    idiom = [_word(s, r, i, i + .5) for i, (s, r) in enumerate(
        [("100", "100"), ("की", "ki"), ("सीधी", "seedhi"), ("बात", "baat."), ("यासन", "yaasan?"), ("100", "100"), ("रन", "run")])]
    assert [w["roman"] for w in tidy(idiom)[0]] == ["sau", "ki", "seedhi", "baat.", "Jansen?", "100", "run"]


def test_a_sentence_end_starts_a_new_caption_line():
    said = "ladai ho jayegi. agar Rahul aaya? haan bhai"
    words = [(i * .3, i * .3 + .28, t) for i, t in enumerate(said.split())]
    lines = [[w[2] for w in g] for g in group_words(words)]
    assert [line[-1] for line in lines if line[-1][-1] in ".?"] == ["jayegi.", "aaya?"]
