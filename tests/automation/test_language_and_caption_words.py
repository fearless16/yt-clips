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
