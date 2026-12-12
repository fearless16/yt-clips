"""Titles and cover text are Roman-only; English loanwords keep their English spelling."""

from automation.seo import seo

SETTINGS = {"title_max": 100, "description_target": 400, "max_tags": 15, "max_hashtags": 3}
JA_NUKTA = chr(0x095B)                                   # precomposed ज़
NYUUZ = chr(0x0928) + chr(0x094D) + chr(0x092F) + chr(0x0942) + JA_NUKTA   # न्यूज़
BAD = f"ट्रेड {NYUUZ} बीसीसीआई ऑफिशियली क्लियर अ प्लेयर ट्रेड"


def test_bad_real_transcript_gives_ascii_title_and_cover():
    meta = seo.template_metadata(BAD, settings=SETTINGS)
    assert meta["title"].isascii() and meta["cover_text"].isascii()
    lowered = meta["title"].casefold()
    assert "trade" in lowered and "news" in lowered and "BCCI" in meta["title"]
    assert 1 <= len(meta["cover_text"].split()) <= 3
    assert meta["description"].isascii()


def test_normalise_strips_non_latin_letters_from_title_and_cover():
    meta = seo.normalise({"title": "Kohli " + chr(0x0911) + "x Hindi " + chr(0x0928) + " 2026",
                          "cover_text": "ABC " + chr(0x4E2D) + "文 now", "description": "d" * 50}, SETTINGS)
    assert meta["title"].isascii() and meta["cover_text"].isascii()
    assert "2026" in meta["title"]
    assert meta["cover_text"] == "ABC now"


def test_cover_text_falls_back_to_first_two_title_words_when_emptied():
    meta = seo.normalise({"title": "Big trade news today", "cover_text": chr(0x4E2D) + chr(0x6587),
                          "description": "d" * 50}, SETTINGS)
    assert meta["cover_text"] == "Big trade"


def test_words_that_became_empty_are_dropped():
    meta = seo.normalise({"title": "Trade " + chr(0x4E2D) + " news", "cover_text": "x",
                          "description": "d" * 50}, SETTINGS)
    assert meta["title"] == "Trade news"
