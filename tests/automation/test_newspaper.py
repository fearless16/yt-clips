import pytest

from automation import edit_plan as ep
from automation import effects_layer as fx
from automation.broll import newspaper as news


def words(text, step=0.4):
    return [{"start": i * step, "end": i * step + 0.3, "text": t} for i, t in enumerate(text.split())]


@pytest.mark.parametrize("text, tag, said", [
    ("aaj to India jeet gaya bhai", "news_india_wins", True),
    ("India nahi jeeta yaar kya karein", "news_india_wins", False),
    ("agar India jeet gaya to party", "news_india_wins", False),
    ("Pakistan jeet gaya yaar kal", "news_india_wins", False),
    ("BCCI ne squad announce kar diya", "news_squad", True),
    ("squad kab announce hoga pata nahi", "news_squad", False),
    ("unki trade ho gaya hai", "news_trade", True),
    ("test match versus New Zealand chal raha", "news_preview", False),
    ("kal India versus Pakistan match hoga", "news_preview", True),
])
def test_a_headline_needs_its_own_spoken_words(text, tag, said):
    clip = words(text)
    assert any(news.spoken(tag, clip, i) is None for i in range(len(clip))) is said


def test_cards_join_the_menu_only_in_a_clip_that_speaks_the_news(monkeypatch):
    monkeypatch.setattr(news, "render_card", lambda tag, variant, **k: f"{tag}{variant}.png")
    photos = {"stadium": ["a.jpg"]}
    plain, problems = news.add_cards(photos, words("kya shot mara bhai"))
    assert plain == photos and problems == [] and "News headlines" not in ep._menu(plain)
    stock, _ = news.add_cards(photos, words("Gurnoor ka trade ho gaya hai bhai log"))
    assert stock["news_trade"] == ["news_trade0.png", "news_trade1.png"] and "news_trade" not in photos
    assert "news_trade" in ep._menu(stock)


def test_a_card_that_cannot_be_drawn_is_reported_not_fatal(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no browser")
    monkeypatch.setattr(news, "render_card", broken)
    stock, problems = news.add_cards({"stadium": ["a.jpg"]}, words("trade ho gaya"))
    assert stock == {"stadium": ["a.jpg"]} and "RuntimeError: no browser" in problems[0]


def test_code_checks_the_models_headline_and_the_rules_use_the_same_cue():
    clip = words("dekho bhai log ye sun lo aaj Gurnoor ka trade ho gaya hai aur kya chahiye tumko bolo yaar abhi ke abhi")
    stock = {"news_trade": ["t.png"], "news_injury": ["i.png"]}
    plan = {"events": [{"word": 9, "kind": "stock", "tag": "news_trade"},
                       {"word": 16, "kind": "stock", "tag": "news_injury"}]}
    events, rejected = ep.check_plan(plan, clip, 12.0, stock)
    assert [e.image for e in events] == ["t.png"]      # allowed although a player was just named
    assert "INJURY UPDATE" in rejected[0]["reason"]
    assert [(e.tag, e.start) for e in fx.plan_events(clip, 12.0, stock)] == [("news_trade", 9 * 0.4)]


def test_every_topic_has_a_headline_photos_and_drawn_art():
    template = news.TEMPLATE.read_text(encoding="utf-8")
    for tag, topic in news.TOPICS.items():
        assert tag.startswith("news_") and 1 <= len(topic.lines) <= 2 and len(topic.photos) == 2
        assert f"{topic.art}: (" in template
