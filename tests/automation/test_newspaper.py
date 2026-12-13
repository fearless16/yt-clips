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
    ("KL Rahul kya replace kar sakta hai", "news_trade", True),
    ("Tilak ko captain kaun bana raha hai", "news_captain", True),
    ("captain ne toss jeeta aaj", "news_captain", False),
    ("main support nahi karunga bhai", "news_statement", True),
    ("baarish will not stop today", "news_statement", False),
    ("usne to lanka laga di", "news_lanka", True),
    ("Sri Lanka ka match dekha", "news_lanka", False),
    ("poori team dher ho gayi", "news_collapse", True),
    ("dher saare log aaye the", "news_collapse", False),
    ("Kohli ne record tod diya", "news_record", True),
    ("Gill behtar hai usse", "news_debate", True),
    ("India ne toss jeeta hai aur pehle batting", "news_india_wins", False),
    ("Sri Lanka lag raha hai ki jeetegi", "news_lanka", False),
    ("Sri Lanka lagegi ki yeh match nikaal legi", "news_lanka", False),
    ("Lanka lagataar teesra match jeet rahi", "news_lanka", False),
    ("Lanka laga tha ki haar jayegi", "news_lanka", False),
    ("Sri Lanka ki to lanka laga di", "news_lanka", True),
    ("main CSK ki lanka lagwa doonga", "news_lanka", True),
    ("unki lanka lag gayi!", "news_lanka", True),
    ("captain ne Bangladesh ke against accha khela", "news_captain", False),
    ("captain Harmanpreet ne hat-trick dekhi", "news_captain", False),
    ("captain ka hath dard kar raha", "news_captain", False),
    ("Mamata Banerjee captain ke saath", "news_captain", False),
    ("Rohit ko captain banao yaar", "news_captain", True),
    ("captain ko hata do ab", "news_captain", True),
    ("record today dekho", "news_record", False),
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
    parts = news.PARTS.read_text(encoding="utf-8")
    for tag, topic in news.TOPICS.items():
        assert tag.startswith("news_") and 1 <= len(topic.lines) <= 2 and len(topic.photos) == 2
        assert f"{topic.art}: (" in parts and topic.sub and len(topic.points) == 4 and topic.sticker


def test_a_layout_with_a_caption_strip_gets_the_full_page(monkeypatch, tmp_path):
    from automation import html_render
    drawn = []
    def fake(html, *, size, out_png, transparent, **k):
        drawn.append((size, transparent, "{{" in html, '"band": [1290, 1530]' in html))
        out_png.write_bytes(b"png")
        return {"measure": True}
    monkeypatch.setattr(html_render, "render_html", fake)
    monkeypatch.setattr(news, "_photo", lambda prefix, folder: tmp_path / f"{prefix}.jpg")
    page = news.render_card("news_trade", 0, stock_dir=tmp_path, cache=tmp_path, band=(1290, 1530))
    card = news.render_card("news_trade", 0, stock_dir=tmp_path, cache=tmp_path)
    assert page != card and drawn == [((1080, 1920), True, False, True), (news.SIZE, False, False, False)]


def _stock(at, tag="stadium"):
    return fx.Event("stock", at, 2.2, "cue", tag=tag, image="s.jpg")


def test_one_headline_and_two_photos_per_short_each_seen_for_3_to_4_seconds():
    stock = {t: [f"{t}.png"] for t in ("news_trade", "news_statement", "news_lanka", "news_record")}
    stock["stadium"] = ["s1.png", "s2.png"]
    asked = [(2.0, "a", "news_trade"), (6.0, "b", "news_statement"), (11.0, "c", "stadium"), (15.0, "d", "stadium")]
    events, skipped = fx.schedule([(t, cue, [("stock", tag)]) for t, cue, tag in asked], 40.0, stock)
    assert [(e.start, e.tag, e.duration) for e in events] == [(2.0, "news_trade", 3.5), (11.0, "stadium", 3.0)]
    assert [s["reason"] for s in skipped] == ["headline limit 1 reached", "stock limit 2 reached"]


def test_a_spoken_headline_is_shown_even_when_the_plan_forgot_it():
    clip = words("kya KL Rahul replace kar sakta hai bhai log dekho ab yeh trade ho gaya to kya hoga batao mujhe sab log abhi")
    stock = {"news_trade": ["t.png"]}
    events, note = fx.ensure_news([], clip, 12.0, stock)
    assert [(e.tag, e.start) for e in events] == [("news_trade", 4.8)] and note["instead_of"] == []      # not in the hook
    meme = fx.Event("meme", 4.5, 1.4, "haha", emoji="x", text="LMAO")
    events, _ = fx.ensure_news([meme], clip, 12.0, stock)
    assert events[0].tag == "news_trade" and events[0].start < 3 and events[1] is meme       # a reaction stays
    assert 3.0 <= events[0].duration <= 3.5 and events[0].start + events[0].duration < 4.5
    events, note = fx.ensure_news([_stock(4.5)], clip[6:], 12.0, stock)
    assert [e.tag for e in events] == ["news_trade"] and note["instead_of"] == ["stadium"]
    events, note = fx.ensure_news([_stock(1.0), _stock(8.0)], clip, 12.0, stock)
    assert [(e.tag, e.start) for e in events] == [("stadium", 1.0), ("news_trade", 4.8)]     # never a third cutaway
    planned = [_stock(8.0, "news_trade")]
    assert fx.ensure_news(planned, clip, 12.0, stock) == (planned, None)
    assert fx.ensure_news([], words("kya shot mara bhai"), 12.0, stock) == ([], None)


@pytest.mark.parametrize("said", ["aaj ke din kya hua India ne toss jeeta hai aur pehle batting karenge dekho bhai log",
                                  "aur aaj to bhai log Sri Lanka lag raha hai ki yeh match nikaal legi dekho bhai log"])
def test_no_page_is_forced_in_for_a_toss_or_for_the_country(said):
    stock = {tag: [f"{tag}.png"] for tag in news.TOPICS}
    assert fx.ensure_news([], words(said), 12.0, stock) == ([], None)


def test_the_page_covers_the_canvas_and_a_plain_photo_only_the_frame(tmp_path):
    from automation.centre_export import CAPTION_TRANSPORT_Y, FRAME, PANELS
    assert FRAME[1] + FRAME[3] < PANELS["page"][0] and CAPTION_TRANSPORT_Y < PANELS["page"][0]
    def graph(tag):
        cmd = fx.build_command("in.mp4", tmp_path / "o.mp4", [_stock(4.0, tag)], 9.0, tmp_path / tag, panels=PANELS)
        return cmd[cmd.index("-filter_complex") + 1]
    assert "s=1080x1920" in graph("news_trade") and "overlay=0:0:" in graph("news_trade")
    assert "s=1080x1920" not in graph("stadium")
