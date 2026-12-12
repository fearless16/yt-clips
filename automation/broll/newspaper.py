"""Newspaper B-roll: a headline card for the few news lines a cricket Short really speaks.

Look: the owner's newspaper reference of 2026-12-12, drawn by our own HTML at full size
(templates/news.html) with the local stock photos. No player's face, no team crest, no score
and no date: those would be claims the clip does not make.

A headline is a claim too, so every topic needs its own spoken cue (`spoken`). The same table
serves the LLM menu, the code check of its picks and the cue rules. A clip that speaks no news
gets no news option at all, so its menu and prompt stay as they were. Cards are cached on disk;
a card that cannot be drawn is left off the menu with its reason, and the edit goes on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).resolve().parent / "templates/news.html"
FONT = ROOT / "assets/fonts/anton/Anton-Regular.ttf"
CACHE = ROOT / "temp/newspaper"
SIZE = (1920, 1080)
WORDS_BEFORE, WORDS_AFTER = 4, 5     # how far from the cited word its cue may be


@dataclass(frozen=True)
class Topic:
    lines: tuple[str, ...]
    about: str                       # menu text for the LLM
    cue: str                         # this must be spoken near the word
    photos: tuple[tuple[str, ...], ...]   # one card per entry; two photos are split by a torn line
    art: str = "none"
    needs: str = ""                  # this too
    never: str = ""                  # and this must not be
    mast: str = "CRICKET NEWS"


_NOT_SURE = r"nahi|nahin|nhi|not|never|agar|if|shayad|maybe|kaash"
TOPICS = {
    "news_big_update": Topic(
        ("BIG", "UPDATE"), "newspaper BIG UPDATE: the words give a news item (news, khabar, breaking, officially)",
        r"news|khabar|breaking|update|official|officially|announcement", (("f76b4d",), ("f90464",)), "question"),
    "news_india_wins": Topic(
        ("INDIA", "WINS!"), "newspaper INDIA WINS!: the words say India has won",
        r"jeet (?:gaya|gayi|gaye|liya|li)|jeeta|jeeti|jeete|won|wins", (("f2cbec",), ("5d893a",)), "star",
        needs=r"india|bharat", never=_NOT_SURE + r"|haar\w*|lost"),
    "news_squad": Topic(
        ("SQUAD", "ANNOUNCED"), "newspaper SQUAD ANNOUNCED: the words say a team or squad was announced",
        r"announce|announced|ailaan|elaan|ghoshna|ghoshit|declared?", (("33a0bf",), ("568a62",)), "squad",
        needs=r"squad|team|playing|eleven|xi|selectors?", never=_NOT_SURE, mast="TEAM NEWS"),
    "news_injury": Topic(
        ("INJURY", "UPDATE"), "newspaper INJURY UPDATE: the words are about a player's injury or fitness",
        r"injur\w*|chot|chotil|ghayal|hamstring|surgery|rehab|unfit|fitness", (("f90464",), ("33a0bf",)), "injury",
        mast="TEAM NEWS"),
    "news_trade": Topic(
        ("TRADE?", "TRANSFER?"), "newspaper TRADE? TRANSFER?: the words are about a player trade, transfer, retention or auction",
        r"trade|traded|trades|transfer|auction|retain\w*|released?", (("0c5b11",), ("5ff205",)), "trade"),
    "news_preview": Topic(
        ("MATCH", "PREVIEW"), "newspaper MATCH PREVIEW: the words set up a coming match between two teams",
        r"versus|vs|muqabla|mukabla|takkar", (("33a0bf", "568a62"), ("bee1f9", "0c5b11")), "versus",
        needs=r"hoga|hogi|honge|hone|kal|next|agla|agle|upcoming", mast="MATCH DAY"),
    "news_next_match": Topic(
        ("NEXT", "MATCH"), "newspaper NEXT MATCH: the words say when the next match is",
        r"next (?:match|game)|agla match|agle match|kal (?:ka )?match|match kal", (("1a1c65",), ("568a62",)), "calendar",
        mast="MATCH DAY"),
}


def _near(words, index, wider=0):
    around = words[max(0, index - WORDS_BEFORE - wider):index + WORDS_AFTER + wider + 1]
    return " ".join(re.sub(r"[^\w\s]", " ", w["text"]).strip() for w in around).lower()


def _says(pattern, text):
    return re.search(rf"\b(?:{pattern})\b", text) is not None


def spoken(tag, words, index):
    """None when the headline is backed by the words around `index`, else the reason it is not."""
    topic, text = TOPICS[tag], _near(words, index)
    if not _says(topic.cue, text):
        return f"no word about '{' '.join(topic.lines)}' near it"
    if topic.needs and not _says(topic.needs, text):
        return f"'{' '.join(topic.lines)}' is not fully said near it"
    # Looked for further out: a doubt at the start of the sentence counts for its end.
    if topic.never and _says(topic.never, _near(words, index, wider=4)):
        return f"the words deny or doubt '{' '.join(topic.lines)}'"
    return None


def cue_tag(words, index, stock):
    """For the cue rules: the topic whose cue begins at this word, or None."""
    ahead = " ".join(w["text"] for w in words[index:index + 3]).lower()
    return next((tag for tag, topic in TOPICS.items() if stock.get(tag)
                 and re.match(rf"(?:{topic.cue})\b", ahead) and spoken(tag, words, index) is None), None)


def _photo(prefix, stock_dir):
    return next(iter(sorted(Path(stock_dir).glob(f"{prefix}_*"))), None)


def render_card(tag, variant, *, stock_dir, cache=CACHE):
    """The card's PNG path; drawn once, then read from the cache. Raises with the reason."""
    from automation.html_render import RenderOverflow, render_html
    topic = TOPICS[tag]
    photos = [_photo(p, stock_dir) for p in topic.photos[variant]]
    if None in photos:
        raise FileNotFoundError(f"photo {topic.photos[variant]} is not in the stock folder")
    spec = {"lines": topic.lines, "mast": topic.mast, "art": topic.art, "flip": bool(variant % 2),
            "seed": int(hashlib.sha256(f"{tag}{variant}".encode()).hexdigest()[:6], 16),
            "photos": [p.resolve().as_uri() for p in photos]}
    html = (TEMPLATE.read_text(encoding="utf-8").replace("{{FONT}}", FONT.resolve().as_uri())
            .replace("{{NEWS}}", json.dumps(spec)))
    out = Path(cache) / f"{tag}_{variant}_{hashlib.sha256(html.encode('utf-8')).hexdigest()[:12]}.png"
    if not out.exists():
        part = out.with_suffix(".part.png")
        result = render_html(html, size=SIZE, out_png=part, transparent=False, assets_dir=Path(cache),
                             measure_js="async () => { await document.fonts.load('100px Anton'); return draw(); }")
        if not result["measure"]:
            raise RenderOverflow(f"{tag} headline did not fit")
        part.replace(out)
    return str(out)


def add_cards(stock, words, *, stock_dir=None, cache=CACHE):
    """(stock plus the news tags these words speak, problems). From here on the cards act as stock photos."""
    from automation.effects_layer import DEFAULT_STOCK_DIR
    merged, problems = dict(stock), []
    for tag, topic in TOPICS.items():
        if not any(spoken(tag, words, index) is None for index in range(len(words))):
            continue
        for variant in range(len(topic.photos)):
            try:
                card = render_card(tag, variant, stock_dir=stock_dir or DEFAULT_STOCK_DIR, cache=cache)
                merged.setdefault(tag, []).append(card)
            except Exception as exc:  # a missing card only shortens the menu
                problems.append(f"{tag} {variant}: {type(exc).__name__}: {exc}"[:300])
    if problems:
        log.warning("Newspaper B-roll: %d card(s) not available: %s", len(problems), "; ".join(problems))
    return merged, problems
