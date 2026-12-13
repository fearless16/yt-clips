"""Newspaper B-roll: a headline card for the few news lines a cricket Short really speaks.

Look: the owner's newspaper references of 2026-12-12, drawn by our own HTML with the local stock
photos: a full-screen page (templates/page.html) with a strip torn out for the captions, or, in a
layout that names no such strip (`PANELS["page"]`), a landscape card (templates/news.html).
No player's face, no team crest, no score and no date: those would be claims the clip does not make.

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
from utils.fonts import ANTON as FONT

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).resolve().parent / "templates/news.html"
PAGE_TEMPLATE = TEMPLATE.with_name("page.html")
PARTS = TEMPLATE.with_name("news_parts.js")
CACHE = ROOT / "temp/newspaper"
SIZE, PAGE_SIZE = (1920, 1080), (1080, 1920)
SMALL_PHOTO, MOOD_PHOTOS = "568a62", ("f76b4d", "f90464")   # the page's side picture; sunset or floodlights
WORDS_BEFORE, WORDS_AFTER = 4, 5     # how far from the cited word its cue may be


@dataclass(frozen=True)
class Topic:
    lines: tuple[str, ...]
    about: str                       # menu text for the LLM
    cue: str                         # this must be spoken near the word
    photos: tuple[tuple[str, ...], ...]   # one card per entry; two photos are split by a torn line
    sub: str                         # the page's side card
    points: tuple[str, ...]          # its pinned list: subjects, never claims
    sticker: str
    art: str = "none"
    needs: str = ""                  # this too
    never: str = ""                  # and this must not be
    mast: str = "CRICKET NEWS"


_SRI = r"sri|shri|shree|siri"
_MAKE = r"ban(?:[aentw](?!rj)\w*|ke|kar)?"      # banao, banega, ban gaya; not Bangladesh, banda, Banerjee
_NOT_SURE = r"nahi|nahin|nhi|not|never|agar|if|shayad|maybe|kaash"
TOPICS = {
    "news_big_update": Topic(
        ("BIG", "UPDATE"), "newspaper BIG UPDATE: the words give a news item (news, khabar, breaking, officially)",
        r"news|khabar|breaking|update|official|officially|announcement", (("f76b4d",), ("f90464",)),
        "Ek badi khabar", ("Kya hua", "Kiske saath", "Aage kya", "Fans ki raay"), "BADI KHABAR!", "question"),
    "news_india_wins": Topic(
        ("INDIA", "WINS!"), "newspaper INDIA WINS!: the words say India has won",
        r"jeet (?:gaya|gayi|gaye|liya|li)|jeeta|jeeti|jeete|won|wins", (("f2cbec",), ("5d893a",)),
        "Jashn ka mahaul", ("Batting", "Bowling", "Fielding", "Team spirit"), "JEET GAYE!", "star",
        needs=r"india|bharat", never=_NOT_SURE + r"|haar\w*|lost|toss"),    # winning the toss is not winning
    "news_squad": Topic(
        ("SQUAD", "ANNOUNCED"), "newspaper SQUAD ANNOUNCED: the words say a team or squad was announced",
        r"announce|announced|ailaan|elaan|ghoshna|ghoshit|declared?", (("33a0bf",), ("568a62",)),
        "Nayi squad par nazar", ("Captain", "Key players", "New faces", "Big omissions?"), "SQUAD AA GAYI!", "squad",
        needs=r"squad|team|playing|eleven|xi|selectors?", never=_NOT_SURE, mast="TEAM NEWS"),
    "news_injury": Topic(
        ("INJURY", "UPDATE"), "newspaper INJURY UPDATE: the words are about a player's injury or fitness",
        r"injur\w*|chot|chotil|ghayal|hamstring|surgery|rehab|unfit|fitness", (("f90464",), ("33a0bf",)),
        "Fitness par sawaal", ("Fitness", "Recovery", "Replacement", "Next match"), "FIT YA UNFIT?", "injury",
        mast="TEAM NEWS"),
    "news_trade": Topic(
        ("TRADE?", "TRANSFER?"), "newspaper TRADE? TRANSFER?: the words are about a player trade, transfer, "
        "replacement, retention, auction or bid",
        r"trade|traded|trades|transfer|auction|retain\w*|released?|replace\w*|swap\w*|bids?|bidding|"
        r"khareed\w*|kharid\w*", (("0c5b11",), ("5ff205",)),
        "Kaun kahan jaayega?", ("Kaun aayega", "Kaun jaayega", "Kitne ka deal", "Team balance"), "DEAL YA NO DEAL?", "trade"),
    "news_captain": Topic(
        ("KAUN HAI", "CAPTAIN?"), "newspaper KAUN HAI CAPTAIN?: the words ask or argue who should be captain",
        r"captain|captaincy|kaptaan|kaptan|kaptaani|kaptani", (("33a0bf",), ("568a62",)),
        "Captaincy par behes", ("Leadership", "Experience", "Form", "Team ka bharosa"), "KAUN BANEGA?", "squad",
        needs=_MAKE + r"|hat(?! ?tri)|hat(?:a\w*|o|na|ne|eg\w*|wa\w*)|kaun|next|naya|nahi|nahin|chhod\w*|chahiye|change|captaincy|kaptaani|kaptani", mast="TEAM NEWS"),
    "news_statement": Topic(
        ("BADA", "BAYAAN!"), "newspaper BADA BAYAAN!: the speaker makes a firm personal vow or a big statement",
        r"seedhi baat|pakki baat|kasam se|likh (?:ke|kar|lo)|guarantee|bayaan|bayan|statement|"
        r"support nahi\w*|nahi\w* karunga|i will not", (("f90464",), ("bee1f9",)),
        "Seedhi baat, no bakwaas", ("Dil ki baat", "Koi filter nahi", "Fans sochenge", "Tum batao"), "SEEDHI BAAT!", "quote"),
    "news_lanka": Topic(
        ("LANKA", "LAGA DI!"), "newspaper LANKA LAGA DI!: the speaker says one side or player was wrecked (lanka laga di)",
        r"lanka (?:lag (?:ga|ja|chuk)\w*|lag(?!a+t|bhag|t)\w+(?! (?:tha|ki|jaise)\b))|dhajjiya\w*|dhulai|dho (?:diya|daala)", (("f76b4d",), ("41e8e1",)),
        "Ek spell, sab khatam", ("Wickets", "Pressure", "Momentum", "Scoreboard"), "LANKA LAG GAYI!", "none"),
    "news_collapse": Topic(
        ("BATTING", "COLLAPSE!"), "newspaper BATTING COLLAPSE!: the words say a batting side fell apart",
        r"collapse\w*|all out|dher (?:ho\w*|kar\w*)", (("41e8e1",), ("f90464",)),
        "Wicket par wicket", ("Top order", "Middle order", "Shot selection", "Pressure"), "SAB OUT!", "none", never=_NOT_SURE),
    "news_record": Topic(
        ("NAYA", "RECORD?"), "newspaper NAYA RECORD?: the words are about breaking or making a record",
        r"records?", (("5ff205",), ("f76b4d",)),
        "Record book khuli", ("Runs", "Wickets", "Average", "Legacy"), "RECORD KHATRE ME!", "star",
        needs=r"tod(?!ay)\w*|toot\w*|bana\w*|naya|break|broke|broken"),
    "news_debate": Topic(
        ("BADI", "BEHES!"), "newspaper BADI BEHES!: the words compare two players or teams",
        r"compare|comparison|behtar|better (?:hai|kaun|than|player|batsman|batter|bowler|captain)|kaun better|goat",
        (("33a0bf", "bee1f9"), ("1a1c65", "0c5b11")),
        "Kaun hai better?", ("Stats", "Big matches", "Consistency", "Tumhara vote"), "TUM BATAO!", "versus"),
    "news_preview": Topic(
        ("MATCH", "PREVIEW"), "newspaper MATCH PREVIEW: the words set up a coming match between two teams",
        r"versus|vs|muqabla|mukabla|takkar", (("33a0bf", "568a62"), ("bee1f9", "0c5b11")),
        "Takkar ki taiyaari", ("Pitch", "Toss", "Playing XI", "Match-ups"), "KAUN JEETEGA?", "versus",
        needs=r"hoga|hogi|honge|hone|kal|next|agla|agle|upcoming", mast="MATCH DAY"),
    "news_next_match": Topic(
        ("NEXT", "MATCH"), "newspaper NEXT MATCH: the words say when the next match is",
        r"next (?:match|game)|agla match|agle match|kal (?:ka )?match|match kal", (("1a1c65",), ("568a62",)),
        "Agle match ka plan", ("Pitch", "Toss", "Playing XI", "Match-ups"), "TAIYAAR HO?", "calendar",
        mast="MATCH DAY"),
}


def _plain(words, start, end):
    """The words as plain text. Sri Lanka becomes one word: the country is not "lanka laga di"."""
    said = []
    for index in range(max(0, start), min(len(words), end)):
        text = re.sub(r"[^\w\s]", " ", words[index]["text"]).strip().lower()
        if text.startswith("lanka") and index and _says(_SRI, words[index - 1]["text"].lower()):
            text = "sri" + text
        said.append(re.sub(rf"\b(?:{_SRI}) lanka\b", "srilanka", text))
    return " ".join(said)


def _near(words, index, wider=0):
    return _plain(words, index - WORDS_BEFORE - wider, index + WORDS_AFTER + wider + 1)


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
    ahead = _plain(words, index, index + 3)
    return next((tag for tag, topic in TOPICS.items() if stock.get(tag)
                 and re.match(rf"(?:{topic.cue})\b", ahead) and spoken(tag, words, index) is None), None)


def _photo(prefix, stock_dir):
    return next(iter(sorted(Path(stock_dir).glob(f"{prefix}_*"))), None)


def render_card(tag, variant, *, stock_dir, cache=CACHE, band=None):
    """The card's PNG path; drawn once, then read from the cache. Raises with the reason.

    `band` = (top, bottom) of the caption strip on the canvas: draws the full-screen page with
    that strip left open. Without it: the landscape card."""
    from automation.html_render import RenderOverflow, render_html
    topic = TOPICS[tag]
    moods = [p for p in MOOD_PHOTOS if p not in topic.photos[variant]]
    mood = moods[(list(TOPICS).index(tag) + variant + 1) % len(moods)]       # two pages in one clip differ
    wanted = [*topic.photos[variant], *([SMALL_PHOTO, mood] if band else [])]
    found = [_photo(p, stock_dir) for p in wanted]
    if None in found:
        raise FileNotFoundError(f"photo {wanted[found.index(None)]} is not in the stock folder")
    photos = found[:len(topic.photos[variant])]
    spec = {"lines": topic.lines, "mast": topic.mast, "art": topic.art, "flip": bool(variant % 2),
            "seed": int(hashlib.sha256(f"{tag}{variant}".encode()).hexdigest()[:6], 16),
            "photos": [p.resolve().as_uri() for p in photos]}
    if band:
        spec.update(band=list(band), sub=topic.sub, points=topic.points, sticker=topic.sticker,
                    small=found[-2].resolve().as_uri(), mood=found[-1].resolve().as_uri())
    html = ((PAGE_TEMPLATE if band else TEMPLATE).read_text(encoding="utf-8")
            .replace("{{FONT}}", FONT.resolve().as_uri()).replace("{{PARTS}}", PARTS.read_text(encoding="utf-8"))
            .replace("{{NEWS}}", json.dumps(spec)))
    out = Path(cache) / f"{tag}_{variant}_{hashlib.sha256(html.encode('utf-8')).hexdigest()[:12]}.png"
    if not out.exists():
        part = out.with_suffix(".part.png")
        result = render_html(html, size=PAGE_SIZE if band else SIZE, out_png=part, transparent=bool(band),
                             assets_dir=Path(cache),
                             measure_js="async () => { await document.fonts.load('100px Anton'); return draw(); }")
        if not result["measure"]:
            raise RenderOverflow(f"{tag} headline did not fit")
        part.replace(out)
    return str(out)


def add_cards(stock, words, *, stock_dir=None, cache=CACHE, band=None):
    """(stock plus the news tags these words speak, problems). From here on the cards act as stock photos."""
    from automation.effects_layer import DEFAULT_STOCK_DIR
    merged, problems = dict(stock), []
    for tag, topic in TOPICS.items():
        if not any(spoken(tag, words, index) is None for index in range(len(words))):
            continue
        for variant in range(len(topic.photos)):
            try:
                card = render_card(tag, variant, stock_dir=stock_dir or DEFAULT_STOCK_DIR, cache=cache, band=band)
                merged.setdefault(tag, []).append(card)
            except Exception as exc:  # a missing card only shortens the menu
                problems.append(f"{tag} {variant}: {type(exc).__name__}: {exc}"[:300])
    if problems:
        log.warning("Newspaper B-roll: %d card(s) not available: %s", len(problems), "; ".join(problems))
    return merged, problems
