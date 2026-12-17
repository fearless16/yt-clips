"""The local LLM's edit plan for a Short: which spoken moments get a meme
reaction or a stock cutaway.

The model only makes the creative choice, citing word ids it was given.
Everything else is checked here, in code: the word exists, the style and the
stock tag are on the menu, the tag has enabled images, and the timing rules
of `effects_layer.schedule` (one effect at a time, gaps, limits, the closing
seconds). Rendering stays deterministic (ffmpeg, `effects_layer.render`).

A plan that fails to parse falls back to the cue rules, and the evidence says
so with the error; it is never silent.
"""

import json
import logging
import time

from automation import effects_layer as fx
from automation.broll import newspaper

log = logging.getLogger(__name__)

# Reaction stickers the model may choose: id -> (emoji, caption, when to use).
MEME_STYLES = {
    "cooked": ("\U0001F480", "BRO GOT COOKED", "a player or team got hammered, roasted, embarrassed"),
    "lmao": ("\U0001F602", "LMAO", "the speaker tells a joke or laughs (a blunder is why_bro, not lmao)"),
    "insane": ("\U0001F92F", "INSANE", "something unbelievable, a record, a crazy stat"),
    "fire": ("\U0001F525", "ON FIRE", "a six, a big hit, someone in great form"),
    "gone": ("\U0001F631", "GONE!", "a wicket, bowled, a big player out"),
    "pain": ("\U0001F62D", "PAIN", "a loss, heartbreak, a fan's sadness"),
    "wait_what": ("\U0001F633", "WAIT WHAT?", "a surprising twist or claim"),
    "goat": ("\U0001F410", "GOAT", "praise of a legend's greatness"),
    "why_bro": ("\U0001F926", "WHY BRO", "a silly decision, a blunder, a bad shot, a player who threw it away"),
}
# Stock tags, with what the pictures show (they never show a named player).
STOCK_TAGS = {
    "stadium": "a cricket stadium or ground",
    "crowd": "a cricket crowd in the stands",
    "india_fans": "Indian fans with flags",
    "big_shot": "a batter hitting a big shot",
    "wicket": "stumps broken, a wicket falling",
    "bowling": "a bowler running in or delivering",
    "batting": "a batter at the crease",
    "fielding": "a fielder diving or catching",
    "celebration": "players or fans celebrating",
    "sad": "a dejected player or fan",
}

# Stock tags whose photos show a person doing the action. On a line about a
# named player such a photo would pose as that player, so code rejects it.
PERSON_TAGS = {"batting", "big_shot", "bowling", "fielding", "celebration", "sad", "wicket",
               "walk_off", "keeper_appeal", "drama", "gully"}
# Capitalized caption words that are not people.
NOT_NAMES = {"world", "cup", "india", "indian", "test", "new", "zealand", "australia", "england",
             "pakistan", "south", "africa", "west", "indies", "sri", "lanka", "ipl", "t20", "odi",
             "instagram", "youtube", "holi", "diwali", "bhai", "yaar", "ok", "i", "ddip"}


def _player_tokens():
    from automation.seo.cricket_context import CRICKET_PLAYERS, CRICKET_SPELLING_CORRECTIONS
    tokens = {t.lower() for name in CRICKET_PLAYERS for t in name.split() if len(t) >= 4}
    tokens |= {alias for alias, target in CRICKET_SPELLING_CORRECTIONS.items()
               if " " not in alias and {t.lower() for t in target.split()} & tokens}
    return tokens


def named_player_near(words, index, before=5.0, after=1.0):
    """The caption word that names a player within `before`/`after` seconds, or None."""
    players, at = _player_tokens(), words[index]["start"]
    for word in words:
        if at - before <= word["start"] <= at + after:
            text = word["text"].strip(".,!?'\"")
            parts = set(text.lower().split())  # one caption word can hold two: "New Zealand"
            if parts & players or (text[:1].isupper() and not parts <= NOT_NAMES):
                return text
    return None


SYSTEM = """You are the video editor for a Hindi/Hinglish cricket Shorts channel.
You get one Short's words with ids and times. Pick the few moments where a reaction
sticker (meme) or a cricket stock photo (stock) makes the viewer feel what was just said.

Rules:
- React to what was JUST said: cite the id of the word that triggers it.
- Meme only for a real reaction moment (roast, joke, shock, big hit, wicket, sadness).
  At most 2 memes. Use only the styles listed.
- Stock only when the words talk about a place or action the photo shows. At most 4.
  Stock photos are generic. When a player was named in the last few seconds, the
  line is about that player: use a meme, a place photo (stadium, ground, crowd,
  india_fans) or nothing - never an action photo (batting, big_shot, bowling,
  fielding, celebration, sad), it would pose as that player. Code rejects those.
- Leave the first 1 second and the last 2 seconds clean. Keep 3+ seconds between effects.
- Pacing: about one effect every 6-8 seconds where the words support it (a 30 s Short
  gets 3-5). Stock photos keep the gameplay panel fresh while the speaker talks about
  grounds, shots, bowling, fans. A weak pick is worse than none.
Answer only JSON:
{"events": [{"word": <id>, "kind": "meme"|"stock", "style": <meme style>|null,
  "tag": <stock tag>|null, "why": "<short reason, quoting the words>"}]}"""


def _menu(stock):
    memes = "\n".join(f"- {name}: {emoji} {caption} - {when}"
                      for name, (emoji, caption, when) in MEME_STYLES.items())
    tags = "\n".join(f"- {tag}: {about}" for tag, about in STOCK_TAGS.items() if stock.get(tag))
    news = "\n".join(f"- {tag}: {topic.about}" for tag, topic in newspaper.TOPICS.items() if stock.get(tag))
    if news:  # only in a clip that speaks such news (newspaper.add_cards)
        tags += f"\nNews headlines (kind stock; allowed on a named player's news, cite the news word):\n{news}"
    return f"Meme styles:\n{memes}\n\nStock tags (photos available):\n{tags or '- none'}"


def build_prompt(words, duration, stock):
    lines, line = [], []
    for index, word in enumerate(words):
        line.append(f"w{index}@{word['start']:.1f} {word['text']}")
        if len(line) == 8:
            lines.append("  ".join(line))
            line = []
    if line:
        lines.append("  ".join(line))
    return (f"{_menu(stock)}\n\nClip length: {duration:.1f} s\nWords (id@seconds word):\n"
            + "\n".join(lines))


def _word_index(value):
    if isinstance(value, str):
        value = value.strip().lstrip("wW")
        value = int(value) if value.isdigit() else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _meme_choice(item, words, index, stock):
    if item.get("style") not in MEME_STYLES:
        return None, OFF_MENU
    emoji, caption, _ = MEME_STYLES[item["style"]]
    return (emoji, caption), None


def _stock_choice(item, words, index, stock):
    tag = item.get("tag")
    is_news = tag in newspaper.TOPICS
    if tag not in STOCK_TAGS and not is_news:
        return None, OFF_MENU
    if not stock.get(tag):
        return None, f"no enabled images tagged {tag}"
    if is_news and (unsaid := newspaper.spoken(tag, words, index)):
        return None, unsaid
    if tag in PERSON_TAGS and (name := named_player_near(words, index)):
        return None, f"action photo on a line about {name}"
    # Any photo that lands on the name itself reads as that player.
    if not is_news and (name := named_player_near(words, index, 0.0, 0.0)):
        return None, f"photo on the name {name}"
    return tag, None


OFF_MENU = "kind/style/tag not on the menu"
# How the LLM's pick of each effect kind is checked: (value for effects_layer.schedule, why it was refused).
CHOICES = {"meme": _meme_choice, "stock": _stock_choice}


def check_plan(plan, words, duration, stock, *, seed="", **limits):
    """Turn the model's JSON into Events; every dropped item gets a reason."""
    rejected, candidates = [], []
    items = plan.get("events") if isinstance(plan, dict) else None
    if not isinstance(items, list):
        raise ValueError("plan has no events list")
    for item in items:
        if not isinstance(item, dict):
            rejected.append({"item": item, "reason": "not an object"})
            continue
        index, kind = _word_index(item.get("word")), item.get("kind")
        if index is None or not 0 <= index < len(words):
            rejected.append({"item": item, "reason": "word id not in the clip"})
            continue
        # A list or object here cannot be looked up; one bad item must not cost the whole plan.
        item = {**item, **{k: None for k in ("style", "tag") if not isinstance(item.get(k), str)}}
        choice = CHOICES.get(kind) if isinstance(kind, str) else None
        value, reason = choice(item, words, index, stock) if choice else (None, OFF_MENU)
        if reason:
            rejected.append({"item": item, "reason": reason})
            continue
        cue = " ".join(w["text"] for w in words[index:index + 3])
        candidates.append((words[index]["start"], cue, [(kind, value)]))
    limits.setdefault("head_guard", 1.0)
    limits.setdefault("tail_guard", 2.0)
    events, skipped = fx.schedule(candidates, duration, stock, seed=seed, **limits)
    return events, rejected + skipped


def plan_with_llm(words, duration, stock, *, ai=None, seed="", thinking=True, temperature=None):
    """(events, evidence). The LLM picks moments; code checks and places them.

    An answer nobody can read is asked for once more; a pick that breaks a rule is only dropped."""
    evidence = {"planner": "local LLM edit plan", "rejected": []}
    started = time.monotonic()
    try:
        if ai is None:
            from utils.ai_client import AIClient
            ai = AIClient()
        evidence["model"] = f"{getattr(ai, '_provider', '?')}/{getattr(ai, '_model', '?')}"
        # SEO threads use the same single LLM slot; ungated, this call's timeout would count their queue time.
        from utils import llm_gate
        for last in (False, True):
            try:
                with llm_gate.stage_scope(getattr(ai, "_provider", ""), priority=llm_gate.PRIORITY_EDIT_PLAN,
                                          label=f"edit_plan:{seed}", budget_s=300) as gate:
                    raw = ai.generate_json(build_prompt(words, duration, stock), system_instruction=SYSTEM,
                                           max_tokens=8192, timeout=300, thinking=thinking and not last,
                                           temperature=temperature)
                if gate is not None:
                    evidence["llm_gate"] = gate.evidence()
                plan = json.loads(raw)
                events, evidence["rejected"] = check_plan(plan, words, duration, stock, seed=seed)
                break
            except ValueError as exc:  # unreadable; a dead server is no ValueError and goes to the cue rules
                if last:
                    raise
                evidence["retry"] = f"{type(exc).__name__}: {exc}"[:300]
        evidence["proposed"] = len(plan["events"])
        evidence["why"] = [str(item.get("why", ""))[:160] for item in plan["events"]
                           if isinstance(item, dict)]
    except Exception as exc:  # the cue rules still give the Short its effects
        evidence.update(planner="cue rules (LLM plan failed)",
                        error=f"{type(exc).__name__}: {exc}"[:300])
        log.warning("Edit plan: LLM plan failed, using cue rules: %s", evidence["error"])
        events = fx.plan_events(words, duration, stock, seed=seed)
    evidence["seconds"] = round(time.monotonic() - started, 1)
    evidence["events"] = [{"kind": e.kind, "start": e.start, "cue": e.cue,
                           "style": e.text or None, "tag": e.tag or None} for e in events]
    return events, evidence
