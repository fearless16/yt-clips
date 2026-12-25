"""Per-clip YouTube Shorts packaging: title, cover words, description, tags.

Design (cancer register C4):
- One grounded LLM call per clip plus one that reads the title and cover like a
  stranger, at most one corrective retry of both. Each call has its own timeout, so a clip's packaging time is bounded per clip, never by
  a batch-wide deadline.
- Validation REPAIRS (trim, dedupe, cap) instead of blocking. The only
  rejection is a fact problem (a player/team named that nobody said), and
  that rejection routes to a deterministic template for owner review.
- Packaging never decides whether a clip is cricket: the discovery gate did
  that once, upstream.
- ``build_metadata`` is pure (no disk); ``write_metadata`` owns persistence,
  so a caller that gave up waiting can simply not write a late result.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from automation.artifacts import COVER_MAX_CHARS, COVER_MAX_WORDS, atomic_json, sha256, valid_metadata, validate_clip_id
from automation.seo.cricket_context import correct_cricket_spelling, find_canonical_entities
from utils.config import load_config
from utils.devanagari import sound_key, to_display_roman, to_roman
from utils.logger import get_logger

log = get_logger("seo")

PACKAGING_VERSION = "grounded_v9"
TITLE_LIMIT = 100           # YouTube hard limit
DESCRIPTION_BYTES = 4800    # margin under YouTube's 5000 bytes
TAG_CHARS = 500             # YouTube tag-field limit including quoting
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️]")
_HASHTAG = re.compile(r"#[^\s#]+")
_SLOP = ("you won't believe", "must watch", "gone wrong", "shocking", "watch till the end",
         "jaw-dropping", "mind-blowing", "insane moment")

# How a report talks about a clip. The speaker never says these about himself.
_NARRATOR = re.compile(r"\b(?:wali baat|ki baat|ki kahani|taan[ae]|reaction|commentary|debate|moment|"
                       r"highlights|reveal\w*|expos\w*|drama|discussion|analysis|prajjwal)\b", re.I)
TITLE_GOOD_LENGTH = 60      # a whole Hinglish sentence with its names and its verb needs about this much
ANSWER_TOKENS = 8192        # the model thinks first; at 4096 some answers were cut in the middle of the JSON
TITLE_OWN_WORDS = 0.5       # share of a title's words that were really spoken (matched by sound)

_ai = None


def _get_ai():
    global _ai
    if _ai is None:
        from utils.ai_client import AIClient
        _ai = AIClient()
    return _ai


def _settings() -> dict:
    seo = load_config().get("seo", {}) or {}
    return {
        "title_max": max(20, min(TITLE_LIMIT, int(seo.get("title_max_chars", 60)))),
        "timeout": max(10.0, float(seo.get("clip_timeout_seconds", 90))),
        "max_hashtags": max(1, int(seo.get("max_hashtags", 3))),
        "max_tags": max(3, int(seo.get("max_tags", 12))),
        "description_target": max(80, int(seo.get("description_target_chars", 350))),
    }


SYSTEM = """You package one YouTube Short from an independent Hindi/Hinglish cricket
live-commentary channel. You only describe what the clip transcript actually says.

The transcript is automatic speech recognition, mostly in Devanagari. Write your answer in
Roman letters the way viewers type Hinglish: दीदी -> "didi", तगड़ी -> "tagdi", वहां -> "wahan".
English words spoken in Hindi get their normal English spelling: कार्ड -> "card",
प्रेडिक्शन -> "prediction". Player and team names get their official spelling.

Return one JSON object, keys in this order:
{"point": str, "options": [{"title": str, "cover_text": str}, 5 of them], "description": str, "tags": [str], "hashtags": [str]}

point: first work out what he really says. One full, plain sentence: WHO or WHAT it is about,
  WHAT he says about it, and the condition or reason if there is one. No style here.
options: 5 different ways to tell exactly that point, best first. A viewer sees the title and the
  cover for one second and knows nothing about the clip. He must understand both at once.
  title: at most 60 characters. One whole sentence, the way he would say it to a friend:
  - It has the person or thing AND what is said about it. Never drop the word that carries the
    meaning (who, the verb, "agar/toh", "nahi"). When his own sentence is already clear, use it.
  - Use his own words and his attitude (angry, joking, sure of himself), not a report about him.
  - One thought only. A question or a challenge is good when he really asks it.
  - Correct everyday Hinglish grammar. Skip words the recogniser clearly got wrong.
  cover_text: 3 to 6 short words, at most 30 characters, in big letters on the picture.
  - A complete small sentence people really say out loud: the person or thing it is about AND what
    is said about it. Not keywords put side by side, not only the end of the title.
  - Same point as its title, in shorter words. It must not need the title to make sense.
  When the input has a "craving", it is the question the clip opens in the first 2 seconds and
  answers at the end. Every cover_text puts that same question to the viewer (3 to 6 words, a
  question people really say out loud), so the cover and the opening promise one thing. The
  title may state the same point; the cover must not answer the question.
  Roman Hinglish, never Devanagari. No emojis, hashtags, "|" or ALL CAPS sentences.
  Examples from other clips. Learn the difference, never reuse the lines:
  said "अगर ये कप्तान रहा ना तो मैं अगला मैच देखूंगा ही नहीं"
    wrong: title "Captain ko lekar bada bayan", cover "Match Dekhna Nahi" (who? why? words missing)
    right: title "Ye captain raha toh agla match nahi dekhunga", cover "Pehle Ye Captain Badlo"
  said "ये पंखा इतना आवाज करता है कि हेलीकॉप्टर लगता है"
    wrong: title "Pankhe ki awaaz se pareshani", cover "Pankha Helicopter" (two nouns, no meaning)
    right: title "Ye pankha hai ya helicopter?", cover "Pankha Hai Ya Helicopter"
  said "साठ बॉल में चालीस रन बनाए और बोल रहे हो पिच खराब थी"
    wrong: title "60 ball 40 run pitch blame", cover "Pitch Kharab"  (says the opposite of his point)
    right: title "60 ball me 40 run, aur galti pitch ki?", cover "Galti Pitch Ki Thi?"
description: 2-3 short sentences (~{description_target} chars): what happens or
  what is argued in the clip, then the match/stream context. Say it is independent live
  commentary/reaction. No hashtags inside the description text, no links.
tags: 5-{max_tags} specific search phrases (players, teams, match, moment type,
  Hinglish phrasing viewers would type). No single generic words like "video".
hashtags: up to {max_hashtags}, specific (e.g. "#INDvsNZ"); "#Shorts" is added for you.

Hard rule: name a player or team ONLY if it appears in the transcript or in the
source stream title/description. Never invent scores, results or quotes."""


def _system_prompt(settings: dict) -> str:
    # str.format would trip over the literal JSON braces in SYSTEM.
    text = SYSTEM
    for key in ("title_max", "description_target", "max_tags", "max_hashtags"):
        text = text.replace("{" + key + "}", str(settings[key]))
    return text


# ── grounding ────────────────────────────────────────────────────────────────

def _roman(text: object) -> str:
    return correct_cricket_spelling(to_roman(str(text or "")))


def _entities(text: str) -> set[str]:
    found = find_canonical_entities(_roman(text))
    return {name.casefold() for key in ("players", "teams") for name in found.get(key, [])}


def _ungrounded(meta: dict, evidence: str) -> list[str]:
    """Names in the packaging that nobody said. A name is grounded when the entity
    finder sees it in the evidence OR any of its name parts was actually spoken
    (the finder alone misses context such as "Arre Kohli ne"). A part spoken in
    Devanagari is matched by sound: "Titans" was said when the speech has टाइटंस."""
    allowed = _entities(evidence)
    spoken = set(re.findall(r"\w+", _roman(evidence).casefold()))
    heard = {sound_key(word) for word in re.findall(r"[\u0900-\u097f\u200c\u200d]+", evidence)}

    def said(part: str) -> bool:
        if len(part) >= 3 and part in spoken:
            return True
        sound = sound_key(part)     # under three consonants too many plain words sound alike
        return len(sound) >= 3 and sound in heard

    claimed = _entities(" ".join([meta.get("title", ""), meta.get("cover_text", ""), meta.get("description", "")]))
    return sorted(name for name in claimed - allowed
                  if not any(said(part) for part in name.split()))


# ── normalisation: repair, never block ──────────────────────────────────────

def _clean(text: object) -> str:
    text = _EMOJI.sub("", to_display_roman(str(text or "")))   # a viewer reads this
    text = re.sub(r"[*_`<>]+", "", text)                      # YouTube refuses < and > in a title or description
    return re.sub(r"[ \t]+", " ", text).strip()


def _roman_only(text: str) -> str:
    """Basic-Latin guarantee for anything a viewer reads (title, cover): drop every letter or
    combining mark outside ASCII, keep digits/punctuation/spaces, re-collapse spaces."""
    kept = "".join(ch for ch in str(text or "")
                   if ch.isascii() or not (ch.isalpha() or unicodedata.category(ch).startswith("M")))
    return re.sub(r"[ \t]+", " ", kept).strip()


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[:limit + 1].rsplit(" ", 1)[0].rstrip(" ,;:-|")
    return head or text[:limit]


def _cut_bytes(text: str, limit: int) -> str:
    raw = text.encode("utf-8")
    return text if len(raw) <= limit else raw[:limit].decode("utf-8", "ignore").rstrip()


def _hashtag(value: object) -> str:
    word = re.sub(r"[^0-9A-Za-z_]", "", to_roman(str(value or "")).lstrip("#"))
    return f"#{word}" if word else ""


def _pack_tags(values, max_tags: int) -> list[str]:
    tags, used, seen = [], 0, set()
    for value in values or []:
        tag = _clean(value).strip(",#")
        tag = tag.replace('"', "")
        key = tag.casefold()
        if not tag or key in seen or len(tag) > 100:
            continue
        cost = len(tag) + (2 if " " in tag else 0) + (1 if tags else 0)
        if used + cost > TAG_CHARS or len(tags) >= max_tags:
            break
        tags.append(tag)
        seen.add(key)
        used += cost
    return tags


def _title(value: object, settings: dict) -> str:
    return _cut(_roman_only(_HASHTAG.sub("", _clean(value))).strip(" -|:"), settings["title_max"])


def _title_fault(title: str, transcript: str) -> str:
    """Why this title reads like a report instead of the speaker, or ''. Only orders the options."""
    if len(title) < 8:
        return "too short"
    if len(title) > TITLE_GOOD_LENGTH:
        return f"longer than {TITLE_GOOD_LENGTH} characters"
    found = _NARRATOR.search(title)
    if found:
        return f"talks about the clip ({found.group(0)})"
    heard = {sound_key(word) for word in re.findall(r"\w[\w\u0900-\u097f]*", transcript)}
    words = [w for w in re.findall(r"[A-Za-z]+", title) if sound_key(w)]
    own = sum(sound_key(word) in heard for word in words)
    return "" if not words or own >= TITLE_OWN_WORDS * len(words) else f"only {own} of {len(words)} words were spoken"


def _cover_fault(cover: str) -> str:
    """Why the cover would be cut or cannot be a phrase, or ''. Only orders the options."""
    count = len(cover.split())
    if not 2 <= count <= COVER_MAX_WORDS:
        return f"cover has {count} words"
    return f"cover longer than {COVER_MAX_CHARS} characters" if len(cover) > COVER_MAX_CHARS else ""


def _options(raw: dict, transcript: str, settings: dict) -> list[dict]:
    """The model's title + cover pairs, the ones without a fault first (its own order otherwise kept)."""
    found, seen = [], set()
    values = raw.get("options") if isinstance(raw.get("options"), list) else []
    for value in [*values, raw]:
        value = value if isinstance(value, dict) else {}
        whole = _title(value.get("title"), {"title_max": 1000})      # judged before it is cut
        title, cover = _cut(whole, settings["title_max"]), _roman_only(_clean(value.get("cover_text")))
        if title and title.casefold() not in seen:
            seen.add(title.casefold())
            found.append({"title": title, "cover_text": cover,
                          "title_fault": _title_fault(whole, transcript), "cover_fault": _cover_fault(cover)})
    return sorted(found, key=_faults)


def _faults(option: dict) -> int:
    return bool(option["title_fault"]) + bool(option["cover_fault"])


CHECK = """You check packaging for a YouTube Short from a Hinglish cricket streamer. You get the point he
makes in the clip and numbered options (title + cover words). Be strict: most options fail something.

For every option, read ONLY its title and cover like a viewer who has not seen the clip, then answer:
  "cover_says": what the cover words alone tell that viewer, as one plain sentence
  "cover_ok": true only if that is a whole thought, is natural spoken Hinglish, and agrees with the point.
     Keywords side by side ("Captain Support Nahi") are false. A missing who or verb that leaves
     the viewer guessing is false.
  "title_ok": true only if the title is a correct natural sentence a real fan would type, tells who or
     what it is about, and agrees with the point.
Every option makes the same point, so the title and the cover are chosen separately:
  "best_title": the number of the title that tells the main thing he says in the point most clearly, not
     a side detail or half of it (0 if no title is ok)
  "best_cover": the number of the cover a viewer understands fastest and that fits best_title (0 if none).
     When the input has a "craving", the cover must ask that question; one that does not is false.
Return JSON: {"options": [{"n": int, "cover_says": str, "cover_ok": bool, "title_ok": bool}],
  "best_title": int, "best_cover": int}"""


def _checked(ai, options: list[dict], point: str, settings: dict, craving: str = "") -> tuple[list[dict], str]:
    """The options, first the clearest title with the clearest cover, and what is wrong when one is missing.
    A failed check costs nothing: the order stays."""
    listed = [{"n": n, "title": o["title"], "cover_text": o["cover_text"]} for n, o in enumerate(options, 1)]
    try:
        asked = {"craving": craving} if craving else {}
        answer = json.loads(ai.generate_json(json.dumps({"point": point, **asked, "options": listed}, ensure_ascii=False),
                                             CHECK, max_tokens=ANSWER_TOKENS, timeout=settings["timeout"]))
        votes = {int(v["n"]): v for v in answer["options"]}
        best = [int(answer.get(key) or 0) for key in ("best_title", "best_cover")]
    except Exception as exc:
        log.warning("title check skipped: %s: %s", type(exc).__name__, exc)
        return options, ""
    for n, option in enumerate(options, 1):
        vote = votes.get(n) or {}
        if vote.get("title_ok") is not True:
            option["title_fault"] = option["title_fault"] or "not a clear, natural sentence"
        if vote.get("cover_ok") is not True:
            option["cover_fault"] = option["cover_fault"] or (
                f"not clear to a stranger (reads as: {str(vote.get('cover_says') or '?')[:120]})")

    def first(fault: str, pick: int) -> dict:
        return min(enumerate(options, 1), key=lambda item: (bool(item[1][fault]), item[0] != pick))[1]

    title, cover = first("title_fault", best[0]), first("cover_fault", best[1])
    chosen = {**title, "cover_text": cover["cover_text"], "cover_fault": cover["cover_fault"]}
    return [chosen, *options], "" if not _faults(chosen) else (
        "not clear to someone who has not seen the clip: " + "; ".join(
            f"title '{o['title']}': {o['title_fault'] or 'ok'}, cover '{o['cover_text']}': {o['cover_fault'] or 'ok'}"
            for o in options[:3]))


def normalise(raw: dict, settings: dict | None = None) -> dict:
    """Coerce an LLM answer into upload-safe metadata. Never raises on style."""
    settings = settings or _settings()
    title = _title(raw.get("title"), settings)
    words = (_cut(" ".join(_roman_only(_clean(raw.get("cover_text"))).split()[:COVER_MAX_WORDS]), COVER_MAX_CHARS).split()
             or [w for w in title.split() if re.search(r"[0-9A-Za-z]", w)][:2])
    hashtags = []
    for value in ["#Shorts", *(raw.get("hashtags") or [])]:
        tag = _hashtag(value)
        if tag and tag.casefold() not in {h.casefold() for h in hashtags}:
            hashtags.append(tag)
    hashtags = hashtags[:settings["max_hashtags"]]
    body = _HASHTAG.sub("", _clean(raw.get("description"))).strip()
    body = re.sub(r"\n{3,}", "\n\n", body)
    description = _cut_bytes(body, DESCRIPTION_BYTES - 200)
    description = (description + "\n\n" + " ".join(hashtags)).strip()
    return {"title": title, "cover_text": " ".join(words), "description": description,
            "tags": _pack_tags(raw.get("tags"), settings["max_tags"]), "hashtags": hashtags}


def _problems(meta: dict, evidence: str) -> list[str]:
    """Fact problems only. Style is already repaired by normalise()."""
    problems = []
    if len(meta["title"]) < 8:
        problems.append("title is empty or too short")
    if not meta["cover_text"]:
        problems.append("cover_text is empty")
    if len(_HASHTAG.sub("", meta["description"]).strip()) < 30:
        problems.append("description is empty")
    lowered = meta["title"].casefold()
    if any(phrase in lowered for phrase in _SLOP):
        problems.append("title uses clickbait filler instead of the clip's premise")
    missing = _ungrounded(meta, evidence)
    if missing:
        problems.append("names not said in the clip or source: " + ", ".join(missing))
    return problems


# ── deterministic fallback ──────────────────────────────────────────────────

_MOMENT_WORDS = ("wicket", "out", "six", "chhakka", "four", "chauka", "catch", "century",
                 "fifty", "drop", "review", "drs", "no ball", "run out", "bowled", "lbw")


def _match_label(video_title: str) -> str:
    teams = find_canonical_entities(_roman(video_title)).get("teams", [])
    return " vs ".join(teams[:2]) if teams else "Cricket"


def template_metadata(transcript: str, video_title: str = "", video_description: str = "",
                      settings: dict | None = None) -> dict:
    """Honest, grounded packaging built only from what was said. Owner reviews it."""
    settings = settings or _settings()
    text = _clean(correct_cricket_spelling(to_display_roman(str(transcript or ""))))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\s{2,}", text) if len(s.split()) >= 3]
    hook = sentences[0] if sentences else (text or "Live cricket reaction")
    label = _match_label(video_title)
    title = _cut(f"{label}: {hook}" if label != "Cricket" else hook, settings["title_max"])
    low = text.casefold()
    moment = next((w for w in _MOMENT_WORDS if re.search(rf"\b{re.escape(w)}\b", low)), "")
    cover = moment.title() if moment else " ".join(title.split()[:2])
    found = find_canonical_entities(_roman(" ".join([transcript, video_title])))
    description = (f"{_cut(text, 260)}\n\nIndependent live commentary reaction"
                   + (f" from {label}." if label != "Cricket" else "."))
    tags = [*found.get("players", []), *found.get("teams", []),
            f"{label} reaction" if label != "Cricket" else "cricket reaction",
            "cricket shorts", "hindi cricket commentary"]
    hashtags = ["#Shorts", _hashtag(label.replace(" vs ", "vs")) if label != "Cricket" else "#Cricket"]
    return normalise({"title": title, "cover_text": cover, "description": description,
                      "tags": tags, "hashtags": hashtags}, settings)


# ── public API ──────────────────────────────────────────────────────────────

def _prompt(transcript: str, video_title: str, video_description: str, feedback: list[str], craving: str = "") -> str:
    # The model gets the words as they were transcribed. A letter-by-letter Roman copy
    # ("sundara deedee", "tagaree") hides the word, and the model copies that spelling.
    payload = {"clip_transcript": correct_cricket_spelling(str(transcript or ""))[:6000],
               "source_stream_title": correct_cricket_spelling(str(video_title or ""))[:300],
               "source_stream_description": correct_cricket_spelling(str(video_description or ""))[:1500]}
    if craving:
        payload["craving"] = craving
    if feedback:
        payload["fix_these_problems_from_your_last_answer"] = feedback
    return json.dumps(payload, ensure_ascii=False)


def build_metadata(clip_id: str, transcript: str, video_title: str = "",
                   video_description: str = "", craving: str = "") -> dict:
    """Return complete metadata. Never raises for provider or quality problems.
    `craving` (a complete loop's question, see automation/beats.py) is what the cover asks."""
    craving = str(craving or "").strip()
    settings = _settings()
    evidence = " ".join([transcript, video_title, video_description])
    system = _system_prompt(settings)
    feedback: list[str] = []
    error, kept, thinking = "", None, None      # None: as configured
    for _attempt in range(2):
        try:
            ai = _get_ai()
            raw = json.loads(ai.generate_json(_prompt(transcript, video_title, video_description, feedback, craving),
                                              system, max_tokens=ANSWER_TOKENS, timeout=settings["timeout"],
                                              thinking=thinking))
            if not isinstance(raw, dict):
                raise ValueError("response is not a JSON object")
            options = _options(raw, transcript, settings)
            point = _clean(raw.get("point"))
            unclear = ""
            if point and len(options) > 1:
                options, unclear = _checked(ai, options, point, settings, craving)
            # A name nobody said costs only that option while another one is clean.
            options.sort(key=lambda option: bool(_ungrounded(option, evidence)))
            best = options[0] if options else {}
            meta = normalise({**raw, "title": best.get("title"), "cover_text": best.get("cover_text")}, settings)
            feedback = _problems(meta, evidence)
            if not feedback:
                meta.update(point=point, title_options=options[1:], title_fault=best.get("title_fault", ""),
                            cover_fault=best.get("cover_fault", ""),
                            seo_method="llm", provider=getattr(ai, "_last_provider", None),
                            model=getattr(ai, "_last_model", None))
                kept = meta          # its facts are right, so it beats a template even when it is unclear
                if not unclear:
                    break
                feedback = [unclear]
            error = "; ".join(feedback)
            log.warning("[%s] SEO answer needs correction: %s", clip_id, error)
        except Exception as exc:  # provider/parse failure: carry the real reason (A6/A13)
            error = f"{type(exc).__name__}: {str(exc) or repr(exc)}"
            log.warning("[%s] SEO provider attempt failed: %s", clip_id, error)
            if not isinstance(exc, ValueError):     # an unreadable answer is worth one more try, an outage is not
                break
            thinking = False    # the same request would fail the same way; thinking is what eats the tokens
    if kept:
        return _finish(kept, transcript, video_title, video_description, craving)
    log.warning("[%s] SEO fell back to template packaging (owner review): %s", clip_id, error)
    meta = template_metadata(transcript, video_title, video_description, settings)
    meta.update(seo_method="template", seo_error=error)
    return _finish(meta, transcript, video_title, video_description, craving)


def _finish(meta: dict, transcript: str, video_title: str, video_description: str, craving: str = "") -> dict:
    meta.update(is_shorts=True, ai_generated=meta.get("seo_method") == "llm",
                packaging_version=PACKAGING_VERSION, metadata_valid=True,
                seo_inputs={"transcript": transcript, "video_title": video_title,
                            "video_description": video_description, **({"craving": craving} if craving else {})})
    return meta


def write_metadata(output_dir: str | Path, clip_id: str, meta: dict) -> dict:
    """Persist metadata (with gameplay credit) and clear any legacy failure marker."""
    from automation.cricket_gameplay import append_gameplay_credit

    validate_clip_id(clip_id)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = append_gameplay_credit(dict(meta), out / f"{clip_id}_gameplay.json")
    if not valid_metadata(meta):
        raise ValueError(f"{clip_id}: refusing to write structurally invalid metadata")
    atomic_json(out / f"{clip_id}_metadata.json", meta)
    (out / f"{clip_id}_seo_failed.json").unlink(missing_ok=True)
    return meta


def _cover_evidence(clip: Path) -> dict | None:
    """What the machine wrote about the cover it drew. None: a person put the picture there.

    Evidence from before 2026-12-24 has no hash of the picture and counts as the machine's.
    """
    try:
        evidence = json.loads(clip.with_name(f"{clip.stem}_cover.json").read_text(encoding="utf-8"))
        drawn = evidence.get("cover_sha256")
        return evidence if drawn in (None, sha256(clip.with_name(f"{clip.stem}_thumb.jpg"))) else None
    except (OSError, ValueError, AttributeError):
        return None


def _a_person_chose(clip: Path) -> bool:
    """The owner approved or rejected this clip, or made its cover: its words are no longer ours to change."""
    from automation.release_review import owner_decided

    return owner_decided(clip) or (clip.with_name(f"{clip.stem}_thumb.jpg").exists()
                                   and _cover_evidence(clip) is None)


def _repackage(clip: Path, meta: dict, *, legacy: bool) -> bool:
    """Write new packaging, and retire a cover that shows other words. False: a person decided meanwhile."""
    from automation.release_review import retire_cover
    from automation.youtube_delivery import delivery_lock

    with delivery_lock(clip):
        if not legacy and _a_person_chose(clip):    # an approval can land during the LLM call
            return False
        evidence = _cover_evidence(clip)
        if evidence is not None and evidence.get("text") != meta.get("cover_text"):
            retire_cover(clip)      # first: after a crash the cover is missing and redrawn, never wrong
        write_metadata(clip.parent, clip.stem, meta)
    return True


def retry_failed_seo(output_dir: str, include_templates: bool = True) -> dict:
    """Upgrade template packaging and legacy failure markers once the provider is back.

    Clips that already have a delivery receipt are never repackaged. Neither is a template a
    person has decided on. When the cover words change, the cover stage draws a new cover.
    """
    out = Path(output_dir)
    total = recovered = 0
    if not out.is_dir():
        return {"recovered": 0, "total": 0}
    stems = {p.name.removesuffix("_seo_failed.json") for p in out.glob("*_seo_failed.json")}
    if include_templates:
        stems |= {p.name.removesuffix("_metadata.json") for p in out.glob("*_metadata.json")}
    for stem in sorted(stems):
        try:
            validate_clip_id(stem)  # the filename is the identity, never the payload
        except ValueError:
            continue
        clip = out / f"{stem}.mp4"
        if clip.with_name(f"{stem}_delivery.json").exists():
            continue
        marker = clip.with_name(f"{stem}_seo_failed.json")
        meta_path = clip.with_name(f"{stem}_metadata.json")
        source = None
        try:
            if marker.exists():
                source = json.loads(marker.read_text(encoding="utf-8"))
            elif include_templates and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("seo_method") == "template" and not _a_person_chose(clip):
                    source = meta.get("seo_inputs") or {}
        except (OSError, ValueError) as exc:
            log.warning("[retry] %s unreadable: %s", stem, exc)
            continue
        if source is None:
            continue
        total += 1
        meta = build_metadata(stem, str(source.get("transcript", "")),
                              str(source.get("video_title", "")), str(source.get("video_description", "")),
                              str(source.get("craving", "")))
        if meta["seo_method"] == "template" and not marker.exists():
            continue  # still no provider: keep the existing template untouched
        try:
            # A legacy marker always resolves: LLM packaging, or a template for owner review (A4).
            if not _repackage(clip, meta, legacy=marker.exists()):
                log.info("[retry] %s: the owner decided while it was being repackaged; kept as it is", stem)
                continue
        except (OSError, ValueError, RuntimeError) as exc:      # RuntimeError: an upload holds the lock
            log.error("[retry] %s could not be written: %s", stem, exc)
            continue
        recovered += meta["seo_method"] == "llm"
    return {"recovered": recovered, "total": total}
