"""Effects pass over a finished Short (stadium or centred 16:9 layout): stock cutaways, one small
emoji reaction, soft sound hits and (stadium layout) a progress bar.

The pass runs on the encoded clip, after the gated render, so it never moves a
cut or a caption. Events come from the clip's own words: a word or phrase
picks a stock tag or a reaction. Nothing is invented without a spoken cue.

    events = plan_events(words, duration, load_stock_index())
    cmd = build_command(src, out, events, duration, scratch)
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import wave
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from automation.broll.newspaper import TOPICS, cue_tag
from automation.stadium_layout import GAMEPLAY, HOST
from utils.fonts import ARIAL_BOLD, EMOJI

ROOT = Path(__file__).resolve().parents[1]
STOCK_INDEX = ROOT / "assets/stock/cricket_stock_index.json"
DEFAULT_STOCK_DIR = Path.home() / "CricketStockImages"
STICKER_PX = 112           # emoji size on screen: a reaction beside the words, never bigger than the face
STICKER_CANVAS = 200       # room for the outline, the shadow and the pop's overshoot, so nothing is cut off
FPS = 30
SAMPLE_RATE = 48000
# Inset inside the panel art so its angular border stays visible.
PANEL_INSET = 10
STADIUM_PANELS = {"host": HOST, "cutaway": GAMEPLAY, "inset": PANEL_INSET}
CINEMATIC_ENOUGH = 3
# One look for every stock photo: deeper contrast, cool shadows, warm light, darker corners.
GRADE = ("eq=contrast=1.12:saturation=1.12:brightness=-0.01:gamma=0.97,"
         "colorbalance=rs=-0.04:bs=0.06:rh=0.06:bh=-0.05,vignette=PI/5")
DISSOLVE = 0.2             # s; a photo melts in and out, it never pops or flashes
# Few cutaways, each long enough to take in (owner, 2026-12-12: "poora scene polluted nahi rakhna",
# then "3-4 second screen pe dikhe").
MAX_STOCK, STOCK_SECONDS = 2, 3.0   # cutaways per Short, the newspaper page included
MAX_NEWS, NEWS_SECONDS = 1, 3.5
MIN_CUTAWAY = 3.0          # s; with less room than this the cutaway is left out
HOST_BACK = 1.0            # s; the host is seen again before the next effect
PAGE_IN = 0.12             # s; a full-screen page drops onto the picture
PROGRESS_Y = 1838
PROGRESS_H = 8
# Delivery QC's ceiling is -1 dBTP (true peak). A sample-peak limiter at -2 dBFS let SFX
# transients reach -0.08 dBTP after AAC, failing QC and discarding the whole finish.
# Limit on a 4x oversampled signal (inter-sample peaks become samples) with encoder headroom.
TRUE_PEAK_LIMITER = ("aresample=192000,alimiter=limit=0.66:attack=1:release=50:level=disabled,"
                     "aresample=48000")

# (pattern over roman words, stock tag). First match wins; phrases first.
STOCK_CUES = [
    (r"world cup|final|stadium|ground", "stadium"),
    (r"fans?|crowd|public|janta", "crowd"),
    (r"india|bharat|team india", "india_fans"),
    (r"six|chakka|chhakka|boundary|four|chauka", "big_shot"),
    (r"bowled|wicket|out|stumps?|clean bold", "wicket"),
    (r"bowl(er|ing)?|ball|over|yorker|bouncer|spell", "bowling"),
    (r"bat(ting|sman|ter)?|shot|drive|pull|run", "batting"),
    (r"catch|fielding|dive|drop", "fielding"),
    (r"jeet|won|win|century|shatak|trophy", "celebration"),
    (r"haar|lost|lose|bura|demotivat\w*|dukh", "sad"),
]
# (pattern, emoji, caption). Reactions to what the speaker just said.
MEME_CUES = [
    (r"maar khayi|pitai|dhul gaya|dho (diya|dala)|kut(a|ai) gaya|thok (diya|dala)", "\U0001F480", "BRO GOT COOKED"),
    (r"haha+|lol|mazaak|comedy|hasi", "\U0001F602", "LMAO"),
    (r"kya baat|kamaal|insane|crazy|pagal|unbelievable|wow", "\U0001F92F", "INSANE"),
    (r"six|chakka|chhakka|fire|aag", "\U0001F525", "ON FIRE"),
    (r"bowled|clean bold|out ho|wicket", "\U0001F631", "GONE!"),
    (r"demotivat\w*|haar|bura din|bure din|dukh|ro (raha|diya)", "\U0001F62D", "PAIN"),
]


@dataclass
class Event:
    kind: str            # "stock" | "meme" | "card"
    start: float
    duration: float
    cue: str             # the spoken words that triggered it
    tag: str = ""
    image: str = ""
    emoji: str = ""
    text: str = ""
    extra: dict = field(default_factory=dict)


def load_stock_index(path=STOCK_INDEX, stock_dir=DEFAULT_STOCK_DIR):
    """Enabled entries only, as {tag: [absolute paths]}; missing files are skipped.

    A tag with at least CINEMATIC_ENOUGH photos marked `cinematic` (owner's B-roll
    reference, 2026-12-12) offers only those; fewer would repeat the same photo."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    by_tag, best = {}, {}
    for name, entry in sorted(entries.items()):
        image = Path(stock_dir) / name
        if not entry.get("enabled") or not image.exists():
            continue
        for tag in entry.get("tags", []):
            by_tag.setdefault(tag, []).append(str(image))
            if entry.get("cinematic"):
                best.setdefault(tag, []).append(str(image))
    return {tag: best[tag] if len(best.get(tag, [])) >= CINEMATIC_ENOUGH else images
            for tag, images in by_tag.items()}


def camera_move(image, frames):
    """zoompan expressions for a slow push, pull or drift; the same photo always moves the same way."""
    p = f"on/{max(1, frames)}"
    centre = "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    moves = (f"z='1.02+0.10*{p}':{centre}", f"z='1.12-0.10*{p}':{centre}",
             f"z='1.10':x='(iw-iw/zoom)*{p}':y='ih/2-(ih/zoom/2)'")
    return moves[zlib.crc32(Path(image).name.encode()) % len(moves)]


def _windows(words, size=3):
    """Yield (start, text) for each word with the next size-1 words joined.

    Cues are matched only at the start of the window, so an effect lands on
    the word that triggers it, not one or two words early.
    """
    for index, word in enumerate(words):
        text = " ".join(w["text"] for w in words[index:index + size]).lower()
        yield word["start"], text


def _cue(patterns, text):
    return next((rest for pattern, *rest in patterns
                 if re.match(rf"(?:{pattern})\b", text)), None)


def plan_events(words, duration, stock, *, seed="", max_stock=MAX_STOCK, max_meme=2,
                stock_seconds=STOCK_SECONDS, meme_seconds=1.4, min_gap=2.5, tail_guard=1.5,
                max_delay=0.6):
    """Pick cutaways and reactions from spoken cues.

    words: [{"start": s, "end": s, "text": roman}] in output seconds.
    One effect at a time, at least min_gap apart, none in the last tail_guard
    seconds (the close belongs to the speaker). A cue that falls up to
    max_delay inside the gap waits for it to end instead of being dropped.
    """
    candidates = []
    for index, (spoken, text) in enumerate(_windows(words)):
        options = []
        news = cue_tag(words, index, stock)
        if news:
            options.append(("stock", news))
        meme = _cue(MEME_CUES, text)
        if meme:
            options.append(("meme", meme))
        tag = next((tag for pattern, tag in STOCK_CUES
                    if re.match(rf"(?:{pattern})\b", text) and stock.get(tag)), None)
        if tag:
            options.append(("stock", tag))
        if options:
            candidates.append((spoken, text, options))
    events, _ = schedule(candidates, duration, stock,
                         seed=seed or json.dumps([w["text"] for w in words]),
                         max_stock=max_stock, max_meme=max_meme, stock_seconds=stock_seconds,
                         meme_seconds=meme_seconds, min_gap=min_gap, tail_guard=tail_guard,
                         max_delay=max_delay)
    return events


@dataclass
class _Plan:
    """What `schedule` has placed so far, and its limits."""
    events: list
    stock: dict
    rng: random.Random
    duration: float
    tail_guard: float
    max_stock: int
    max_meme: int
    stock_seconds: float
    meme_seconds: float
    used_images: set = field(default_factory=set)


def _place_meme(plan, start, cue, value):
    if sum(e.kind == "meme" for e in plan.events) >= plan.max_meme:
        return f"meme limit {plan.max_meme} reached"
    emoji, caption = value
    return Event("meme", round(start, 3), plan.meme_seconds, cue, emoji=emoji, text=caption), plan.meme_seconds


def _place_stock(plan, start, cue, tag):
    if not plan.stock.get(tag):
        return f"no enabled images tagged {tag}"
    if sum(e.kind == "stock" for e in plan.events) >= plan.max_stock:
        return f"stock limit {plan.max_stock} reached"
    if tag in TOPICS and sum(e.tag in TOPICS for e in plan.events) >= MAX_NEWS:
        return f"headline limit {MAX_NEWS} reached"
    length = min(NEWS_SECONDS if tag in TOPICS else plan.stock_seconds, plan.duration - plan.tail_guard - start)
    if length < MIN_CUTAWAY - 1e-6:
        return f"less than {MIN_CUTAWAY:g} s before the closing seconds"
    image = plan.rng.choice([p for p in plan.stock[tag] if p not in plan.used_images] or plan.stock[tag])
    plan.used_images.add(image)
    return Event("stock", round(start, 3), round(length, 3), cue, tag=tag, image=image), length + HOST_BACK


def schedule(candidates, duration, stock, *, seed="", max_stock=MAX_STOCK, max_meme=2,
             stock_seconds=STOCK_SECONDS, meme_seconds=1.4, min_gap=2.5, tail_guard=1.5,
             max_delay=0.6, head_guard=0.0):
    """Place effects in time; shared by the cue rules and the LLM edit plan.

    candidates: [(spoken_seconds, cue_text, [(kind, value), ...])] in time order,
    options in priority order; value is (emoji, caption) for "meme", a stock
    tag for "stock". Returns (events, skipped) where skipped holds
    {"cue", "reason"} for every candidate that did not fit.
    """
    plan = _Plan([], stock, random.Random(seed), duration, tail_guard,
                 max_stock, max_meme, stock_seconds, meme_seconds)
    skipped, busy_until = [], -1e9
    for spoken, text, options in sorted(candidates, key=lambda c: c[0]):
        start = max(spoken, busy_until, head_guard)
        if start - spoken > max_delay:
            skipped.append({"cue": text, "reason": "too close to the previous effect"})
            continue
        if start > duration - tail_guard:
            skipped.append({"cue": text, "reason": "inside the closing seconds"})
            continue
        reason = "no option fits"
        for kind, value in options:
            if kind not in EFFECTS or EFFECTS[kind].place is None:
                continue
            placed = EFFECTS[kind].place(plan, start, text, value)
            if isinstance(placed, str):
                reason = placed
                continue
            event, hold = placed
            plan.events.append(event)
            busy_until = start + max(min_gap, hold)
            break
        else:
            skipped.append({"cue": text, "reason": reason})
    return plan.events, skipped


def ensure_news(events, words, duration, stock, *, seed="", tail_guard=2.0, head_guard=1.0, hook=3.0, gap=0.3):
    """A clip that speaks a headline shows one, even when the plan forgot it. Returns (events, note).

    The first spoken cue with room wins; one after the hook is better than one inside it, and an
    empty spot is better than a planned stock photo's. A reaction is never removed for it; with
    MAX_STOCK photos planned already, the photo nearest to the page makes room."""
    if any(e.tag in TOPICS for e in events):
        return events, None
    options = []
    for index, word in enumerate(words):
        tag = cue_tag(words, index, stock)
        start = max(word["start"], head_guard)
        reaction = next((e.start - gap for e in events if e.kind != "stock" and e.start > start), duration)
        end = min(start + NEWS_SECONDS, duration - tail_guard, reaction)
        if not tag or start - word["start"] > 1.0 or end - start < MIN_CUTAWAY - 1e-6:
            continue
        hit = [e for e in events if e.start < end + gap - 1e-6 and start < e.start + e.duration + gap]
        if all(e.kind == "stock" for e in hit):
            options.append((start < hook, bool(hit), start, end, tag, index, hit))
    if not options:
        return events, None
    _, _, start, end, tag, index, hit = min(options, key=lambda o: o[:3])
    cue = " ".join(w["text"] for w in words[index:index + 3])
    page = Event("stock", round(start, 3), round(end - start, 3), cue, tag=tag,
                 image=random.Random(f"{seed}{tag}").choice(stock[tag]))
    photos = sorted((e for e in events if e.kind == "stock" and e not in hit), key=lambda e: abs(e.start - start))
    hit = hit + photos[:max(0, len(photos) - (MAX_STOCK - 1))]
    kept = [e for e in events if e not in hit]
    return sorted([*kept, page], key=lambda e: e.start), {
        "added": tag, "cue": cue, "start": page.start, "instead_of": [e.tag for e in hit]}


def clear_of_cuts(events, cuts, duration, *, settle=0.8, after=0.5, tail_guard=1.5):
    """Keep stock photos away from shot changes the viewer sees (`cuts`, output seconds).

    Cut, then a photo half a second later, is two jolts: the photo waits until the new shot has
    stood for `settle`. A cut just after the photo: the photo stays up until the cut has
    happened behind it. Returns (events, moves); a photo with under MIN_CUTAWAY left is dropped."""
    kept, moves = [], []
    for index, event in enumerate(events):
        if event.kind != "stock":
            kept.append(event)
            continue
        start, end = event.start, event.start + event.duration
        following = next((e.start for e in events[index + 1:]), duration)
        latest = max(end, min(duration - tail_guard, following - 0.3))
        # A cut while the photo is still melting in shows through it, so it counts as "before" too.
        while before := [c for c in cuts if -DISSOLVE < start - c < settle - 1e-6]:
            start = max(before) + settle
            end = min(latest, start + event.duration)
        behind = [c for c in cuts if end - DISSOLVE < c <= end + after and c + DISSOLVE + 0.1 <= latest]
        if behind:
            end = max(behind) + DISSOLVE + 0.1
        if (start, end) == (event.start, event.start + event.duration):
            kept.append(event)
            continue
        move = {"cue": event.cue, "from": [event.start, round(event.start + event.duration, 3)],
                "to": [round(start, 3), round(end, 3)]}
        if end - start < MIN_CUTAWAY - 1e-6:
            moves.append({**move, "to": None, "reason": f"a shot change leaves it under {MIN_CUTAWAY:g} s"})
            continue
        kept.append(replace(event, start=round(start, 3), duration=round(end - start, 3)))
        moves.append(move)
    return kept, moves


def words_from_captions(captions_path):
    """Clip-relative roman words from an export's *_captions.json."""
    data = json.loads(Path(captions_path).read_text(encoding="utf-8"))
    origin = float(data["clip_source_start"])
    words = []
    for word in data.get("words", []):
        text = (word.get("roman") or word.get("word") or "").strip()
        if text:
            words.append({"start": round(float(word["start"]) - origin, 3),
                          "end": round(float(word["end"]) - origin, 3), "text": text})
    return words


# ── Assets rendered per run ─────────────────────────────────────────────────

def _ease_out_back(x):
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def sticker_art(emoji, scale=4):
    """The emoji with a thin white edge and a soft shadow, `scale` times larger than shown."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    side, px, edge = STICKER_CANVAS * scale, STICKER_PX * scale, 5 * scale
    glyph = Image.new("RGBA", (2 * px, 2 * px), (0, 0, 0, 0))
    ImageDraw.Draw(glyph).text((px // 4, px // 4), emoji, font=ImageFont.truetype(str(EMOJI), px),
                               embedded_color=True)
    glyph = glyph.crop(glyph.getbbox())
    ratio = px / max(glyph.size)
    glyph = glyph.resize((round(glyph.width * ratio), round(glyph.height * ratio)), Image.LANCZOS)
    art = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    art.alpha_composite(glyph, ((side - glyph.width) // 2, (side - glyph.height) // 2))
    # Blur then cut the blur low: a round, even edge at any emoji shape.
    outline = art.getchannel("A").filter(ImageFilter.GaussianBlur(edge)).point(lambda v: 255 if v > 24 else 0)
    outline = outline.filter(ImageFilter.GaussianBlur(scale / 2))
    shadow = Image.new("L", art.size, 0)
    shadow.paste(outline, (0, 4 * scale))
    out = Image.new("RGBA", art.size, (0, 0, 0, 0))
    out.putalpha(shadow.filter(ImageFilter.GaussianBlur(6 * scale)).point(lambda v: int(v * 0.45)))
    white = Image.new("RGBA", art.size, (255, 255, 255, 0))
    white.putalpha(outline)
    out.alpha_composite(white)
    out.alpha_composite(art)
    return out


def render_sticker(event, directory, fps=FPS):
    """PNG sequence: the emoji pops in on its word, holds still, fades. Returns pattern, size."""
    from PIL import Image
    art, size = sticker_art(event.emoji), (STICKER_CANVAS, STICKER_CANVAS)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for frame in range(max(2, round(event.duration * fps))):
        t = frame / fps
        side = max(2, round(STICKER_CANVAS * max(0.05, _ease_out_back(min(1.0, (t + 1 / fps) / 0.2)))))
        image, canvas = art.resize((side, side), Image.LANCZOS), Image.new("RGBA", size, (0, 0, 0, 0))
        if side > STICKER_CANVAS:       # overshoot: the margin is empty, the emoji stays whole
            cut = (side - STICKER_CANVAS) // 2
            canvas = image.crop((cut, cut, cut + STICKER_CANVAS, cut + STICKER_CANVAS))
        else:
            canvas.alpha_composite(image, ((STICKER_CANVAS - side) // 2,) * 2)
        alpha = min(1.0, (event.duration - t) / 0.18)
        if alpha < 1:
            canvas.putalpha(canvas.getchannel("A").point(lambda v, a=alpha: int(v * a)))
        canvas.save(directory / f"{frame:03d}.png")
    return str(directory / "%03d.png"), size


def representative_label(path):
    """Small honest label: stock photos are not the match or player being discussed."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(ARIAL_BOLD), 22)
    text = "REPRESENTATIVE IMAGE"
    width = int(ImageDraw.Draw(Image.new("RGBA", (1, 1))).textlength(text, font=font)) + 28
    image = Image.new("RGBA", (width, 36), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, width - 1, 35), radius=10, fill=(3, 15, 23, 200))
    draw.text((14, 6), text, font=font, fill="#f8fcff")
    image.save(path)
    return str(path)


def _write_wav(path, samples):
    samples = np.clip(samples, -1, 1)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes((samples * 32767).astype(np.int16).tobytes())
    return str(path)


def synth_sfx(directory):
    """Make our own sound hits (no licensed SFX needed): whoosh, pop."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    t = np.arange(int(0.45 * SAMPLE_RATE)) / SAMPLE_RATE
    noise = rng.standard_normal(t.size)
    kernel = np.ones(24) / 24
    swell = np.sin(np.pi * t / t[-1]) ** 2
    whoosh = (noise - np.convolve(noise, kernel, mode="same")) * swell * 0.35
    t = np.arange(int(0.09 * SAMPLE_RATE)) / SAMPLE_RATE
    pop = np.sin(2 * np.pi * (500 + 2500 * t) * t) * np.exp(-t * 45) * 0.7
    return {"whoosh": _write_wav(directory / "whoosh.wav", whoosh),
            "pop": _write_wav(directory / "pop.wav", pop)}


# ── ffmpeg graph ────────────────────────────────────────────────────────────

class _Graph:
    """The ffmpeg command while effects are added: inputs, filter chains, sounds, last video label."""

    def __init__(self, source, start, duration, scratch, panels):
        self.scratch, self.panels = scratch, panels
        self.sfx = synth_sfx(scratch / "sfx")
        self.label = representative_label(scratch / "representative.png")
        self.inputs = ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source)]
        self.chains = ["[0:v]setpts=PTS-STARTPTS[v0]"]
        self.sounds = []       # (file, start, gain)
        self.last = "v0"
        self._inputs = 1

    def add_input(self, *arguments):
        self.inputs += arguments
        self._inputs += 1
        return self._inputs - 1

    def add_still(self, image, seconds):
        return self.add_input("-loop", "1", "-framerate", str(FPS), "-t", f"{seconds:.3f}", "-i", image)

    def overlay(self, layer, x, y, label, *, enable=None):
        """Draw `layer` on the picture so far; `label` becomes the picture."""
        shown = f":enable='{enable}'" if enable else ""
        self.chains.append(f"[{self.last}][{layer}]overlay={x}:{y}:eof_action=pass{shown}[{label}]")
        self.last = label

    def whoosh(self, event):
        self.sounds.append((self.sfx["whoosh"], max(0.0, event.start - 0.12), 0.8))


def _during(event):
    return f"between(t,{event.start:.3f},{event.start + event.duration:.3f})"


def _add_page(graph, i, event):
    """A newspaper page over the canvas, except its torn strip, where the burned-in captions are.

    It lands from 1.06 and then creeps in around the strip's middle, so the strip stays on them."""
    d = event.duration
    n = graph.add_still(event.image, d)
    frames, land = round(d * FPS), round(PAGE_IN * FPS)
    middle = sum(graph.panels["page"]) / 2 / 1920
    graph.chains.append(
        f"[{n}:v]format=gbrap,scale=2160:3840,"
        f"zoompan=z='if(lt(on,{land}),1.06-0.06*on/{land},1+0.03*(on-{land})/{max(1, frames - land)})'"
        f":x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*{middle:.4f}':d=1:s=1080x1920:fps={FPS},format=rgba,"
        f"fade=t=in:st=0:d={PAGE_IN}:alpha=1,fade=t=out:st={max(0, d - DISSOLVE):.3f}:d={DISSOLVE}:alpha=1,"
        f"setpts=PTS-STARTPTS+{event.start:.3f}/TB[s{i}]")
    graph.overlay(f"s{i}", 0, 0, f"e{i}", enable=_during(event))
    graph.whoosh(event)


def _add_stock(graph, i, event):
    """A photo in the cutaway panel with a slow camera move and its "representative image" label."""
    if graph.panels.get("page") and event.tag in TOPICS:
        return _add_page(graph, i, event)
    d = event.duration
    inset = int(graph.panels.get("inset", PANEL_INSET))
    x, y, w, h = graph.panels["cutaway"]
    x, y, w, h = x + inset, y + inset, w - 2 * inset, h - 2 * inset
    n = graph.add_still(event.image, d)
    graph.chains.append(
        # Moved at 3x size: zoompan steps in whole pixels, which shakes at 1x.
        f"[{n}:v]scale={w * 3}:{h * 3}:force_original_aspect_ratio=increase,"
        f"crop={w * 3}:{h * 3},zoompan={camera_move(event.image, round(d * FPS))}"
        f":d=1:s={w}x{h}:fps={FPS},{GRADE},format=rgba,"
        f"fade=t=in:st=0:d={DISSOLVE}:alpha=1,"
        f"fade=t=out:st={max(0, d - DISSOLVE):.3f}:d={DISSOLVE}:alpha=1,"
        f"setpts=PTS-STARTPTS+{event.start:.3f}/TB[s{i}]")
    graph.overlay(f"s{i}", x, y, f"o{i}", enable=_during(event))
    n = graph.add_still(graph.label, d)
    graph.chains.append(f"[{n}:v]setpts=PTS-STARTPTS+{event.start:.3f}/TB[l{i}]")
    graph.overlay(f"l{i}", x + 16, y + h - 52, f"e{i}", enable=_during(event))
    graph.whoosh(event)


def _add_meme(graph, i, event):
    """An emoji beside the speaker, not on the picture's movement: no zoom, no shake, no boom."""
    pattern, (w, h) = render_sticker(event, graph.scratch / f"sticker{i}")
    hx, hy, hw, hh = graph.panels["host"]
    inset = int(graph.panels.get("inset", PANEL_INSET))
    cx, cy = graph.panels.get("sticker") or (hx + hw // 2, hy + hh - inset - h // 2)
    n = graph.add_input("-framerate", str(FPS), "-i", pattern)
    graph.chains.append(f"[{n}:v]setpts=PTS-STARTPTS+{event.start:.3f}/TB[k{i}]")
    graph.overlay(f"k{i}", cx - w // 2, cy - h // 2, f"e{i}")
    graph.sounds.append((graph.sfx["pop"], event.start, 0.5))


def _add_card(graph, i, event):
    """End-of-clip value card (automation/broll): silent overlay at extra["box"] = (x, y, w, h)."""
    d = event.duration
    x, y = event.extra["box"][:2]
    n = graph.add_still(event.image, d)
    graph.chains.append(f"[{n}:v]format=rgba,fade=t=in:st=0:d=0.15:alpha=1,"
                        f"fade=t=out:st={max(0.0, d - 0.15):.3f}:d=0.15:alpha=1,"
                        f"setpts=PTS-STARTPTS+{event.start:.3f}/TB[c{i}]")
    graph.overlay(f"c{i}", x, y, f"e{i}", enable=_during(event))


@dataclass(frozen=True)
class Effect:
    draw: Callable                 # (graph, index, event): adds it to the ffmpeg graph
    place: Callable | None = None  # (plan, start, cue, value): (event, seconds it blocks) or why not


# Adding an effect: one entry here, plus one in edit_plan.CHOICES for the LLM to pick it.
EFFECTS = {
    "stock": Effect(_add_stock, _place_stock),
    "meme": Effect(_add_meme, _place_meme),
    "card": Effect(_add_card),     # automation/broll picks its time
}


def _mix_audio(graph, duration, sfx_volume, channel_layout):
    layout = f"aformat=channel_layouts={channel_layout}"
    # The clip may begin or end on breath or room noise: fade the edges so neither clicks.
    chains = [f"[0:a]asetpts=PTS-STARTPTS,afade=t=in:d=0.015,"
              f"afade=t=out:st={max(0.0, duration - 0.08):.3f}:d=0.08,{layout}[a0]"]
    labels = "[a0]"
    for j, (path, at, gain) in enumerate(graph.sounds):
        n = graph.add_input("-i", path)
        chains.append(f"[{n}:a]{layout},adelay={int(at * 1000)}:all=1,volume={gain * sfx_volume:.3f}[x{j}]")
        labels += f"[x{j}]"
    chains.append(f"{labels}amix=inputs={len(graph.sounds) + 1}:duration=first:normalize=0,"
                  f"{TRUE_PEAK_LIMITER},{layout}[aout]")
    return chains


def build_command(source, output, events, duration, scratch, *, start=0.0,
                  progress_bar=None, sfx_volume=0.55, crf=18, preset="medium", panels=None,
                  channel_layout="stereo"):
    """One encode: source [start, start+duration) plus events in output seconds.

    `channel_layout` is the source audio's; the mono SFX are matched to it and the
    mix is held to it. Left to negotiate, amix could fold a stereo voice to mono,
    which measures ~1 LU quieter and fails the -16 LUFS delivery check.

    `panels` is the layout's geometry: {"host": speaker rect, "cutaway": stock rect,
    "inset": border pixels, "sticker": centre of the emoji, "progress_bar": shown or not,
    "page": caption strip of a full-screen newspaper page}. Default: the stadium panels."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    graph = _Graph(source, start, duration, scratch, panels or STADIUM_PANELS)
    for i, event in enumerate(events):
        if event.kind in EFFECTS:
            EFFECTS[event.kind].draw(graph, i, event)
    if graph.panels.get("progress_bar", True) if progress_bar is None else progress_bar:
        graph.chains.append(f"color=c=0xFFC21A:s=1080x{PROGRESS_H}:r={FPS}:d={duration:.3f}[bar]")
        graph.chains.append(f"[{graph.last}][bar]overlay=x='-w+w*t/{duration:.3f}':y={PROGRESS_Y}:"
                            f"shortest=1[pb]")
        graph.last = "pb"
    graph.chains.append(f"[{graph.last}]format=yuv420p[vout]")
    graph.chains += _mix_audio(graph, duration, sfx_volume, channel_layout)
    return ["ffmpeg", "-nostdin", "-y", "-v", "error", *graph.inputs,
            "-filter_complex", ";".join(graph.chains), "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-r", str(FPS),
            "-c:a", "aac", "-b:a", "192k", "-t", f"{duration:.3f}",
            "-movflags", "+faststart", str(output)]


def source_channel_layout(source):
    """The first audio stream's layout ("stereo", "mono", ...); stereo when unknown."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                            "stream=channel_layout,channels", "-of", "json", str(source)],
                           capture_output=True, text=True, timeout=60)
    try:
        stream = json.loads(probe.stdout)["streams"][0]
    except (ValueError, KeyError, IndexError):
        return "stereo"
    layout = stream.get("channel_layout") or ""
    if not re.fullmatch(r"[\w.()+-]+", layout):
        layout = {1: "mono", 2: "stereo"}.get(stream.get("channels"), "stereo")
    return layout


def render(source, output, events, duration, scratch, **options):
    options.setdefault("channel_layout", source_channel_layout(source))
    cmd = build_command(source, output, events, duration, scratch, **options)
    subprocess.run(cmd, check=True, capture_output=True, timeout=900)
    return str(output)
