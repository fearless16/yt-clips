"""Effects pass over a finished stadium Short: stock cutaways, meme stickers,
punch zooms, sound hits and a progress bar.

The pass runs on the encoded clip, after the gated render, so it never moves a
cut or a caption. Events come from the clip's own words: a word or phrase
picks a stock tag or a reaction. Nothing is invented without a spoken cue.

    events = plan_events(words, duration, load_stock_index())
    cmd = build_command(src, out, events, duration, scratch)
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from automation.stadium_layout import GAMEPLAY, HOST

ROOT = Path(__file__).resolve().parents[1]
STOCK_INDEX = ROOT / "assets/stock/cricket_stock_index.json"
DEFAULT_STOCK_DIR = Path.home() / "CricketStockImages"
EMOJI_FONT = Path("C:/Windows/Fonts/seguiemj.ttf")
MEME_FONT = Path("C:/Windows/Fonts/impact.ttf")
FPS = 30
SAMPLE_RATE = 48000
# Inset inside the panel art so its angular border stays visible.
PANEL_INSET = 10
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
    kind: str            # "stock" | "meme"
    start: float
    duration: float
    cue: str             # the spoken words that triggered it
    tag: str = ""
    image: str = ""
    emoji: str = ""
    text: str = ""
    extra: dict = field(default_factory=dict)


def load_stock_index(path=STOCK_INDEX, stock_dir=DEFAULT_STOCK_DIR):
    """Enabled entries only, as {tag: [absolute paths]}; missing files are skipped."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    by_tag = {}
    for name, entry in sorted(entries.items()):
        image = Path(stock_dir) / name
        if not entry.get("enabled") or not image.exists():
            continue
        for tag in entry.get("tags", []):
            by_tag.setdefault(tag, []).append(str(image))
    return by_tag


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


def plan_events(words, duration, stock, *, seed="", max_stock=4, max_meme=2,
                stock_seconds=2.2, meme_seconds=1.4, min_gap=2.5, tail_guard=1.5,
                max_delay=0.6):
    """Pick cutaways and reactions from spoken cues.

    words: [{"start": s, "end": s, "text": roman}] in output seconds.
    One effect at a time, at least min_gap apart, none in the last tail_guard
    seconds (the close belongs to the speaker). A cue that falls up to
    max_delay inside the gap waits for it to end instead of being dropped.
    """
    candidates = []
    for spoken, text in _windows(words):
        options = []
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


def schedule(candidates, duration, stock, *, seed="", max_stock=4, max_meme=2,
             stock_seconds=2.2, meme_seconds=1.4, min_gap=2.5, tail_guard=1.5,
             max_delay=0.6, head_guard=0.0):
    """Place effects in time; shared by the cue rules and the LLM edit plan.

    candidates: [(spoken_seconds, cue_text, [(kind, value), ...])] in time order,
    options in priority order; value is (emoji, caption) for "meme", a stock
    tag for "stock". Returns (events, skipped) where skipped holds
    {"cue", "reason"} for every candidate that did not fit.
    """
    rng = random.Random(seed)
    events, skipped, used_images, busy_until = [], [], set(), -1e9
    for spoken, text, options in sorted(candidates, key=lambda c: c[0]):
        start = max(spoken, busy_until, head_guard)
        if start - spoken > max_delay:
            skipped.append({"cue": text, "reason": "too close to the previous effect"})
            continue
        if start > duration - tail_guard:
            skipped.append({"cue": text, "reason": "inside the closing seconds"})
            continue
        placed, reason = False, "no option fits"
        for kind, value in options:
            if kind == "meme":
                if sum(e.kind == "meme" for e in events) >= max_meme:
                    reason = f"meme limit {max_meme} reached"
                    continue
                events.append(Event("meme", round(start, 3), meme_seconds, text,
                                    emoji=value[0], text=value[1]))
                busy_until, placed = start + max(min_gap, meme_seconds), True
                break
            if kind == "stock":
                if not stock.get(value):
                    reason = f"no enabled images tagged {value}"
                    continue
                if sum(e.kind == "stock" for e in events) >= max_stock:
                    reason = f"stock limit {max_stock} reached"
                    continue
                length = min(stock_seconds, duration - tail_guard - start)
                if length < 1.0:
                    reason = "less than 1 s before the closing seconds"
                    continue
                choices = [p for p in stock[value] if p not in used_images] or stock[value]
                image = rng.choice(choices)
                used_images.add(image)
                events.append(Event("stock", round(start, 3), round(length, 3), text,
                                    tag=value, image=image))
                busy_until, placed = start + max(min_gap, length), True
                break
        if not placed:
            skipped.append({"cue": text, "reason": reason})
    return events, skipped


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


def render_sticker(event, directory, fps=FPS):
    """PNG sequence: emoji + meme word that pops in, wobbles, fades. Returns pattern, size."""
    from PIL import Image, ImageDraw, ImageFont
    size = (560, 460)
    emoji_font = ImageFont.truetype(str(EMOJI_FONT), 109)
    text_font = ImageFont.truetype(str(MEME_FONT), 92)
    base = Image.new("RGBA", size, (0, 0, 0, 0))
    glyph = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    ImageDraw.Draw(glyph).text((0, 0), event.emoji, font=emoji_font, embedded_color=True)
    glyph = glyph.crop(glyph.getbbox()).resize((230, 230), Image.LANCZOS)
    base.alpha_composite(glyph, ((size[0] - 230) // 2, 10))
    draw = ImageDraw.Draw(base)
    width = draw.textlength(event.text, font=text_font)
    if width > size[0] - 20:
        text_font = ImageFont.truetype(str(MEME_FONT), int(92 * (size[0] - 20) / width))
        width = draw.textlength(event.text, font=text_font)
    draw.text(((size[0] - width) / 2, 260), event.text, font=text_font, fill="white",
              stroke_width=8, stroke_fill="black")
    frames = max(2, round(event.duration * fps))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for frame in range(frames):
        t = frame / fps
        pop = min(1.0, t / 0.18)
        scale = max(0.05, _ease_out_back(pop))
        angle = 6 * math.sin(t * 14) * math.exp(-t * 2.5)
        alpha = min(1.0, (event.duration - t) / 0.18)
        image = base.resize((max(1, int(size[0] * scale)), max(1, int(size[1] * scale))),
                            Image.LANCZOS).rotate(angle, resample=Image.BICUBIC, expand=False)
        canvas = Image.new("RGBA", size, (0, 0, 0, 0))
        canvas.alpha_composite(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
        if alpha < 1:
            canvas.putalpha(canvas.getchannel("A").point(lambda v, a=alpha: int(v * a)))
        canvas.save(directory / f"{frame:03d}.png")
    return str(directory / "%03d.png"), size


def representative_label(path):
    """Small honest label: stock photos are not the match or player being discussed."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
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
    """Make our own sound hits (no licensed SFX needed): boom, whoosh, pop."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    t = np.arange(int(0.9 * SAMPLE_RATE)) / SAMPLE_RATE
    freq = 38 + 50 * np.exp(-t * 9)
    boom = np.sin(2 * np.pi * np.cumsum(freq) / SAMPLE_RATE) * np.exp(-t * 4.5)
    click = rng.standard_normal(t.size) * np.exp(-t * 90) * 0.5
    boom = np.tanh(2.2 * (boom + click)) * 0.9
    t = np.arange(int(0.45 * SAMPLE_RATE)) / SAMPLE_RATE
    noise = rng.standard_normal(t.size)
    kernel = np.ones(24) / 24
    swell = np.sin(np.pi * t / t[-1]) ** 2
    whoosh = (noise - np.convolve(noise, kernel, mode="same")) * swell * 0.35
    t = np.arange(int(0.09 * SAMPLE_RATE)) / SAMPLE_RATE
    pop = np.sin(2 * np.pi * (500 + 2500 * t) * t) * np.exp(-t * 45) * 0.7
    return {"boom": _write_wav(directory / "boom.wav", boom),
            "whoosh": _write_wav(directory / "whoosh.wav", whoosh),
            "pop": _write_wav(directory / "pop.wav", pop)}


# ── ffmpeg graph ────────────────────────────────────────────────────────────

def build_command(source, output, events, duration, scratch, *, start=0.0,
                  progress_bar=True, sfx_volume=0.55, crf=18, preset="medium"):
    """One encode: source [start, start+duration) plus events in output seconds."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    sfx = synth_sfx(scratch / "sfx")
    gx, gy, gw, gh = GAMEPLAY
    px, py = gx + PANEL_INSET, gy + PANEL_INSET
    pw, ph = gw - 2 * PANEL_INSET, gh - 2 * PANEL_INSET
    hx, hy, hw, hh = HOST
    inputs = ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source)]
    graph, audio = ["[0:v]setpts=PTS-STARTPTS[v0]"], []
    last, n = "v0", 1
    label = representative_label(scratch / "representative.png")
    for i, event in enumerate(events):
        t0, d = event.start, event.duration
        enable = f"between(t,{t0:.3f},{t0 + d:.3f})"
        if event.kind == "stock":
            inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{d:.3f}", "-i", event.image]
            frames = round(d * FPS)
            graph.append(
                f"[{n}:v]scale={pw * 2}:{ph * 2}:force_original_aspect_ratio=increase,"
                f"crop={pw * 2}:{ph * 2},"
                f"zoompan=z='1+0.10*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                f":d=1:s={pw}x{ph}:fps={FPS},eq=saturation=1.15:contrast=1.05,format=rgba,"
                f"fade=t=in:st=0:d=0.12:alpha=1,fade=t=out:st={max(0, d - 0.18):.3f}:d=0.18:alpha=1,"
                f"setpts=PTS-STARTPTS+{t0:.3f}/TB[s{i}]")
            graph.append(f"[{last}][s{i}]overlay={px}:{py}:eof_action=pass:enable='{enable}'[o{i}]")
            n += 1
            inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{d:.3f}", "-i", label]
            graph.append(f"[{n}:v]setpts=PTS-STARTPTS+{t0:.3f}/TB[l{i}]")
            graph.append(f"[o{i}][l{i}]overlay={px + 16}:{py + ph - 52}:eof_action=pass:"
                         f"enable='{enable}'[q{i}]")
            n += 1
            graph.append(f"color=c=white:s={pw}x{ph}:r={FPS}:d=0.16,format=rgba,"
                         f"fade=t=out:st=0:d=0.16:alpha=1,setpts=PTS-STARTPTS+{t0:.3f}/TB[f{i}]")
            graph.append(f"[q{i}][f{i}]overlay={px}:{py}:eof_action=pass[e{i}]")
            last = f"e{i}"
            audio.append((sfx["whoosh"], max(0.0, t0 - 0.12), 0.8))
        elif event.kind == "meme":
            pattern, (sw, sh) = render_sticker(event, scratch / f"sticker{i}")
            # Punch-in with a decaying shake, kept inside the speaker panel's
            # border: crop the panel interior, enlarge it, then crop back.
            ix, iy = hx + PANEL_INSET, hy + PANEL_INSET
            iw, ih = hw - 2 * PANEL_INSET, hh - 2 * PANEL_INSET
            zw, zh = int(iw * 0.86) // 2 * 2, int(ih * 0.86) // 2 * 2
            graph.append(f"[{last}]split[a{i}][b{i}]")
            shake = f"10*sin((t-{t0:.3f})*70)*exp(-(t-{t0:.3f})*6)"
            graph.append(f"[b{i}]crop={zw}:{zh}:{ix + (iw - zw) // 2}:{iy + (ih - zh) // 2},"
                         f"scale={iw + 24}:{ih + 24}:flags=lanczos,"
                         f"crop={iw}:{ih}:x='12+{shake}':y='12+{shake}*0.6'[z{i}]")
            graph.append(f"[a{i}][z{i}]overlay={ix}:{iy}:enable='{enable}'[p{i}]")
            inputs += ["-framerate", str(FPS), "-i", pattern]
            graph.append(f"[{n}:v]setpts=PTS-STARTPTS+{t0:.3f}/TB[k{i}]")
            # Lower right of the speaker panel, fully inside it.
            graph.append(f"[p{i}][k{i}]overlay={ix + iw - sw}:{iy + ih - sh}:"
                         f"eof_action=pass[e{i}]")
            n += 1
            last = f"e{i}"
            audio.append((sfx["boom"], t0, 1.0))
            audio.append((sfx["pop"], t0 + 0.02, 0.7))
    if progress_bar:
        graph.append(f"color=c=0xFFC21A:s=1080x{PROGRESS_H}:r={FPS}:d={duration:.3f}[bar]")
        graph.append(f"[{last}][bar]overlay=x='-w+w*t/{duration:.3f}':y={PROGRESS_Y}:"
                     f"shortest=1[pb]")
        last = "pb"
    graph.append(f"[{last}]format=yuv420p[vout]")
    mix = ["[0:a]asetpts=PTS-STARTPTS[a0]"]
    for j, (path, at, gain) in enumerate(audio):
        inputs += ["-i", path]
        delay = int(at * 1000)
        mix.append(f"[{n}:a]adelay={delay}|{delay},volume={gain * sfx_volume:.3f}[x{j}]")
        n += 1
    labels = "[a0]" + "".join(f"[x{j}]" for j in range(len(audio)))
    mix.append(f"{labels}amix=inputs={len(audio) + 1}:duration=first:normalize=0,"
               f"{TRUE_PEAK_LIMITER}[aout]")
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", *inputs,
           "-filter_complex", ";".join(graph + mix), "-map", "[vout]", "-map", "[aout]",
           "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-r", str(FPS),
           "-c:a", "aac", "-b:a", "192k", "-t", f"{duration:.3f}",
           "-movflags", "+faststart", str(output)]
    return cmd


def render(source, output, events, duration, scratch, **options):
    cmd = build_command(source, output, events, duration, scratch, **options)
    subprocess.run(cmd, check=True, capture_output=True, timeout=900)
    return str(output)
