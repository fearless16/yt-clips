"""End-of-clip value card: a stat or a quote built only from the clip's own words.

A light touch-up (owner brief): an overlay in the top blurred band during the final
<= 2.0 s. Duration, edit map and QC are untouched, no audio is added. The card is
DECORATION (guardrails A1): any failure drops the card and records why in
`_finish.json["broll"]`; it never holds or fails a clip. `plan_card` is deterministic and
calls no LLM. Gameplay layouts get no card in v1.
"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from automation.broll.grounding import (DIGIT_RUN, GroundingError, extract_facts, is_roman,  # noqa: F401
                                        token, verify_grounding)

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).resolve().parent / "templates"
FONT = ROOT / "assets/fonts/oxanium/Oxanium-Variable.ttf"
CANVAS = (1080, 440)
# (x, y, w, h): top blurred band. y in [96, 600]; the 16:9 frame starts at y=656 and the
# captions sit at y 1232-1504, so the card covers neither the face nor the captions.
BOX = (0, 148, CANVAS[0], CANVAS[1])
CARD_SECONDS = 2.0       # the final <= 2.0 s
FADE_SECONDS = 0.15
MIN_CLIP_SECONDS = 4.0   # a shorter clip has no room for a card after its first second
STAT_AFTER = 0.4         # a stat number must be spoken in the last 60% of the clip
SENTENCE_END = ".?!।"
SENTENCE_GAP = 0.25      # UNMEASURED: pause (s) that ends a sentence when ASR has no punctuation
QUOTE_MIN_WORDS, QUOTE_MAX_WORDS, QUOTE_TAIL_WORDS = 4, 10, 8


class CardUnavailable(RuntimeError):
    """The renderer is missing; finish continues without the card (reason kept)."""


@dataclass(frozen=True)
class CardSpec:
    kind: Literal["stat", "quote", "poll"]
    lines: tuple[str, ...]          # display text, Roman Hinglish
    numbers: tuple[str, ...]        # every digit-bearing token shown, verbatim
    source_word_ids: tuple[int, ...]
    start: float                    # output seconds, inside [clip_end - 2.0, clip_end]
    duration: float
    variant: int = 0                # colour palette, from the seed


def _timing(duration: float) -> tuple[float, float]:
    length = min(CARD_SECONDS, duration)
    return round(duration - length, 3), round(length, 3)


def _stat(words, duration, seed, start, length):
    facts = [f for f in extract_facts(words)
             if f["start"] >= STAT_AFTER * duration and f["end"] <= duration + 0.05
             and (f["after"] or f["before"])]
    if not facts:
        return None
    fact = facts[-1]                      # the last number spoken: closest to the payoff
    context = fact["after"][:3] or fact["before"][-3:]
    lines = (fact["token"], " ".join(t for _, t in context))
    ids = tuple(sorted({fact["word_id"], *(i for i, _ in context)}))
    return CardSpec("stat", lines, (fact["token"],), ids, start, length, seed % 3)


def _segments(words):
    """Index ranges split at sentence punctuation or a long pause (ASR carries almost no punctuation)."""
    cuts, begin = [], 0
    for i, word in enumerate(words):
        last = i == len(words) - 1
        gap = 0.0 if last else words[i + 1]["start"] - word["end"]
        text = str(word["text"]).strip()
        if last or (text and text[-1] in SENTENCE_END) or gap >= SENTENCE_GAP:
            cuts.append((begin, i + 1))
            begin = i + 1
    return cuts


def _quote(words, duration, seed, start, length):
    segments = _segments(words)
    k = len(segments) - 1                   # the last sentence; widen backwards while it is too short
    while k > 0 and len(words) - segments[k][0] < QUOTE_MIN_WORDS:
        k -= 1
    first, cut = segments[k][0], False
    if len(words) - first > QUOTE_MAX_WORDS:  # too long for a card: the closing words, marked as an excerpt
        first, cut = len(words) - QUOTE_TAIL_WORDS, True
    ids = [i for i in range(first, len(words)) if token(words[i]["text"])]
    toks = [token(words[i]["text"]) for i in ids]
    if len(toks) < QUOTE_MIN_WORDS or not all(is_roman(t) for t in toks):
        return None
    split = len(toks) if len(toks) <= 4 else (len(toks) + 1) // 2
    lines = [" ".join(toks[:split]), " ".join(toks[split:])]
    lines = [line for line in lines if line]
    if cut:
        lines[0] = "\u2026 " + lines[0]
    numbers = tuple(t for t in toks if DIGIT_RUN.search(t))
    return CardSpec("quote", tuple(lines), numbers, tuple(ids), start, length, seed % 3)


def plan_card(words: list[dict], duration: float, *, seed: int,
              allowed: tuple[str, ...] = ("stat", "quote")) -> CardSpec | None:
    """Stat if a number token was spoken in the last 60% of the clip, else a quote of the
    payoff line, else None. Deterministic; no LLM. `poll` is never planned in v1."""
    if not words or duration < MIN_CLIP_SECONDS:
        return None
    start, length = _timing(duration)
    if "stat" in allowed and (spec := _stat(words, duration, seed, start, length)):
        return spec
    if "quote" in allowed:
        return _quote(words, duration, seed, start, length)
    return None


# ── Render ──────────────────────────────────────────────────────────────────

_FIT_JS = """() => {
  let ok = true;
  for (const el of document.querySelectorAll('[data-fit]')) {
    const min = parseFloat(el.dataset.min || '24');
    let size = parseFloat(getComputedStyle(el).fontSize);
    const over = () => el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1;
    while (over() && size > min) { size -= 2; el.style.fontSize = size + 'px'; }
    if (over()) ok = false;
  }
  return ok;
}"""


def document(spec: CardSpec) -> str:
    """The HTML for one card. Substituted in one pass so transcript text can never act as a token."""
    template = (TEMPLATES / f"{spec.kind}.html").read_text(encoding="utf-8")
    css = (TEMPLATES / "base.css").read_text(encoding="utf-8")
    lines = [html.escape(line) for line in spec.lines]
    values = {"VARIANT": str(spec.variant % 3), "FONT_URI": FONT.as_uri(),
              "LINE0": lines[0] if lines else "", "LINE1": lines[1] if len(lines) > 1 else "",
              "LINE2": lines[2] if len(lines) > 2 else "",
              "LINES_HTML": "".join(f"<div>{line}</div>" for line in lines)}
    template = template.replace("/*BASE_CSS*/", css)
    return re.sub(r"\{\{(VARIANT|FONT_URI|LINE0|LINE1|LINE2|LINES_HTML)\}\}",
                  lambda m: values[m.group(1)], template)


def render_card(spec: CardSpec, out_png: Path) -> dict:
    """1080 x 440 transparent PNG via html_render.render_html; returns {sha256, size, box}."""
    from automation import html_render
    out_png = Path(out_png)
    try:
        info = html_render.render_html(document(spec), size=CANVAS, out_png=out_png, transparent=True,
                                       assets_dir=out_png.parent / "_html", measure_js=_FIT_JS)
    except html_render.RenderUnavailable as exc:
        raise CardUnavailable(str(exc)) from exc
    return {"sha256": info["sha256"], "size": list(CANVAS), "box": list(BOX)}


def card_event(spec: CardSpec, png, box: tuple[int, int, int, int]):
    """The effects-layer event: a fade-in/out overlay at `box` (x, y, w, h), silent."""
    from automation.effects_layer import Event
    return Event(kind="card", start=spec.start, duration=spec.duration, cue=" ".join(spec.lines),
                 image=str(png), extra={"box": tuple(box)})


# ── Finish-pass entry point ─────────────────────────────────────────────────

def _evidence(status, spec=None, reason=None, png_sha256=None):
    return {"status": status, "kind": spec.kind if spec else None,
            "lines": list(spec.lines) if spec else [], "numbers": list(spec.numbers) if spec else [],
            "source_word_ids": list(spec.source_word_ids) if spec else [],
            "png_sha256": png_sha256, "reason": reason}


def attach_card(words, duration, options, panels, scratch, *, seed: str = ""):
    """(event | None, evidence for _finish.json["broll"]). Never raises: a card is decoration."""
    spec = None
    try:
        from automation.centre_export import FRAME
        if not panels or list(panels.get("host") or ()) != list(FRAME):
            return None, _evidence("none", reason="composition has no top band for a card (v1: centre layout only)")
        allowed = tuple(options.get("kinds") or ("stat", "quote"))
        spec = plan_card(words, duration, seed=int(hashlib.sha256(str(seed).encode()).hexdigest()[:8], 16),
                         allowed=allowed)
        if spec is None:
            return None, _evidence("none", reason="no grounded number or payoff line in the clip's words")
        verify_grounding(spec, words)
        scratch = Path(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        info = render_card(spec, scratch / "card.png")
        from PIL import Image  # a corrupt PNG under `-loop 1` would make ffmpeg spin until its timeout
        with Image.open(scratch / "card.png") as image:
            image.load()
            if image.size != CANVAS:
                raise CardUnavailable(f"card PNG is {image.size}, expected {CANVAS}")
        return card_event(spec, scratch / "card.png", tuple(info["box"])), _evidence(
            "rendered", spec, png_sha256=info["sha256"])
    except Exception as exc:  # decoration: record the reason, keep the clip
        return None, _evidence("dropped", spec, reason=f"{type(exc).__name__}: {exc}"[:400])
