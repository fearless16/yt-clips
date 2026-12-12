"""Word-by-word pop captions for the centred 16:9 Short (`centre-pop-v1`).

What it looks like:
  - Big upright Arial Black capitals with a thick black outline and a hard drop shadow,
    so the words read over any background.
  - The word being spoken turns yellow, grows a little and tilts. That is karaoke timing,
    driven by the real ASR word intervals, never by character share.
  - Cricket and hype words (GOLD_KEYWORDS in caption_engine, minus fillers such as
    "bhai" and "yaar" that would light up almost every line) and numbers stay green.
  - Each phrase pops in: two frames small, two frames overshoot, then settles.
  - The type size never changes. A phrase too wide for the full grow/tilt/overshoot gets
    a smaller one (`growth`), so a long word costs some motion, never the whole clip.
  - Short phrases (3 words at most by default) on one line; long ones break into two.

Each state of a phrase is its own transparent 1080x320 card on the same canvas as the
other caption styles, so the renderer and the delivery path do not change. Nothing is
invented: the words, their order and their timing all come from the aligned cue.
"""

import html
import math
import re

from automation.stadium_layout import stadium_font

DESIGN_VERSION = "centre-pop-v1"
FONT_PX = 84
LINE_BUDGET = 900            # px at FONT_PX before a line breaks; the browser has the final word
ACTIVE = "#ffe14d"
KEYWORD = "#4dff88"
POP = ((0.82, 0.067), (1.08, 0.067))   # (scale, seconds): pop in, overshoot, then 1.0
FRAME = 1 / 30
GROW, TILT, GAP = 0.12, 3.0, 10        # spoken word at growth 1: +12 %, 3 degrees, 10px side margins
GROWTHS = (1.0, 0.75, 0.5, 0.25, 0.0)
HALF_W, HALF_H = 496, 116              # card bounds around (540, 160), 4px inside MEASURE_CAPTION_JS

MEASURE_CAPTION_JS = """() => {
    if (!document.fonts.check('900 84px Pop')) return null;
    const lines = [...document.querySelectorAll('.w')].map(e => {
        const r=e.getBoundingClientRect(); return {text:e.textContent,x:r.x,y:r.y,
        width:r.width,height:r.height,right:r.right,bottom:r.bottom,center_x:(r.left+r.right)/2};
    });
    if (!lines.length || lines.some(r=>r.x<40 || r.right>1040 || r.y<40 || r.bottom>280)) return null;
    return {x:0,y:48,width:1080,height:224,font_size:84,lines};
}"""


def _font():
    from PIL import ImageFont
    return ImageFont.truetype(str(stadium_font()), FONT_PX)


def _width(text):
    # Outline (14px) and letter-spacing (2px/char) on top of the glyph advance.
    return _font().getlength(text.upper()) + 2 * len(text) + 14


def split_lines(words):
    """One line when it fits, else two balanced lines at word boundaries."""
    if not words or len(words) > 8 or max(map(len, words)) > 28:
        raise ValueError("Caption requires a shorter aligned phrase, not smaller type")
    if len(words) == 1 or _width(" ".join(words)) <= LINE_BUDGET:
        return [list(range(len(words)))]
    cut = min(range(1, len(words)),
              key=lambda i: abs(_width(" ".join(words[:i])) - _width(" ".join(words[i:]))))
    return [list(range(cut)), list(range(cut, len(words)))]


def _inside(words, lines, lit, grow):
    """Geometry of one state: is every word box inside the card at this growth? Lines are centred on the card."""
    font = _font()
    space = font.getlength(" ") + 2
    tilt, size = math.radians(TILT * grow), 1 + GROW * grow
    pop = max([1.0, *(1 + (scale - 1) * grow for scale, _ in POP if scale > 1)])
    for row, line in enumerate(lines):
        widths = [font.getlength(words[i].upper()) + 2 * len(words[i]) for i in line]
        gaps = [2 * GAP * grow if i in lit else 0 for i in line]
        x = -(sum(widths) + sum(gaps) + space * (len(line) - 1)) / 2
        middle = (row - (len(lines) - 1) / 2) * FONT_PX
        for i, width, gap in zip(line, widths, gaps):
            centre, half_w, half_h = x + (width + gap) / 2, width / 2, FONT_PX / 2
            if i in lit:
                half_w, half_h = (size * (half_w * math.cos(tilt) + half_h * math.sin(tilt)),
                                  size * (half_w * math.sin(tilt) + half_h * math.cos(tilt)))
            if (abs(centre) + half_w) * pop > HALF_W or (abs(middle) + half_h) * pop > HALF_H:
                return False
            x += width + gap + space
    return True


def growth(text, lit_sets=None):
    """Largest growth every state of the phrase can use, or None when the words alone do not fit.
    One value per phrase: a word must not jump by a different amount than its neighbour."""
    words = text.split()
    lines = split_lines(words)
    states = [set(), *(lit_sets if lit_sets is not None else [{i} for i in range(len(words))])]
    return next((g for g in GROWTHS if all(_inside(words, lines, lit, g) for lit in states)), None)


def phrase_fits(text):
    """Can the phrase be shown at full type size? The browser measurement is the final authority."""
    try:
        return growth(text) is not None
    except ValueError:
        return False


FILLERS = frozenset({"bhai", "yaar"})


def _is_keyword(word):
    from automation.caption_engine import GOLD_KEYWORDS
    clean = re.sub(r"[^\w]", "", word).lower()
    return (clean in GOLD_KEYWORDS and clean not in FILLERS) or any(ch.isdigit() for ch in clean)


def caption_document(text, active=None, scale=1.0, grow=1.0):
    """`active`: set of display-word indexes being spoken; `scale`: whole-phrase pop;
    `grow`: share of the spoken word's grow/tilt that fits (see `growth`)."""
    words = text.split()
    active = active or set()
    rows = []
    for line in split_lines(words):
        spans = []
        for i in line:
            kind = "w on" if i in active else "w key" if _is_keyword(words[i]) else "w"
            spans.append(f'<span class="{kind}">{html.escape(words[i].upper())}</span>')
        rows.append('<div class="line">' + " ".join(spans) + "</div>")
    return f"""<!doctype html><meta charset="utf-8"><style>
    @font-face{{font-family:Pop;src:url('{stadium_font().as_uri()}');font-weight:900}}
    *{{box-sizing:border-box;margin:0}}body{{width:1080px;height:320px;background:transparent}}
    .lines{{position:absolute;top:48px;width:1080px;height:224px;display:flex;
    flex-direction:column;align-items:center;justify-content:center;text-align:center;
    transform:scale({scale:.3f});transform-origin:540px 112px}}
    .line{{font:900 {FONT_PX}px/1.0 Pop;white-space:nowrap;letter-spacing:2px}}
    .w{{display:inline-block;color:#ffffff;-webkit-text-stroke:14px #000;paint-order:stroke fill;
    text-shadow:0 7px 0 #000,0 10px 22px #000b}}
    .key{{color:{KEYWORD}}}
    .on{{color:{ACTIVE};transform:scale({1 + GROW * grow:.4f}) rotate({-TILT * grow:.2f}deg);margin:0 {GAP * grow:.1f}px}}
    </style><div class="lines">{"".join(rows)}</div>"""


def card_states(cue):
    """(start, end, html, label) for every visual state of one phrase, back to back."""
    words = cue.text.split()
    tokens = getattr(cue, "word_times", None) or []
    # Map each timed token (one source word, maybe several display words) to its display indexes.
    spans, cursor = [], 0
    for start, end, text in tokens:
        count = len(str(text).split())
        spans.append((start, set(range(cursor, cursor + count))))
        cursor += count
    if cursor != len(words):
        spans = []                      # no usable word timing: whole phrase, no karaoke
    if not spans:
        spans = [(cue.start, set())]
    # Word k is lit from its own start until the next word starts. Bounds never go
    # backwards, so states can never overlap even if ASR word times do.
    bounds = [cue.start]
    for s, _ in spans[1:]:
        bounds.append(min(max(s, bounds[-1]), cue.end))
    bounds.append(cue.end)
    states = []
    for k, (_, lit) in enumerate(spans):
        start, end = bounds[k], bounds[k + 1]
        if end - start < FRAME:
            # Too short to be seen: the previous word keeps the time, so the
            # caption never blinks off between states.
            if states:
                states[-1][1] = end
            continue
        if states and states[-1][1] < start:
            states[-1][1] = start
        states.append([start, end, lit])
    if states:
        states[0][0] = cue.start        # a skipped first word must not leave a blank lead-in
    if not states:
        states = [[cue.start, cue.end, spans[0][1]]]
    grow = growth(cue.text, [lit for *_t, lit in states])
    if grow is None:
        raise ValueError(f"Caption phrase wider than the card at full type size: {cue.text!r}")
    out = []
    first = states[0]
    if first[1] - first[0] >= 0.2:
        t = first[0]
        for scale, seconds in POP:
            shown = 1 + (scale - 1) * grow if scale > 1 else scale
            out.append((t, t + seconds, caption_document(cue.text, first[2], shown, grow), f"pop{scale}"))
            t += seconds
        first[0] = t
    for start, end, lit in states:
        label = "word" + ",".join(map(str, sorted(lit))) if lit else "phrase"
        out.append((start, end, caption_document(cue.text, lit, grow=grow), label))
    return out
