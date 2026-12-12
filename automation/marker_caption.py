"""Marker captions for the centred 16:9 Short (`marker-<palette>-v1`), the owner's pick of 2026-12-12.

One line of Anton capitals. A rounded marker sits behind the word being spoken and slides to
the next one (real ASR word times, never character share). The line fades in; nothing tilts,
bounces or changes colour by keyword. The palette also tints the canvas behind the stream
frame (`centre_export`), so caption and background belong together.

Every visual state is one transparent 1080x320 card on the same plane as the other caption
styles. The browser fits the type: a wide phrase gets smaller letters, it never wraps and it
never fails the clip. The words, their order and their times all come from the aligned cue.
"""

import html
import json
from pathlib import Path

FONT = Path(__file__).resolve().parents[1] / "assets/fonts/anton/Anton-Regular.ttf"
FONT_PX, MIN_PX, LINE_PX = 98, 44, 860
FRAME = 1 / 30
FADE, SLIDE = 5, 3            # frames: the line fades in, the marker slides to the next word
MAX_CHARS, MAX_WORDS = 24, 5  # one line at close to full size on a phone
PAUSE = 0.25                  # s; a gap this long always starts a new phrase
HOLD_GAP, HOLD = 1.2, 0.35    # s; a phrase stays up through a gap this short, else this long after its end

# text: words, dim: opacity of words not spoken yet, marker: CSS background, ink: text on the marker,
# tint: canvas colour above and below the stream frame, and how much of the blurred frame it covers.
PALETTES = {
    "royal": {"text": "#F4F6FB", "dim": 1.0, "marker": "#2E62F6", "ink": "#FFFFFF",
              "tint": ("0x10234F", "0x060C21", 0.77)},
    "ballred": {"text": "#FFF3E0", "dim": 1.0, "marker": "#D42A2A", "ink": "#FFF7EA",
                "tint": ("0x2A1412", "0x120808", 0.79)},
    "floodlight": {"text": "#FFFFFF", "dim": 1.0, "marker": "linear-gradient(90deg,#FF8A1F,#FFB02E)",
                   "ink": "#1B0F02", "tint": ("0x0A3541", "0x04151B", 0.77)},
}
STYLES = {f"marker-{name}-v1": name for name in PALETTES}
DESIGN_VERSION = "marker-v1"

# Hindi/Hinglish words that lean on the word before them: a phrase never starts with one.
TAIL = frozenset("ka ki ke ko to hai hain ho hi mein me par pe se tha thi the nahi nahin bhai na kar ne wala wale wali "
                 "gaya gayi gaye raha rahi rahe".split())

MEASURE_CAPTION_JS = """() => {
    if (!document.fonts.check('98px Anton')) return null;
    const size = layout(), line = document.getElementById('c').getBoundingClientRect();
    const words = [...document.querySelectorAll('.w')].map(e => {
        const r = e.getBoundingClientRect();
        return {text: e.textContent, x: r.x, y: r.y, width: r.width, height: r.height, right: r.right,
                bottom: r.bottom, center_x: (r.left + r.right) / 2};
    });
    if (!words.length || size < MIN || words.some(r => r.x < 40 || r.right > 1040 || r.y < 40 || r.bottom > 280)) return null;
    return {x: 0, y: 48, width: 1080, height: 224, font_size: size, lines: words};
}""".replace("MIN", str(MIN_PX))

_PAGE = """<!doctype html><meta charset="utf-8"><style>
@font-face{font-family:Anton;src:url('%(font)s')}
*{box-sizing:border-box;margin:0}body{width:1080px;height:320px;background:transparent;overflow:hidden}
#c{position:absolute;left:0;width:1080px;top:90px;height:116px;display:flex;justify-content:center;align-items:center;
 white-space:nowrap;font:400 %(px)dpx/1.18 Anton;letter-spacing:.5px;text-transform:uppercase;color:%(text)s;
 text-shadow:0 3px 16px #000a;opacity:%(shown).3f;transform:scale(%(scale).4f)}
.w{position:relative;z-index:1;padding:0 .14em;margin:0 .04em}.next{opacity:%(dim).2f}
.on{color:%(ink)s;text-shadow:none}
#mark{position:absolute;z-index:0;background:%(marker)s;border-radius:14px}
</style><div id="c">%(words)s<div id="mark" hidden></div></div><script>
const FROM=%(from)s, TO=%(to)s, M=%(slide).3f;
function layout(){
 const c=document.getElementById('c'), w=[...c.querySelectorAll('.w')], last=w[w.length-1], mark=document.getElementById('mark');
 let size=%(px)d; const wide=last.offsetLeft+last.offsetWidth-w[0].offsetLeft;
 if(wide>%(line)d){size*=%(line)d/wide; c.style.fontSize=size+'px'}
 if(TO!==null){const a=w[FROM], b=w[TO], mix=(x,y)=>x+(y-x)*M;
  mark.hidden=false; mark.style.left=mix(a.offsetLeft,b.offsetLeft)+'px'; mark.style.width=mix(a.offsetWidth,b.offsetWidth)+'px';
  mark.style.top=(b.offsetTop+size*.02)+'px'; mark.style.height=(b.offsetHeight-size*.06)+'px'}
 return size}
</script>"""


def palette(style):
    return PALETTES[STYLES[style]]


def _out(x):
    return 1 - (1 - min(1.0, max(0.0, x))) ** 3


def caption_document(tokens, style, spoken=None, *, before=None, slide=1.0, shown=1.0):
    """One state. tokens: the source words as shown (one may hold two display words). spoken: index
    under the marker; before: index the marker comes from while `slide` < 1; shown: fade-in share."""
    look = palette(style)
    spans = "".join(f'<span class="w{" on" if i == spoken else " next" if spoken is not None and i > spoken else ""}">'
                    f"{html.escape(text)}</span>" for i, text in enumerate(tokens))
    return _PAGE % {"font": FONT.as_uri(), "px": FONT_PX, "line": LINE_PX, **look, "words": spans, "shown": shown,
                    "scale": 0.94 + 0.06 * shown, "slide": slide, "to": json.dumps(spoken),
                    "from": json.dumps(spoken if before is None else before)}


def card_states(cue, style):
    """(start, end, html, label) for every visual state of one phrase, back to back."""
    times = list(getattr(cue, "word_times", None) or [])
    tokens = [str(t[2]) for t in times] or [cue.text]
    frames = max(1, round((cue.end - cue.start) / FRAME))
    states = []
    for k in range(frames):
        now = cue.start + (k + 0.5) * FRAME
        spoken, slide = None, 1.0
        if times:
            spoken = max((i for i, t in enumerate(times) if t[0] <= now), default=0)
            if spoken:
                slide = round(_out((int((now - times[spoken][0]) / FRAME) + 1) / SLIDE), 3)
        shown = round(_out((k + 1) / FADE), 3)
        look = (spoken, slide, shown)
        if not states or states[-1][0] != look:
            states.append((look, cue.start + k * FRAME))
    out = []
    for (look, start), following in zip(states, states[1:] + [(None, cue.end)]):
        spoken, slide, shown = look
        body = caption_document(tokens, style, spoken, before=spoken - 1 if spoken and slide < 1 else None,
                                slide=slide, shown=shown)
        label = "phrase" if spoken is None else f"word{spoken}"
        out.append((start, following[1], body, label + (f" slide{slide}" if slide < 1 else "")
                    + (f" fade{shown}" if shown < 1 else "")))
    return out


def phrase_fits(text):
    """Can one line hold the text at MIN_PX or more? The browser measurement is the final authority."""
    from PIL import ImageFont
    words = text.split()
    width = ImageFont.truetype(str(FONT), FONT_PX).getlength(text.upper()) + len(text) * 0.5 + len(words) * 0.36 * FONT_PX
    return bool(words) and width * MIN_PX <= LINE_PX * FONT_PX


def _cost(group):
    text = " ".join(w[2] for w in group)
    if len(group) > 1 and (len(text) > MAX_CHARS or len(text.split()) > MAX_WORDS):
        return 1e6
    return ((19 - len(text)) ** 2 + (60 if len(group) == 1 and len(text) < 12 else 0)
            + (140 if group[0][2].lower().strip(".,!?") in TAIL else 0))


def group_words(words):
    """Phrases for (start, end, text) words: new ones at pauses and after a full stop or question
    mark, the rest split into even, readable lines that do not start with a leaning word."""
    sentences = []
    for word in words:
        if sentences and word[0] - sentences[-1][-1][1] <= PAUSE and sentences[-1][-1][2].strip()[-1:] not in (*".?!",):
            sentences[-1].append(word)
        else:
            sentences.append([word])
    groups = []
    for s in sentences:
        best = [(0.0, [])]
        for j in range(1, len(s) + 1):
            rest = -400 * max(0.0, s[j][0] - s[j - 1][1]) if j < len(s) else 0.0
            best.append(min(((best[i][0] + _cost(s[i:j]) + rest, [*best[i][1], s[i:j]])
                             for i in range(max(0, j - MAX_WORDS), j)), key=lambda option: option[0]))
        groups += best[-1][1]
    return groups


def hold(cues, duration):
    """Keep a phrase up through a short gap so the line does not blink off between two phrases."""
    for cue, following in zip(cues, [*cues[1:], None]):
        stop = following.start if following else duration
        cue.end = min(stop, duration, stop if following and stop - cue.end < HOLD_GAP else cue.end + HOLD)
    return cues
