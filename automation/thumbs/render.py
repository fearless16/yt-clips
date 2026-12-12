"""Template renderer for thumbs-v1: cut-out host + HTML/SVG template -> PNG via html_render.

A template is one file in `templates/`: a JSON spec (canvas y of the hair, height of the head, lowest y of the chin,
sticker outline width) and a `draw(K, C)` function that paints the layers behind and in front of the host. To change a style, edit only its file.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from automation import html_render
from automation.artifacts import COVER_MAX_WORDS
from automation.html_render import RenderOverflow  # noqa: F401  (re-exported)
from automation.thumbs.cutout import Cutout, CutoutFailed, complete_body, cut_host
from automation.thumbs.frames import CoverError, CoverTextInvalid, FrameCandidate, NoUsableFrame
from automation.thumbs.settings import CANVAS, resolve

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
FONT = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "anton" / "Anton-Regular.ttf"      # SIL OFL 1.1
MAX_WORD_CHARS = 24
CUT_HAIR_SHARE = .25           # host wider than this many face widths on source row 0 = hair cut off by the frame
MEASURE_JS = "() => document.fonts.load('100px Anton').then(() => K.run(draw))"


def cover_words(text: str) -> list[str]:
    """1-6 words (punctuation-only tokens are SEO residue); validated in code, never by the LLM."""
    words = [w for w in str(text or "").split() if any(ch.isalnum() for ch in w)]
    if not 1 <= len(words) <= COVER_MAX_WORDS:
        raise CoverTextInvalid(f"cover text needs 1-{COVER_MAX_WORDS} words, got {len(words)}: {text!r}")
    if max(map(len, words)) > MAX_WORD_CHARS:
        raise CoverTextInvalid(f"cover word longer than {MAX_WORD_CHARS} characters: {text!r}")
    return words


def title_lines(words: list[str]) -> list[str]:
    """One line for one word, else two lines of about equal length; the last line is the template's key line."""
    if len(words) == 1:
        return [words[0].upper()]
    cut = min(range(1, len(words)), key=lambda i: (abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))), i))
    return [" ".join(words[:cut]).upper(), " ".join(words[cut:]).upper()]


def template_spec(name: str) -> dict:
    path = TEMPLATE_DIR / f"{name}.html"
    if not path.is_file():
        raise CoverError(f"unknown template {name!r}")
    found = re.search(r'id="spec">(\{.*?\})</script>', path.read_text("utf-8"))
    if not found:
        raise CoverError(f"template {name!r} has no spec")
    return json.loads(found.group(1))


def place_host(cut: Cutout, spec: dict, settings: dict) -> dict:
    """Canvas placement of the cutout: z (work px -> canvas px) and the offset of its top left corner.

    The face stays in the middle and moves only as far as the jacket needs to run past a canvas edge that the clean
    window cuts; when that is too far the host gets larger instead."""
    cw, _ = CANVAS["9:16"]
    W = cut.rgba.shape[1]
    solid = cut.rgba[..., 3] > 128
    fx, _, fw, _ = cut.face
    centre = fx + fw / 2
    top_cut = float(solid[:3].any(0).sum()) > CUT_HAIR_SHARE * fw
    if top_cut and (spec.get("needs_free_hair") or settings.get("free_hair")):
        raise CutoutFailed("the frame cuts the hair")
    hair = 0 if top_cut else cut.hair_top
    low = solid[cut.chin:]
    touches = (bool(low[:, :3].any()), bool(low[:, -3:].any()))
    z = spec["head"] / (cut.chin - hair)
    reach = cw / 2 - settings["max_shift"]
    for side, room in zip(touches, (centre, W - centre)):
        if side:
            z = max(z, reach / room)
    if all(touches):
        z = max(z, cw / W)
    z = min(z, settings["max_upscale"] * cut.scale)
    if z * (cut.chin - hair) > settings["max_head_height"]:
        raise CutoutFailed(f"the head would be {z * (cut.chin - hair):.0f} px tall and leave no room for the title")
    most = centre * z if touches[0] else 1e9                   # face centre may not be further right than this
    least = cw - (W - centre) * z if touches[1] else -1e9
    if least > most + 1:
        raise CutoutFailed(f"the clean window is too narrow for the canvas ({W * z:.0f} of {cw} px)")
    middle = min(max(cw / 2, least), most)
    if abs(middle - cw / 2) > settings["max_shift"] + 40:
        raise CutoutFailed(f"the host would sit {abs(middle - cw / 2):.0f} px off centre")
    # a head that had to grow moves up (24 px of air at least), so the title keeps its room under the chin
    top = 0 if top_cut else max(24, min(spec["hair_top"], spec["chin_max"] - z * (cut.chin - hair)))
    return {"z": z, "x": middle - centre * z, "y": top - hair * z, "top_cut": top_cut}


def _lift(rgb: np.ndarray) -> np.ndarray:
    """Streams are dim: brighter mid tones and a little more colour, while black hair and jacket stay black.
    Tone only; the face itself is not changed."""
    x = np.clip(rgb / 255, 0, 1)
    mid = np.clip((x.mean(2, keepdims=True) - .08) / .3, 0, 1)
    v = 255 * (x * (1 - mid) + x ** .84 * 1.08 * mid)
    grey = v.mean(2, keepdims=True)
    return np.clip(grey + (v - grey) * 1.12, 0, 255)


def compose_host(cut: Cutout, place: dict, outline: int, work: Path) -> None:
    """Writes host.png (and outline.png, a smooth white silhouette) at canvas size."""
    import cv2
    cw, ch = CANVAS["9:16"]
    z = place["z"]
    rows = int(np.ceil((ch - place["y"]) / z)) + 2
    rgba = complete_body(cut, max(0, rows - cut.rgba.shape[0])).astype(np.float32)
    a = rgba[..., 3:] / 255
    size = (round(rgba.shape[1] * z), round(rgba.shape[0] * z))
    how = cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC
    flat = cv2.resize(np.dstack([_lift(rgba[..., :3]) * a, a]), size, interpolation=how)      # premultiplied
    x, y = round(place["x"]), round(place["y"])
    canvas = np.zeros((ch, cw, 4), np.float32)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(cw, x + size[0]), min(ch, y + size[1])
    canvas[y0:y1, x0:x1] = flat[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = np.clip(canvas[..., 3], 0, 1)
    rgb = canvas[..., :3] / np.maximum(alpha, 1e-3)[..., None]
    rgb = np.clip(rgb + .45 * (rgb - cv2.GaussianBlur(rgb, (0, 0), 1.6)) * (alpha > .98)[..., None], 0, 255)
    Image.fromarray(np.dstack([rgb, alpha * 255]).round().astype(np.uint8), "RGBA").save(work / "host.png")
    if outline:
        pad = 4 * outline
        mask = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        mask[:pad] = 0
        smooth = (cv2.GaussianBlur(mask, (0, 0), 5) > .4).astype(np.uint8)                    # no hair-thin spikes
        away = cv2.distanceTransform(1 - smooth, cv2.DIST_L2, 5)
        ring = cv2.GaussianBlur(np.clip(outline - away + .5, 0, 1), (0, 0), 1)[pad:-pad, pad:-pad]
        white = np.full((ch, cw, 3), 255, np.float32)
        Image.fromarray(np.dstack([white, ring * 255]).round().astype(np.uint8), "RGBA").save(work / "outline.png")


def render_cover(template: str, frame: FrameCandidate, text: str, *, out_png: Path, settings: dict | None = None,
                 work_dir: Path | None = None, cut: Cutout | None = None) -> dict:
    """Returns the design dict for _cover.json["design"]. `cut` avoids a second cutout of the same frame."""
    s = resolve(settings)
    spec = template_spec(template)
    if frame.layout is None or frame.window is None:
        raise NoUsableFrame(f"frame t={frame.t} has no clean window for the host")
    lines = title_lines(cover_words(text))
    cw, ch = CANVAS["9:16"]
    out_png = Path(out_png)
    work = Path(work_dir) if work_dir else out_png.parent / ".render" / out_png.stem
    work.mkdir(parents=True, exist_ok=True)
    cut = cut or cut_host(frame.path, frame.window, frame.face, head_span=frame.head_span)
    place = place_host(cut, spec, s)
    compose_host(cut, place, int(spec["outline"]), work)
    z, (fx, fy, fw, fh) = place["z"], cut.face
    hair, chin = place["y"] + cut.hair_top * z, place["y"] + cut.chin * z
    face_box = [round(place["x"] + fx * z), round(place["y"] + fy * z), round(fw * z), round(fh * z)]
    cover = {"lines": lines, "hair": round(hair), "chin": round(chin), "face": face_box,
             "safe": s["safe_bottom_9x16"], "min_font": s["title_font_min"],
             "seed": int(hashlib.sha256(" ".join(lines).encode()).hexdigest()[:6], 16)}
    document = (TEMPLATE_DIR / f"{template}.html").read_text("utf-8")
    for key, value in (("BASE", (TEMPLATE_DIR / "base.css").read_text("utf-8")), ("FONT_URI", FONT.as_uri()),
                       ("KIT", (TEMPLATE_DIR / "kit.js").read_text("utf-8")),
                       ("COVER", json.dumps(cover, ensure_ascii=False).replace("<", "\\u003c"))):
        document = document.replace("{{" + key + "}}", value)
    info = html_render.render_html(document, size=(cw, ch), out_png=out_png, transparent=False, assets_dir=work,
                                   measure_js=MEASURE_JS)
    got = info["measure"]
    boxes = got["boxes"]
    x, y = min(b[0] for b in boxes), min(b[1] for b in boxes)
    box = [x, y, max(b[0] + b[2] for b in boxes) - x, max(b[1] + b[3] for b in boxes) - y]
    return {"design": f"thumbs-v1/{template}", "template": template, "layout": frame.layout, "fmt": "9:16",
            "canvas": [cw, ch], "window": frame.window, "upscale": round(z * cut.scale, 4), "font": "Anton",
            "font_size": got["font_size"], "line_sizes": got["line_sizes"], "title_lines": lines,
            "title_boxes": boxes, "title_box": box, "face_box": face_box, "hair_y": round(hair, 1),
            "hair_cut_by_frame": place["top_cut"], "face_canvas_chin_y": round(chin, 1), "cutout": cut.metrics,
            "safe_bottom": s["safe_bottom_9x16"], "title_bottom": box[1] + box[3], "sha256": info["sha256"],
            "chromium_version": info["chromium_version"]}
