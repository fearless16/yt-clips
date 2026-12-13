"""Reusable 9:16 Shorts cover: an expressive real frame, designed, not screenshotted.

Layout (1080x1920):
  * Subject: an overlay-free source window (see cover_frames) at full width,
    zoomed and positioned from the face landmarks (hair at the top, face at
    most FACE_MAX_WIDTH wide, upscale at most MAX_UPSCALE), graded for punch
    and feathered into the backdrop below the mouth. No box or frame, so it
    does not read as a cropped video still.
  * Hook: one to three words in heavy type, white plus an accent line, thick
    stroke, hard shadow, slight tilt, directly under the mouth and above
    TEXT_BOTTOM, the band the Shorts feed title and buttons cover.
  * Backdrop: the same window, heavily blurred, darkened and tinted. It holds
    no stream UI because it is built only from the clean window.

Nothing is generated: the person, expression and scene are an unchanged real
frame. Composition is not editorial approval.
"""

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from automation.artifacts import COVER_MAX_WORDS
from automation.caption_design import caption_font

DESIGN_VERSION = "spotlight-v2"
CANVAS = (1080, 1920)
HEAD_TOP = 40                # hair line on the canvas
TEXT_BOTTOM = 1580           # feed title/buttons cover roughly the last 18 %
TEXT_GAP = 36                # hook starts this far below the mouth
FACE_MAX_WIDTH = .86         # landmark hull share of canvas width
MAX_UPSCALE = 2.0            # Lanczos beyond 2x looks soft on faces
TEXT_MAX_WIDTH = 960
INK = (10, 12, 20)
WHITE = (255, 255, 255)
ACCENT = (255, 214, 10)
TINT = (12, 18, 40)


def _font(size: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(caption_font()), size)
    font.set_variation_by_axes([800])
    return font


def _lines(words: list[str]) -> list[str]:
    if len(words) <= 1:
        return words
    split = min(range(1, len(words)),
                key=lambda i: (abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))), -i))
    return [" ".join(words[:split]), " ".join(words[split:])]


def _fade_mask(size: tuple[int, int], top_fade: int, bottom_from: int) -> Image.Image:
    """Smoothstep fade-in over `top_fade` px and fade-out from `bottom_from`."""
    w, h = size
    smooth = lambda t: t * t * (3 - 2 * t)
    column = Image.new("L", (1, h), 255)
    for y in range(h):
        alpha = 1.0
        if top_fade and y < top_fade:
            alpha *= smooth(y / top_fade)
        if y >= bottom_from:
            alpha *= 1 - smooth((y - bottom_from) / max(1, h - bottom_from))
        column.putpixel((0, y), int(255 * alpha))
    return column.resize(size)


def _vignette(size: tuple[int, int], strength: float) -> Image.Image:
    w, h = size
    mask = Image.new("L", (w // 8, h // 8), 0)
    ImageDraw.Draw(mask).ellipse((-w // 40, -h // 60, w // 8 + w // 40, h // 8 + h // 30), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(w // 40)).resize(size, Image.Resampling.BILINEAR)
    dark = Image.new("RGB", size, (0, 0, 0))
    return Image.composite(Image.new("RGB", size, (255, 255, 255)),
                           Image.blend(dark, Image.new("RGB", size, (255, 255, 255)), 1 - strength), mask)


def _grade(image: Image.Image, upscale: float) -> Image.Image:
    image = ImageOps.autocontrast(image, cutoff=(.4, .6), preserve_tone=True)
    image = ImageEnhance.Color(image).enhance(1.18)
    image = ImageEnhance.Contrast(image).enhance(1.08)
    # Enlargement softens; recover edge contrast in proportion, never halo.
    percent = int(min(140, 60 + 50 * max(0.0, upscale - 1)))
    return image.filter(ImageFilter.UnsharpMask(radius=2.2, percent=percent, threshold=2))


def _hook_layer(lines: list[str], top: int) -> tuple[Image.Image, list[int], int]:
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    size = None
    for candidate in range(220, 107, -4):
        font = _font(candidate)
        stroke = max(8, candidate // 11)
        if max(probe.textlength(line, font=font) for line in lines) + 2 * stroke <= TEXT_MAX_WIDTH:
            size = candidate
            break
    if size is None:
        raise ValueError("Cover hook cannot fit at a readable size")
    font, stroke = _font(size), max(8, size // 11)
    line_height = int(size * 1.02)
    block = line_height * len(lines)
    layer = Image.new("RGBA", CANVAS)
    shadow = Image.new("RGBA", CANVAS)
    draw, shadow_draw = ImageDraw.Draw(layer), ImageDraw.Draw(shadow)
    for index, line in enumerate(lines):
        y = top + index * line_height
        fill = ACCENT if index == len(lines) - 1 and len(lines) > 1 else WHITE
        at = (CANVAS[0] / 2, y)
        shadow_draw.text((at[0] + 10, y + 14), line, font=font, anchor="mt",
                         fill=(0, 0, 0, 200), stroke_width=stroke, stroke_fill=(0, 0, 0, 200))
        draw.text(at, line, font=font, anchor="mt", fill=fill, stroke_width=stroke, stroke_fill=INK)
    shadow = shadow.filter(ImageFilter.GaussianBlur(6))
    layer = Image.alpha_composite(shadow, layer)
    # A small tilt reads as energy, not as a lower-third caption.
    layer = layer.rotate(2.5, resample=Image.Resampling.BICUBIC, center=(CANVAS[0] / 2, top + block / 2))
    bounds = list(layer.getbbox() or (0, 0, 0, 0))
    return layer, bounds, size


def compose_cover(source: Image.Image, crop: dict | None, text: str, face: list[int] | None = None):
    """Compose the cover from `crop` (an overlay-free window) of `source`."""
    # Punctuation-only tokens ("=", "-") are SEO residue, not hook words.
    words = [word for word in text.upper().split() if any(ch.isalnum() for ch in word)]
    if len(words) > COVER_MAX_WORDS or (words and max(map(len, words)) > 24):
        raise ValueError(f"Cover needs an honest hook of at most {COVER_MAX_WORDS} short words")
    image = source.convert("RGB")
    if crop is not None:
        x, y, w, h = (int(crop[k]) for k in ("x", "y", "width", "height"))
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > image.width or y + h > image.height:
            raise ValueError("Cover crop lies outside source")
        image = image.crop((x, y, x + w, y + h))
    backdrop = ImageOps.fit(image, CANVAS, method=Image.Resampling.BILINEAR, centering=(.5, .4))
    backdrop = backdrop.resize((CANVAS[0] // 6, CANVAS[1] // 6)).filter(ImageFilter.GaussianBlur(9))
    backdrop = ImageEnhance.Color(backdrop.resize(CANVAS, Image.Resampling.BICUBIC)).enhance(1.3)
    backdrop = Image.blend(ImageEnhance.Brightness(backdrop).enhance(.42), Image.new("RGB", CANVAS, TINT), .35)
    gradient = Image.linear_gradient("L").resize(CANVAS)          # 0 top -> 255 bottom
    backdrop = Image.composite(Image.new("RGB", CANVAS, (4, 6, 14)), backdrop,
                               gradient.point(lambda v: int(v * .75)))

    lines = _lines(words)
    rise = drop = 0
    if lines:
        # Probe mid-canvas: stroke and tilt extend above `top`, and a probe at
        # 0 would clip them and under-measure the block by ~35 px.
        probe_top = CANVAS[1] // 3
        _, probe, _ = _hook_layer(lines, probe_top)
        rise, drop = max(0, probe_top - probe[1]), probe[3] - probe_top
    mouth_limit = TEXT_BOTTOM - rise - drop - TEXT_GAP

    # Zoom from the face: hair at HEAD_TOP, mouth just above the hook, face
    # no wider than FACE_MAX_WIDTH, upscale <= MAX_UPSCALE. The landmark hull
    # spans upper forehead to chin; hair ~35 % above it, mouth at ~86 %.
    fill = CANVAS[0] / image.width
    if face is not None:
        ox, oy = (int(crop["x"]), int(crop["y"])) if crop else (0, 0)
        hair_src = face[1] - oy - .35 * face[3]
        mouth_src = face[1] - oy + .86 * face[3]
        centre_src = face[0] - ox + face[2] / 2
        scale = min(MAX_UPSCALE, FACE_MAX_WIDTH * CANVAS[0] / face[2])
    else:
        hair_src, mouth_src, centre_src = 0.0, .75 * image.height, image.width / 2
        scale = MAX_UPSCALE
    scale = max(fill, min(scale, (mouth_limit - HEAD_TOP) / max(1.0, mouth_src - hair_src)))
    resized = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    left = int(min(max(0, centre_src * scale - CANVAS[0] / 2), resized.width - CANVAS[0]))
    # Canvas y of the window's top edge; negative means headroom is cropped.
    top = int(min(HEAD_TOP - hair_src * scale, CANVAS[1] * .3))
    cut = max(0, -top)
    subject = _grade(resized.crop((left, cut, left + CANVAS[0], min(resized.height, cut + CANVAS[1]))), scale)
    top = max(0, top)
    mouth = top + mouth_src * scale - cut
    fade_from = int(max(0, min(subject.height - 160, mouth - top + 50)))
    # Feather only the headroom above the hair, never the head itself.
    top_fade = 0 if not top else int(min(180, max(0, hair_src * scale - cut)) if face is not None else 180)

    canvas = backdrop.copy()
    canvas.paste(subject, (0, top), _fade_mask(subject.size, top_fade, fade_from))
    canvas = ImageChops.multiply(canvas, _vignette(CANVAS, .38))
    text_bounds, font_size = None, None
    if lines:
        text_top = int(min(mouth + TEXT_GAP + rise, TEXT_BOTTOM - drop))
        hook, text_bounds, font_size = _hook_layer(lines, text_top)
        canvas = Image.alpha_composite(canvas.convert("RGBA"), hook).convert("RGB")
    return canvas, {
        "design": DESIGN_VERSION, "text": " ".join(words), "source_crop": crop, "face": face,
        "subject_box": [0, top, CANVAS[0], subject.height], "upscale": round(scale, 3), "mouth_y": round(mouth), "fade_from": fade_from,
        "text_bounds": text_bounds, "font_size": font_size, "review_status": "NOT CHECKED",
    }
