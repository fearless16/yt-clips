"""Cut the host (full hair, shoulders, jacket) out of ONE stream frame for the sticker-style covers.

Model: MediaPipe `selfie_multiclass_256x256.tflite` in the repo root (hair, skin and clothes are the host; background
and "others" are not). Only pixels of the planned clean window are read, so no chat or score panel can enter the cutout. The result is RGBA at about canvas
resolution plus the numbers the layout needs (real hair top, chin). `complete_body` continues the jacket below the
last source row: every template hides or fades that part, so the host never ends in a straight chest line.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from automation.thumbs.frames import CoverError

SEGMENTER_MODEL = Path(__file__).resolve().parents[2] / "selfie_multiclass_256x256.tflite"
WORK_WIDTH = 1400              # px; the canvas is 1080 wide, so nothing visible is lost
_SEGMENTER = None


class CutoutFailed(CoverError):
    """The host could not be separated cleanly in this frame (the engine tries its next frame)."""


@dataclass(frozen=True)
class Cutout:
    rgba: np.ndarray           # uint8, RGB order + alpha, work resolution, straight (not premultiplied)
    scale: float               # native source px -> work px
    hair_top: int              # work px
    chin: int
    face: list[int]            # x, y, w, h in work px
    body_rows: int             # rows that come from the source; below is `complete_body`
    metrics: dict


def _segmenter():
    global _SEGMENTER
    if _SEGMENTER is None:
        if not SEGMENTER_MODEL.is_file():
            raise CoverError(f"host segmentation model missing: {SEGMENTER_MODEL.name}")
        from mediapipe.tasks.python import BaseOptions, vision
        _SEGMENTER = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(SEGMENTER_MODEL)),
            output_confidence_masks=True, output_category_mask=False))
    return _SEGMENTER


def person_probability(rgb: np.ndarray) -> np.ndarray:
    """P(person) per pixel, 0-1, same size as `rgb`. Mean of the image and its mirror image."""
    import mediapipe as mp
    total = 0.0
    for flip in (False, True):
        view = np.ascontiguousarray(rgb[:, ::-1] if flip else rgb)
        masks = _segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=view)).confidence_masks
        seen = [np.squeeze(m.numpy_view()).astype(np.float32) for m in masks]
        p = 1.0 - seen[0] - seen[5]                                   # 0 background, 5 "others" (chair, accessories)
        total = total + (p[:, ::-1] if flip else p)
    return total / 2


def _guided(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.): moves the soft 256 px model edge onto the real hair/jacket edge."""
    import cv2
    box = lambda a: cv2.boxFilter(a, -1, (2 * radius + 1, 2 * radius + 1))
    mg, ms = box(guide), box(src)
    a = (box(guide * src) - mg * ms) / (box(guide * guide) - mg * mg + eps)
    return box(a) * guide + box(ms - a * mg)


def _spread(rgb: np.ndarray, weight: np.ndarray, sigmas=(3, 9, 30, 90)) -> np.ndarray:
    """Colour of the trusted (weight 1) pixels carried outwards; nearest trusted colours win."""
    import cv2
    out, got = np.zeros_like(rgb), np.zeros(weight.shape, np.float32)
    for sigma in sigmas:
        w = cv2.GaussianBlur(weight, (0, 0), sigma)
        colour = cv2.GaussianBlur(rgb * weight[..., None], (0, 0), sigma) / np.maximum(w, 1e-5)[..., None]
        take = np.clip(w / .15, 0, 1) * (1 - got)
        out += colour * take[..., None]
        got += take
    return out / np.maximum(got, 1e-3)[..., None]


def cut_host(path: Path | str, window: list[int], face: list[int], segment_fn=None, head_span=None) -> Cutout:
    """`window`, `face` and `head_span` (frames.plan_layout) are native source pixels. Raises CutoutFailed with the numbers when the mask is unusable."""
    import cv2
    from PIL import Image
    segment = segment_fn or person_probability
    x, y, w, h = window
    with Image.open(path) as opened:
        crop = opened.convert("RGB").crop((x, y, x + w, y + h))
    k = min(1.0, WORK_WIDTH / w)
    crop = crop.resize((round(w * k), round(h * k)), Image.Resampling.LANCZOS)
    rgb = np.asarray(crop)
    H, W = rgb.shape[:2]
    fx, fy, fw, fh = (round(v * k) for v in (face[0] - x, face[1] - y, face[2], face[3]))
    chin = fy + fh

    # one look at the whole window: a closer crop of the head was tried and took chair pieces for the host
    prob = segment(rgb).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    firm = np.clip((prob - .35) / .3, 0, 1)
    alpha = np.clip((_guided(gray, firm, max(4, round(fw * .02)), 2e-4) - .18) / .64, 0, 1)

    # keep the host only: the component under the face, without holes (mic, logo) inside the body
    solid = (alpha > .5).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, labels = cv2.connectedComponents(solid)
    inside = labels[max(0, fy):chin, max(0, fx):fx + fw]
    ids = np.bincount(inside[inside > 0]) if (inside > 0).any() else np.array([0])
    face_cover = float((inside > 0).mean()) if inside.size else 0.0
    if ids.max() == 0 or face_cover < .8:
        raise CutoutFailed(f"mask covers {face_cover:.0%} of the face")
    host = (labels == int(ids.argmax())).astype(np.uint8)
    body = np.vstack([host, np.ones((1, W), np.uint8)])              # a mic standing on the bottom edge is a hole too
    fill = np.zeros((H + 1, W), np.uint8)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(1 - body)
    for label in range(1, count):
        left, top, width, _, _ = stats[label]
        if top > chin and left > 0 and left + width < W:
            fill[parts == label] = 1
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    fill = cv2.GaussianBlur(cv2.dilate(fill[:H], grow).astype(np.float32), (0, 0), 2)
    alpha = np.maximum(alpha * cv2.dilate(host, np.ones((15, 15), np.uint8)), fill)

    if head_span:                                                     # beside the head: another panel, not the host
        left, right, split = (round((v - o) * k) for v, o in zip(head_span, (x, x, y)))
        left, right = max(0, left), min(W, right)
        crossing = sum(int((alpha[:split, at] > .5).sum()) for at, cut in ((left, left > 0), (right - 1, right < W)) if cut)
        if crossing > .04 * fh:
            raise CutoutFailed("a panel beside the head covers a part of the host")
        alpha[:split, :left] = alpha[:split, right:] = 0

    rows = np.flatnonzero((alpha[:, max(0, fx):fx + fw] > .5).mean(1) > .08)
    hair_top = int(rows[0])
    width_at = lambda row: float((alpha[min(H - 1, row)] > .5).mean())
    metrics = {"face_cover": round(face_cover, 3), "hair_top_share": round((fy - hair_top) / fh, 3),
               "shoulder_share": round(width_at(H - 1), 3), "soft_share": round(float(((alpha > .1) & (alpha < .9)).sum()
                                                                            / max(1, (alpha > .5).sum())), 4)}
    if (fy - hair_top) < .12 * fh and hair_top > 2:
        raise CutoutFailed(f"hair missing from the mask (top {metrics['hair_top_share']} face heights above the face)")

    trusted = cv2.erode((alpha > .97).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    base = rgb.astype(np.float32)
    clean = _spread(base, trusted)                                    # no wall colour left in the hair edge
    mix = cv2.GaussianBlur(trusted, (0, 0), 1.2)[..., None]
    colour = base * mix + (clean * .65 + base * .35) * (1 - mix)
    edge_dark = np.minimum(colour, np.maximum(clean + 12, 0))         # an edge may be darker, never lighter
    colour = np.where((alpha < .97)[..., None], edge_dark, colour)
    rgba = np.dstack([np.clip(colour, 0, 255), alpha * 255]).round().astype(np.uint8)
    return Cutout(rgba, k, hair_top, chin, [fx, fy, fw, fh], H, metrics)


MIN_LEAN = .4                 # an arm that ends straight up and down would run on as a ruler line down the cover


def complete_body(cut: Cutout, extra: int) -> np.ndarray:
    """RGBA with `extra` more rows: the jacket's own last rows carried down (soft, getting darker) and its outline
    running on at the angle it already has. It is a continuation to fade or cover, not a drawn body."""
    import cv2
    H, W = cut.rgba.shape[:2]
    if extra <= 0:
        return cut.rgba
    fh = cut.face[3]
    band = max(6, round(.05 * fh))
    src = cut.rgba[H - band:H].astype(np.float32)
    weight = (src[..., 3] > 250).astype(np.float32)
    total = weight.sum(0)
    good = np.flatnonzero(total > band * .5)
    if good.size < W * .1:
        raise CutoutFailed("no body at the bottom of the clean window")
    line = (src[..., :3] * weight[..., None]).sum(0) / np.maximum(total, 1)[..., None]
    cols = np.arange(W)
    line = np.stack([np.interp(cols, good, line[good, c]) for c in range(3)], 1)
    luma = line.mean(1)
    cap = 1.25 * np.median(luma)                                      # logo and piping do not run on as streaks
    calm = line * np.minimum(1, cap / np.maximum(luma, 1))[:, None]
    rows = np.arange(1, extra + 1, dtype=np.float32)[:, None]
    near, far = (cv2.GaussianBlur(v[None].astype(np.float32), (0, 0), s)[0] for v, s in ((line, 3), (calm, 70)))
    t = np.clip(rows / (.16 * fh), 0, 1)[..., None]
    t = t * t * (3 - 2 * t)
    body = (near[None] * (1 - t) + far[None] * t) * (1 - .5 * np.clip(rows / extra, 0, 1)[..., None])
    solid = cut.rgba[..., 3] > 128
    upper = np.flatnonzero(solid[max(0, H - round(.25 * fh))])
    run = min(H, round(.25 * fh))
    lean = lambda now, then: float(np.clip((then - now) / run, 0, 1)) if upper.size else .5
    left = good[0] - rows * max(MIN_LEAN, lean(good[0], upper[0] if upper.size else 0))
    right = good[-1] + rows * max(MIN_LEAN, lean(-good[-1], -upper[-1] if upper.size else 0))
    a = np.clip(np.minimum(cols[None] - left, right - cols[None]) + .5, 0, 1)
    if good[0] <= 2:
        a[:, :W // 2] = 1
    if good[-1] >= W - 3:
        a[:, W // 2:] = 1
    own = cut.rgba.copy()                                             # the last source rows ease into it: no seam line
    ease = min(H, round(.13 * fh))
    ramp = (np.arange(1, ease + 1, dtype=np.float32) / ease)[:, None, None]
    ramp = ramp * ramp * (3 - 2 * ramp) * (own[H - ease:, :, 3:] > 250)
    own[H - ease:, :, :3] = (own[H - ease:, :, :3] * (1 - ramp) + near[None] * ramp).round()
    return np.vstack([own, np.dstack([body, a * 255]).round().astype(np.uint8)])
