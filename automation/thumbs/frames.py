"""Frame picker for thumbs-v1: one ffmpeg decode, fixed grid, clean-window layout planning.

Detectors are imported from automation.cover_frames (not edited). The layout plan finds, per frame, the widest
window around the host without chat, score panels or widgets; `cutout.py` then lifts the host out of that window
and a template places them. A frame without such a window is not used for a cover. This is feasibility, not a hold.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageStat

from automation.thumbs.settings import CANVAS, resolve


class CoverError(ValueError):
    """Base for every thumbs-v1 failure; callers record `type(exc).__name__: message`."""


class NoUsableFrame(CoverError):
    """No frame passes the face/overlay checks for any template."""


class CoverTextInvalid(CoverError):
    """Cover text is not 1-6 words (rule from thumbnail.py)."""


@dataclass(frozen=True)
class FrameCandidate:
    t: float
    path: str
    face: list[int] | None            # x, y, w, h in native source pixels
    upscale: float                    # window -> canvas scale for the chosen layout (1.0 = native)
    sharpness: float
    eyes_open: float
    gaze_down: float
    yaw: float
    energy: float
    host_similarity: float | None
    overlay_mask_coverage: float      # share of the chosen window covered by overlay text (0.0 = chat-free)
    layout: str | None = None         # "cutout" | None (no clean window for the host)
    window: list[int] | None = None   # x, y, w, h in native source pixels
    head_span: list[int] | None = None   # x0, x1, y: above source row y only these columns are clean
    face_frac: float = 0.0
    score: float = 0.0
    source_size: tuple[int, int] = (0, 0)
    host_note: str = ""

    def evidence(self) -> dict:
        return {"t": self.t, "layout": self.layout, "window": self.window, "head_span": self.head_span, "face": self.face,
                "upscale": round(self.upscale, 3), "sharpness": round(self.sharpness, 3),
                "eyes_open": round(self.eyes_open, 3), "gaze_down": round(self.gaze_down, 3),
                "yaw": round(self.yaw, 3), "energy": round(self.energy, 3),
                "host_similarity": None if self.host_similarity is None else round(self.host_similarity, 3),
                "host_note": self.host_note, "overlay_mask_coverage": round(self.overlay_mask_coverage, 4),
                "score": round(self.score, 4)}


# Template preference per content type (classes from automation/clip_selection/content_type.py). The first
# `variants` of them are made; the best frame gets the first one. `thumbnail.thumbs.templates` overrides the list.
TEMPLATE_ORDER = {
    "moment": ("burst", "glow", "poster", "neon", "newspaper"),
    "debate": ("newspaper", "glow", "burst", "poster", "neon"),
    "comedy": ("poster", "burst", "neon", "newspaper", "glow"),
    "news": ("newspaper", "neon", "poster", "glow", "burst"),
}
TEMPLATES = tuple(sorted(TEMPLATE_ORDER["moment"]))


def choose_templates(content_type: str, override: list[str] | None = None) -> list[str]:
    """Pure function; unknown labels use the debate order exactly as classify_content_type does."""
    if override:
        unknown = [name for name in override if name not in TEMPLATES]
        if unknown:
            raise CoverError(f"unknown template {unknown[0]!r} (known: {', '.join(TEMPLATES)})")
        return list(dict.fromkeys(override))
    return list(TEMPLATE_ORDER.get(str(content_type), TEMPLATE_ORDER["debate"]))


def time_grid(start: float, end: float, count: int) -> list[float]:
    """Fixed, wall-clock-free grid, centred in `count` equal slices inside the clip."""
    margin = min(0.5, (end - start) * 0.04)
    step = (end - start - 2 * margin) / count
    return [round(start + margin + step * (i + 0.5), 3) for i in range(count)]


# ── clean-window solver ────────────────────────────────────────────────────

HEAD_SIDE = .68               # face widths from the middle of the face to the outside of the hair (measured: 0.665)


class _Clean:
    def __init__(self, mask: np.ndarray, grid: int = 8):
        self.grid, self.mask = grid, mask
        self.integral = np.pad(mask.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def covered(self, x: int, y: int, w: int, h: int) -> int:
        g, (gh, gw) = self.grid, self.mask.shape
        x1, y1 = x // g, y // g
        x2, y2 = min(gw, math.ceil((x + w) / g)), min(gh, math.ceil((y + h) / g))
        i = self.integral
        return int(i[y2, x2] - i[y1, x2] - i[y2, x1] + i[y1, x1])


def _widen(mask: np.ndarray, side_share: float, bottom_share: float = 0.0) -> np.ndarray:
    """Extra margin around overlay panels, as a share of the source width. CRAFT finds the text, but a panel is
    wider than its text and faint text is missed: on the 2026-12-12 stream the header bar ends 167 px (4.3 % of
    the width) right of the last detected word, and overlay_mask pads only ~1 %. Vertically 60 % of that margin
    is enough. `bottom_share` masks the bottom strip where controls/superchat widgets sit without readable text."""
    import cv2
    cx = max(1, round(mask.shape[1] * side_share))
    cy = max(1, round(cx * .6))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * cx + 1, 2 * cy + 1))
    wide = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    if bottom_share:
        wide[int(mask.shape[0] * (1 - bottom_share)):, :] = True
    return wide


def plan_layout(src: tuple[int, int], face: list[int] | None, clean: _Clean, settings: dict) -> dict | None:
    """The clean window that shows the host best, or None when overlays leave no usable one.

    For each top/bottom pair the window grows sideways from the face until it meets an overlay. It must be wide
    enough that, at canvas scale, the jacket runs past both canvas edges: a window side inside the canvas would be
    a straight cut through the shoulder. Beside the head there is no shoulder, so above the middle of the face only
    the head's own columns must be clean (`head_span`): a panel up there must not cost the hair."""
    if face is None:
        return None
    sw, sh = src
    cw, _ = CANVAS["9:16"]
    fx, fy, fw, fh = face
    cx, chin, hair = fx + fw / 2, fy + fh, fy - .6 * fh       # the landmark hull starts at the forehead
    wanted = settings["head_height"] / (chin - hair)
    reach = cw / 2 - settings["max_shift"]
    g, cols = clean.grid, clean.mask.shape[1]
    best, split = None, fy + fh // 2
    tops = {max(0, int(v)) for v in (0, hair - .2 * fh, hair, fy - .4 * fh, fy - .2 * fh)}
    above = np.flatnonzero(clean.mask[:max(0, int(fy)) // g, max(0, int(fx)) // g:math.ceil((fx + fw) / g)].any(axis=1))
    if above.size:                                            # a bar over the head costs only its own rows of hair
        tops.add((int(above[-1]) + 1) * g)
    tops = sorted(tops)
    bottoms = {min(sh, int(chin + v * fh)) for v in (.05, .15, .3, .5, .8, 1.2)}
    for half in (.5, 1.0, 1.5):                               # and exactly down to the panel under the host
        under = clean.mask[chin // g + 1:, max(0, int(cx - half * fw)) // g:math.ceil((cx + half * fw) / g)].any(axis=1)
        if under.any():
            bottoms.add((chin // g + 1 + int(under.argmax())) * g)

    def extent(y0, y1):
        """Clean columns around the face between two source rows."""
        dirty = np.flatnonzero(clean.mask[y0 // g:math.ceil(y1 / g)].any(axis=0))
        before, after = dirty[dirty < cx / g], dirty[dirty >= cx / g]
        return ((int(before[-1]) + 1) * g if before.size else 0,
                min(sw, int(after[0]) * g) if after.size else min(sw, cols * g))

    for top in tops:
        for bottom in sorted(bottoms):
            if bottom < chin:
                continue
            (h0, h1), (x0, x1) = extent(top, split), extent(split, bottom)
            left, right = cx - x0, x1 - cx
            if x0 > fx or x1 < fx + fw or min(cx - h0, h1 - cx) < HEAD_SIDE * fw:
                continue
            need = max(reach / left, reach / right, cw / (left + right))
            scale = min(max(wanted, need), settings["max_upscale"])
            if need > scale or scale * (chin - hair) > settings["max_head_height"]:
                continue
            middle = min(max(cw / 2, cw - right * scale), left * scale)
            cost = (2 * abs(math.log(scale / wanted)) + abs(middle - cw / 2) / (cw / 2)
                    + 1.5 * max(0.0, (top - hair) / fh) + .8 * max(0.0, .5 - (bottom - chin) / fh))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, top, bottom, x0, x1, scale, middle, h0, h1)
    if best is None:
        return None
    cost, top, bottom, x0, x1, scale, middle, h0, h1 = best
    spare = .18 * cw / scale                                  # room for a larger or shifted host at render time
    x0, x1 = max(x0, int(cx - middle / scale - spare)), min(x1, math.ceil(cx + (cw - middle) / scale + spare))
    return {"layout": "cutout", "window": [x0, top, x1 - x0, bottom - top], "upscale": scale,
            "head_span": [max(h0, x0), min(h1, x1), split] if h0 > x0 or h1 < x1 else None,
            "face_frac": fw * scale / cw, "cost": cost}


def window_coverage(clean: _Clean, window: list[int], head_span: list[int] | None = None) -> float:
    """Share of the used pixels under overlay text; what `head_span` leaves out is never used."""
    x, y, w, h = window
    g, parts = clean.grid, [(x, y, w, h)]
    if head_span:
        x0, x1, split = head_span
        parts = [(x0, y, x1 - x0, split - y), (x, split, w, y + h - split)]
    cells = sum((math.ceil((a + c) / g) - a // g) * (math.ceil((b + d) / g) - b // g) for a, b, c, d in parts)
    return sum(clean.covered(*part) for part in parts) / max(1, cells)


# ── picker ─────────────────────────────────────────────────────────────────

def _decode(source: Path, start: float, end: float, count: int, scratch: Path) -> list[tuple[float, Path]]:
    """ONE ffmpeg decode of the range -> `count` frames on the fixed grid.

    round=up makes output frame n the last source frame at or before its grid time. round=near kept the last
    one before n + 0.5, so every cover frame (and its recorded `t`) was half a grid step late."""
    grid = time_grid(start, end, count)
    step = (grid[-1] - grid[0]) / (count - 1) if count > 1 else 1.0
    scratch.mkdir(parents=True, exist_ok=True)
    pattern = scratch / "f_%03d.jpg"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-ss", f"{grid[0]:.3f}",
           "-i", str(source), "-vf", f"fps=fps={1 / step:.8f}:start_time=0:round=up", "-frames:v", str(count),
           "-q:v", "2", str(pattern)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=900)
    paths = sorted(scratch.glob("f_*.jpg"))
    return list(zip(grid, paths))


def _sharpness(image: Image.Image, face: list[int]) -> float:
    import cv2
    x, y, w, h = face
    crop = image.crop((max(0, x), max(0, y), x + w, y + h)).convert("L").resize((256, 256), Image.Resampling.BOX)
    var = float(cv2.Laplacian(np.asarray(crop), cv2.CV_64F).var())
    return min(1.0, math.log1p(var) / math.log1p(400.0))


def _default_host(image_bgr: np.ndarray, face: list[int]) -> float | None:
    from utils import face_matcher
    encodings = face_matcher.get_host_encodings()
    if not encodings:
        return None
    emb = face_matcher._extract_embedding(image_bgr, tuple(face))
    if emb is None:
        return None
    return max(face_matcher._compute_similarity(emb, e) for e in encodings)


def pick_frames(source: Path, start: float, end: float, *, count: int = 24, scratch: Path, seed: int,
                settings: dict | None = None, face_fn: Callable | None = None,
                text_fn: Callable | None = None, host_fn: Callable | None = None,
                host_top: int = 6) -> list[FrameCandidate]:
    """One ffmpeg decode of [start, end] -> `count` frames on a fixed grid, analysed with
    cover_frames.analyse_face / detect_text_boxes. Sorted by (-score, t). `seed` is recorded by the
    caller; nothing here is random."""
    from automation import cover_frames as cf
    s = resolve(settings)
    face_fn, text_fn = face_fn or cf.analyse_face, text_fn or cf.detect_text_boxes
    host_fn = _default_host if host_fn is None else host_fn
    decoded = _decode(Path(source), start, end, count, Path(scratch))
    if not decoded:
        raise NoUsableFrame("ffmpeg produced no frames for the clip range")

    rows = []                                              # per frame: analysis kept until masks exist
    for t, path in decoded:
        with Image.open(path) as opened:
            native = opened.convert("RGB")
        k = min(1.0, 1280 / native.width)
        small = native if k == 1 else native.resize((round(native.width * k), round(native.height * k)),
                                                    Image.Resampling.LANCZOS)
        arr = np.asarray(small)
        face, expr = face_fn(arr)
        boxes = text_fn(arr)
        if face:
            face = [int(v / k) for v in face]
        rows.append({"t": t, "path": str(path), "size": native.size, "small": arr, "k": k, "face": face,
                     "expr": expr or {}, "boxes": [[int(v / k) for v in b] for b in boxes],
                     "sharp": _sharpness(native, face) if face else 0.0,
                     "luma": ImageStat.Stat(native.convert("L")).mean[0]})

    size = rows[0]["size"]
    plans = []
    for i, row in enumerate(rows):
        neighbours = [r["boxes"] for r in rows[max(0, i - s["mask_neighbours"]):i + s["mask_neighbours"] + 1]
                      if r["size"] == size]
        clean = _Clean(_widen(cf.overlay_mask(size, neighbours), s["overlay_side_margin"],
                              s["source_bottom_margin"]))
        plan = plan_layout(size, row["face"], clean, s)
        plans.append((plan, window_coverage(clean, plan["window"], plan["head_span"]) if plan else 0.0))

    scored = []
    for row, (plan, coverage) in zip(rows, plans):
        e = row["expr"]
        sharp = row["sharp"]
        frame = cf.FrameAnalysis(time=row["t"], path=row["path"], size=row["small"].shape[1::-1],
                                 luma=row["luma"],
                                 face=[int(v * row["k"]) for v in row["face"]] if row["face"] else None,
                                 expression=e)
        base = cf.score_frame(frame, row["small"]) if row["face"] else 0.0
        energy, eyes, _ = cf.face_terms(e) if e else (0.0, 0.0, 0.0)
        scored.append(FrameCandidate(
            t=row["t"], path=row["path"], face=row["face"],
            upscale=plan["upscale"] if plan else 0.0, sharpness=sharp, eyes_open=eyes,
            gaze_down=e.get("look_down", 0.0), yaw=e.get("yaw", 0.0), energy=energy,
            host_similarity=None, overlay_mask_coverage=coverage,
            layout=plan["layout"] if plan else None, window=plan["window"] if plan else None,
            head_span=plan["head_span"] if plan else None, face_frac=plan["face_frac"] if plan else 0.0,
            score=(base + s["sharp_weight"] * sharp - s["layout_weight"] * plan["cost"]) if plan else -1e9,
            source_size=size))

    # Host check only for the best few feasible frames (SCRFD/histogram is the slow, weak part).
    order = sorted(range(len(scored)), key=lambda i: (-scored[i].score, scored[i].t))
    for i in [j for j in order if scored[j].layout][:host_top]:
        row, cand = rows[i], scored[i]
        note, sim = "", None
        try:
            bgr = np.ascontiguousarray(row["small"][:, :, ::-1])
            sim = host_fn(bgr, [int(v * row["k"]) for v in cand.face])
        except Exception as exc:                          # weak optional signal: keep the reason (A13)
            note = f"host_match_unavailable: {type(exc).__name__}: {exc}"
        penalty = s["host_penalty"] if sim is not None and sim < s["host_threshold"] else 0.0
        scored[i] = replace(cand, host_similarity=sim, host_note=note, score=cand.score - penalty)
    return sorted(scored, key=lambda c: (-c.score, c.t))
