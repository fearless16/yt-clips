"""Pick an expressive, overlay-free subject window from real source frames.

Stream sources carry burned-in UI: chat columns, scorecards, chat callouts,
goal widgets and channel badges. Their positions differ per stream and some
appear intermittently, so nothing here hard-codes coordinates. Every overlay we
have seen is text-bearing, so a text detector (CRAFT via easyocr) runs on every
sampled frame. A frame's boxes plus its two neighbours', merged into panels,
mark what that frame's cover must not show. The subject window is then solved
around the face so that it touches none of that mask.

Frame choice uses MediaPipe face blendshapes (smile, open jaw, raised brows,
open eyes, frontal pose) plus face sharpness. This is a ranking signal, not
an editorial approval; the evidence records every candidate for review.

Each detector is optional at runtime. When a model is missing the analysis
degrades to the next best signal and records what it used. The exception is
the overlay detector: without it nothing can prove the cover is chat-free, so
the analysis raises and the clip gets no cover; `thumbnail.required` then holds its upload (C8).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageStat

from automation.cover_design import MAX_UPSCALE

ROOT = Path(__file__).resolve().parents[1]
LANDMARKER_MODEL = ROOT / "face_landmarker.task"

# Subject heights the composer accepts on a 1080-wide canvas (cover_design).
SUBJECT_ASPECTS = (1080 / 1400, 1080 / 1260, 1080 / 1120)
OCR_CANVAS = 1280          # CRAFT input size; overlay text stays >= ~9 px here


@dataclass
class FrameAnalysis:
    time: float
    path: str
    size: tuple[int, int]
    luma: float
    face: list[int] | None = None          # x, y, w, h of landmark hull
    expression: dict = field(default_factory=dict)
    score: float = 0.0
    text_boxes: list[list[int]] = field(default_factory=list)

    def evidence(self) -> dict:
        return {"source_time": round(self.time, 3), "path": self.path, "luma": round(self.luma, 1),
                "face": self.face, "expression": self.expression, "score": round(self.score, 4),
                "text_boxes": len(self.text_boxes)}


# ── detectors (lazy, optional) ──────────────────────────────────────────────

_LANDMARKER = None
_READER = None


def _landmarker():
    global _LANDMARKER
    if _LANDMARKER is None:
        from mediapipe.tasks.python import BaseOptions, vision
        _LANDMARKER = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER_MODEL)),
            output_face_blendshapes=True, num_faces=3, min_face_detection_confidence=0.4))
    return _LANDMARKER


def _reader():
    global _READER
    if _READER is None:
        import easyocr
        _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _READER


def detect_text_boxes(image: np.ndarray) -> list[list[int]]:
    """Axis-aligned text boxes [x1, y1, x2, y2] in source pixels."""
    h, w = image.shape[:2]
    scale = min(1.0, OCR_CANVAS / max(w, h))
    small = np.asarray(Image.fromarray(image).resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                                     Image.Resampling.BILINEAR)) if scale < 1 else image
    horizontal, free = _reader().detect(small, canvas_size=OCR_CANVAS, min_size=6,
                                        text_threshold=0.6, low_text=0.35)
    boxes = [[x1, y1, x2, y2] for x1, x2, y1, y2 in horizontal[0]]
    for polygon in free[0]:
        xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
        boxes.append([min(xs), min(ys), max(xs), max(ys)])
    return [[max(0, int(v / scale)) for v in box] for box in boxes]


def analyse_face(image: np.ndarray) -> tuple[list[int] | None, dict]:
    import mediapipe as mp
    result = _landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
    if not result.face_landmarks:
        return None, {}
    h, w = image.shape[:2]
    hulls = []
    for index, points in enumerate(result.face_landmarks):
        xs = [p.x * w for p in points]
        ys = [p.y * h for p in points]
        hulls.append((index, min(xs), min(ys), max(xs), max(ys)))
    index, x1, y1, x2, y2 = max(hulls, key=lambda item: (item[3] - item[1]) * (item[4] - item[2]))
    points = result.face_landmarks[index]
    shapes = {c.category_name: float(c.score) for c in result.face_blendshapes[index]}
    pair = lambda name: (shapes.get(f"{name}Left", 0) + shapes.get(f"{name}Right", 0)) / 2
    # Nose tip (1) between cheek extremes (234, 454): 0 frontal, 1 profile.
    left, right, nose = points[234].x, points[454].x, points[1].x
    yaw = min(1.0, abs((nose - left) / max(1e-6, right - left) - .5) * 2)
    # Head tilt from forehead (10) to chin (152), z on the scale of x: larger = head down. The eye blendshapes miss it:
    # a head bent over the keyboard still reads look_down 0.04 (2026-12-23 clip2). It includes the camera's own angle.
    top, chin = points[10], points[152]
    pitch = math.degrees(math.atan2((chin.z - top.z) * w, (chin.y - top.y) * h))
    # Eyes from the landmarks: lid opening, and how high the iris sits between the eye corners (both in eye widths;
    # higher = eyes to the lens). The blendshapes call eyes on the chat "look_down 0.06" when he smiles (2026-12-25).
    lid = up = 0.0
    if len(points) > 473:
        at = lambda i: np.array((points[i].x * w, points[i].y * h))
        for iris, outer, inner, upper, lower in ((468, 33, 133, 159, 145), (473, 362, 263, 386, 374)):
            wide = max(1e-6, float(np.linalg.norm(at(outer) - at(inner))))
            lid += float(np.linalg.norm(at(upper) - at(lower))) / wide / 2
            up += float((at(outer)[1] + at(inner)[1]) / 2 - at(iris)[1]) / wide / 2
    # Landmarks may extrapolate past the frame edge; the solver needs real pixels.
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
    expression = {
        "smile": round(pair("mouthSmile"), 3), "jaw_open": round(shapes.get("jawOpen", 0), 3),
        "brow_up": round(max(shapes.get("browInnerUp", 0), pair("browOuterUp")), 3),
        "eye_wide": round(pair("eyeWide"), 3), "blink": round(pair("eyeBlink"), 3),
        "look_down": round(pair("eyeLookDown"), 3), "yaw": round(yaw, 3),
        "pitch": round(pitch, 1), "lid": round(lid, 3), "gaze_up": round(up, 3),
    }
    return [int(x1), int(y1), int(x2 - x1), int(y2 - y1)], expression


def face_terms(e: dict) -> tuple[float, float, float]:
    """(energy, eyes_open, mouth_open) of a MediaPipe expression. Owner 2026-12-17: a mid-word open mouth and eyes
    down at chat look ugly on a cover, so an open jaw is a cost (not energy) and a downward gaze is not forgiven."""
    energy = .65 * e.get("smile", 0) + .35 * max(e.get("brow_up", 0), e.get("eye_wide", 0))
    return energy, 1 - e.get("blink", 0), max(0.0, e.get("jaw_open", 0) - .1)


def score_frame(frame: FrameAnalysis, image: np.ndarray) -> float:
    """Higher = more clickable. Faces dominate; faceless frames rank on detail."""
    gray = Image.fromarray(image).convert("L")
    exposure_ok = 30 <= frame.luma <= 225
    if frame.face is None:
        detail = ImageStat.Stat(gray.resize((480, 270)).filter(ImageFilter.FIND_EDGES)).var[0]
        return (math.log1p(detail) / 10) * (1 if exposure_ok else .2)
    x, y, w, h = frame.face
    face = gray.crop((x, y, x + w, y + h)).resize((256, 256))
    sharp = min(1.0, math.log1p(ImageStat.Stat(face.filter(ImageFilter.FIND_EDGES)).var[0]) / 7)
    e = frame.expression
    energy, eyes_open, mouth_open = face_terms(e)
    size = min(1.0, w / (image.shape[1] * .22))
    lens = min(.05, max(-.05, e.get("gaze_up", .06) - .06))         # measured: chat 0.03-0.06, lens 0.09-0.11
    score = (2 + 1.6 * energy + .7 * eyes_open - 3.0 * mouth_open - .4 * e["look_down"] - .8 * e["yaw"]
             + .35 * sharp + .25 * size + 12 * lens)
    return score * (1 if exposure_ok else .3)


# ── overlay mask and window solver ──────────────────────────────────────────

def overlay_mask(size: tuple[int, int], box_sets: list[list[list[int]]], grid: int = 8) -> np.ndarray:
    """Union of text boxes over time, merged into panels, at 1/grid resolution."""
    import cv2
    w, h = size
    gw, gh = math.ceil(w / grid), math.ceil(h / grid)
    mask = np.zeros((gh, gw), np.uint8)
    for boxes in box_sets:
        for x1, y1, x2, y2 in boxes:
            mask[max(0, y1 // grid):min(gh, y2 // grid + 1), max(0, x1 // grid):min(gw, x2 // grid + 1)] = 255
    # Chat lines/rows sit ~1-3 % of the width apart: close them into solid
    # panels, then pad so panel chrome (frames, avatars, bars) is excluded too.
    close = max(3, round(gw * .035)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close, close)))
    pad = max(3, round(gw * .022)) | 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (pad, pad))) > 0


def solve_window(size: tuple[int, int], mask: np.ndarray, face: list[int] | None,
                 aspects: tuple[float, ...] = SUBJECT_ASPECTS, min_width: int = 540, grid: int = 8,
                 chin: float = 1.05):
    """Clean window [x, y, w, h] with one of `aspects`, or None.

    With a face, the face hull should fill ~40-60 % of the window width, keep
    the hair in frame and reach `chin` x hull height below the hull top (the
    composer fades and covers the bottom of the window with the hook). Without
    a face, the largest clean window wins.
    """
    w, h = size
    gh, gw = mask.shape
    integral = np.pad(mask.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def clean(x, y, ww, hh):
        x1, y1 = x // grid, y // grid
        x2, y2 = min(gw, math.ceil((x + ww) / grid)), min(gh, math.ceil((y + hh) / grid))
        return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1] == 0

    if face is None:
        for aspect in aspects:
            for ww in range(min(w, int(h * aspect)), min_width - 1, -16):
                hh = int(ww / aspect)
                for y in range(0, h - hh + 1, 16):
                    for x in sorted(range(0, w - ww + 1, 16), key=lambda v: abs(v + ww / 2 - w / 2)):
                        if clean(x, y, ww, hh):
                            return [x, y, ww, hh]
        return None
    fx, fy, fw, fh = face
    # Hair sits above the landmark hull; keep it inside the window.
    top = max(0, int(fy - .45 * fh))
    cx = fx + fw / 2
    options = [(fraction, aspect) for fraction in (.5, .45, .55, .42, .6, .38, .66, .34, .72)
               for aspect in aspects]
    for fraction, aspect in options:
        ww = max(min_width, int(fw / fraction))
        if fw > ww * .8:
            continue
        hh = int(ww / aspect)
        if ww > w or hh > h:
            continue
        # Face centre from 50 % (centred) to 32/68 %; head top 4-16 % from window top.
        xs = [int(cx - ww * p) for p in (.5, .44, .56, .38, .62, .32, .68)]
        ys = [int(top - hh * p) for p in (.06, .1, .03, .14, 0.0, .18)]
        for y in ys:
            y = min(max(0, y), h - hh)
            if y > top or y + hh < fy + fh * chin:
                continue
            for x in xs:
                x = min(max(0, x), w - ww)
                if x > fx or x + ww < fx + fw:
                    continue
                if clean(x, y, ww, hh):
                    return [x, y, ww, hh]
    return None


# ── driver ──────────────────────────────────────────────────────────────────

def analyse_candidates(frames: list[tuple[float, Path]]) -> dict:
    """Rank frames, build the overlay mask, return the chosen window + evidence."""
    analyses, methods = [], set()
    for time, path in frames:
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
        image = np.asarray(rgb)
        frame = FrameAnalysis(time=time, path=str(Path(path).resolve()), size=rgb.size,
                              luma=ImageStat.Stat(rgb.convert("L")).mean[0])
        try:
            frame.face, frame.expression = analyse_face(image)
            methods.add("mediapipe_face_blendshapes")
        except Exception as exc:  # model missing/corrupt: rank on detail instead
            methods.add(f"face_unavailable:{type(exc).__name__}")
        try:
            frame.text_boxes = detect_text_boxes(image)
            methods.add("craft_text_overlay_mask")
        except Exception as exc:
            methods.add(f"overlay_detection_unavailable:{type(exc).__name__}")
        frame.score = score_frame(frame, image)
        analyses.append(frame)
    if not analyses:
        raise ValueError("No cover frames were sampled")
    if "craft_text_overlay_mask" not in methods:
        # An empty mask would pass any window, chat included.
        raise ValueError("Overlay detector unavailable (" + ", ".join(sorted(methods)) + "); cannot prove a chat-free cover")
    size = analyses[0].size
    same = [f for f in analyses if f.size == size]
    union = overlay_mask(size, [f.text_boxes for f in same])

    def mask_for(frame: FrameAnalysis) -> np.ndarray:
        # The cover shows this frame only, so intermittent overlays (chat
        # callouts) matter when present here. Neighbours cover a callout that
        # fades in or that the detector misses in one sample.
        index = same.index(frame)
        return overlay_mask(size, [f.text_boxes for f in same[max(0, index - 1):index + 2]])

    def chosen(frame, window, extra=()):
        return {"selected": frame, "window": window, "mask_coverage": round(float(union.mean()), 4),
                "candidates": analyses, "methods": sorted(methods | set(extra))}

    faces = sorted((f for f in same if f.face), key=lambda f: f.score, reverse=True)
    # Tiny (fixture/legacy) sources cannot meet the upscale cap; evidence records it.
    min_width = min(int(1080 / MAX_UPSCALE), size[0] // 2)
    for chin, label in ((1.05, ()), (.86, ("chin_cropped_window",))):
        for frame in faces:
            window = solve_window(size, mask_for(frame), frame.face, min_width=min_width, chin=chin)
            if window:
                return chosen(frame, window, label)
    if faces:
        # A cover that crops away the face or shows chat is worse than none:
        # the clip gets no cover, and `thumbnail.required` holds its upload (cancer-register C8).
        raise ValueError("No overlay-free window keeps the speaker's face; owner cover required")
    for frame in sorted(same, key=lambda f: f.score, reverse=True):
        window = solve_window(size, mask_for(frame), None, min_width=min_width)
        if window:
            return chosen(frame, window, ("faceless_window",))
    raise ValueError("No overlay-free cover window exists at a sharp enough scale")
