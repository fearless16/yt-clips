"""Cover image metrics. Deterministic, CPU only (EasyOCR runs with gpu=False: the local LLM
holds ~29 of 32 GB of VRAM). cv2 and easyocr are imported lazily so importing this module is cheap.

Every threshold lives in weights.json, not here. The few constants below are measurement
settings (crop size, feed size), not scoring thresholds.
"""

from __future__ import annotations

import difflib
import math
import threading
from pathlib import Path
from typing import Callable

from automation.ranker.rank import RankerInputError

FACE_CROP_PX = 128        # face crops are compared at one size so sharpness is scale-comparable
FEED_LONG_SIDE_PX = 480   # a Shorts feed card is about 270x480; OCR reads the cover at this size
OCR_LANGS = ("en",)       # covers carry Roman text (cover_text is 1-3 Roman words)

_READER = None
_READER_LOCK = threading.Lock()


def _read_bgr(png: Path):
    import cv2
    import numpy as np
    try:
        data = np.fromfile(str(png), dtype=np.uint8)
    except OSError as exc:
        raise RankerInputError("png", f"cannot read {png}: {type(exc).__name__}: {exc}") from exc
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise RankerInputError("png", f"{png} is not a decodable image")
    return image


def _easyocr_text(rgb) -> str:
    """Default OCR: EasyOCR on CPU. The reader is built once and reused."""
    global _READER
    with _READER_LOCK:
        if _READER is None:
            import easyocr
            _READER = easyocr.Reader(list(OCR_LANGS), gpu=False, verbose=False)
        reading = _READER.readtext(rgb, detail=0, paragraph=False)
    return " ".join(str(part) for part in reading)


def _normal(text: str) -> str:
    return "".join(ch for ch in str(text).upper() if ch.isalnum())


def _check_box(name: str, box, width: int, height: int):
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box)):
        raise RankerInputError(name, f"need [x, y, w, h] numbers, got {box!r}")
    x, y, w, h = (int(round(v)) for v in box)
    if w < 4 or h < 4:
        raise RankerInputError(name, f"box {box!r} is too small to measure")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise RankerInputError(name, f"box {box!r} is outside the {width}x{height} image")
    return x, y, w, h


def _relative_luminance(bgr):
    import numpy as np
    rgb = bgr[..., ::-1].astype(np.float64) / 255.0
    lin = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def title_contrast(region_bgr) -> float:
    """WCAG ratio between the two dominant luminance clusters (Otsu split) in the title box.
    A flat region has one cluster and scores 1.0 (no contrast)."""
    import cv2
    import numpy as np
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    high, low = gray > threshold, gray <= threshold
    if not high.any() or not low.any():
        return 1.0
    lum = _relative_luminance(region_bgr)
    l_high, l_low = float(np.median(lum[high])), float(np.median(lum[low]))
    return (max(l_high, l_low) + 0.05) / (min(l_high, l_low) + 0.05)


def _sharpness(gray) -> float:
    """log10(1 + Laplacian variance) at a fixed size."""
    import cv2
    crop = cv2.resize(gray, (FACE_CROP_PX, FACE_CROP_PX), interpolation=cv2.INTER_AREA)
    return math.log10(1.0 + float(cv2.Laplacian(crop, cv2.CV_64F).var()))


def face_sharpness(png: Path, face_box: list[int]) -> float:
    """The ``face_sharpness`` metric alone, on the scale weights.json was tuned for."""
    import cv2
    image = _read_bgr(Path(png))
    x, y, w, h = _check_box("face_box", face_box, image.shape[1], image.shape[0])
    return round(_sharpness(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]), 6)


def image_metrics(png: Path, *, face_box: list[int] | None, title: str, safe_area: tuple,
                  title_box: list[int], upscale: float,
                  ocr_fn: Callable | None = None) -> dict:
    """Measure one cover PNG.

    face_box   [x, y, w, h] of the main face in the PNG; None measures whole-image sharpness
               and says so in ``sharpness_region``.
    title      the cover text the PNG is meant to show (for OCR similarity and word_count).
    safe_area  (x0, y0, x1, y1) px the title must stay inside.
    title_box  [x, y, w, h] of the rendered title (the renderer knows it; there is no guess).
    upscale    face-slot upscale the frame needed, passed in (it is a property of the frame).
    ocr_fn     optional ``fn(rgb_ndarray) -> str`` replacing EasyOCR (tests, other engines).

    Returns face_sharpness, upscale, title_contrast, ocr_similarity, safe_area_violation_px,
    text_area_ratio, word_count (+ ``sharpness_region``). Raises RankerInputError naming the
    field for any missing or invalid input; nothing defaults to 0.
    """
    import cv2
    if not isinstance(title, str) or not _normal(title):
        raise RankerInputError("title", "need cover text with at least one letter or digit")
    if isinstance(upscale, bool) or not isinstance(upscale, (int, float)) or not math.isfinite(upscale) or upscale <= 0:
        raise RankerInputError("upscale", f"need a positive number, got {upscale!r}")
    if not isinstance(safe_area, (list, tuple)) or len(safe_area) != 4 \
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in safe_area):
        raise RankerInputError("safe_area", f"need (x0, y0, x1, y1), got {safe_area!r}")
    image = _read_bgr(Path(png))
    height, width = image.shape[:2]
    tx, ty, tw, th = _check_box("title_box", title_box, width, height)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if face_box is None:
        sharp, region = _sharpness(gray), "image"
    else:
        fx, fy, fw, fh = _check_box("face_box", face_box, width, height)
        sharp, region = _sharpness(gray[fy:fy + fh, fx:fx + fw]), "face"

    # Feed-size OCR: shrink so the long side is FEED_LONG_SIDE_PX, as a feed card would show it.
    scale = FEED_LONG_SIDE_PX / max(width, height)
    feed = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)
    try:
        read = (ocr_fn or _easyocr_text)(cv2.cvtColor(feed, cv2.COLOR_BGR2RGB))
    except RankerInputError:
        raise
    except Exception as exc:  # OCR engine failure must name itself, never become a 0 (A13)
        raise RankerInputError("ocr_similarity", f"OCR failed: {type(exc).__name__}: {exc}") from exc
    similarity = difflib.SequenceMatcher(None, _normal(read), _normal(title)).ratio()

    x0, y0, x1, y1 = safe_area
    violation = (max(0, x0 - tx) + max(0, y0 - ty) + max(0, tx + tw - x1) + max(0, ty + th - y1))

    return {
        "face_sharpness": round(sharp, 6),
        "sharpness_region": region,
        "upscale": round(float(upscale), 6),
        "title_contrast": round(title_contrast(image[ty:ty + th, tx:tx + tw]), 6),
        "ocr_similarity": round(similarity, 6),
        "safe_area_violation_px": int(violation),
        "text_area_ratio": round(tw * th / float(width * height), 6),
        "word_count": len(title.split()),
    }
