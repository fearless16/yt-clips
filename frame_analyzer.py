import json
import subprocess
import threading
from collections import Counter
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from utils.config import load_config
from utils.logger import get_logger
from utils.face_matcher import find_host_in_frame

log = get_logger("analyzer")

def _extract_embedding(frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    x, y, w, h = bbox
    face = frame_bgr[y:y + h, x:x + w]
    if face.size == 0:
        return None
    face = cv2.resize(face, (112, 112))
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    hist_l = cv2.calcHist([l], [0], None, [32], [0, 256]).flatten()
    hist_a = cv2.calcHist([a], [0], None, [32], [0, 256]).flatten()
    hist_b = cv2.calcHist([b], [0], None, [32], [0, 256]).flatten()
    hist = np.concatenate([hist_l, hist_a, hist_b])
    hist = hist / max(hist.sum(), 1)
    return hist


def _compute_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    emb1 = emb1 / (np.linalg.norm(emb1) + 1e-6)
    emb2 = emb2 / (np.linalg.norm(emb2) + 1e-6)
    return float(np.dot(emb1, emb2))

# Pre-filter analysis runs 2 clips at once (export.py); cap each ffmpeg decode at
# 2 threads so the pair never takes more than 4 of the 16 logical CPUs.
ANALYSIS_THREADS = ("-threads", "2")

# Per-clip crop smoothing state — thread-local to prevent bleed across parallel exports
_crop_local = threading.local()

def _get_prev_crop_x() -> Optional[int]:
    """Get the previous crop X position for the current thread."""
    return getattr(_crop_local, 'prev_crop_x', None)

def _set_prev_crop_x(value: Optional[int]) -> None:
    """Set the previous crop X position for the current thread."""
    _crop_local.prev_crop_x = value

def _get_last_face_bbox() -> Optional[Tuple[int, int, int, int]]:
    """Get the last detected face bounding box for the current thread."""
    return getattr(_crop_local, 'last_face_bbox', None)

def _set_last_face_bbox(value: Optional[Tuple[int, int, int, int]]) -> None:
    """Set the last detected face bounding box for the current thread."""
    _crop_local.last_face_bbox = value

def reset_crop_state() -> None:
    """Call once at the start of each new clip to prevent crop history bleeding across clips."""
    _crop_local.prev_crop_x = None
    _crop_local.last_face_bbox = None

def _smooth_int(prev: Optional[int], current: int, alpha: float = 0.25) -> int:
    if prev is None:
        return current
    return int(prev * (1.0 - alpha) + current * alpha)

def _detect_face_at_timestamp(video_path: str, timestamp: float, frame_w: int, frame_h: int) -> Optional[Dict]:
    cmd = [
        "ffmpeg", "-y", "-nostdin", *ANALYSIS_THREADS, "-ss", f"{timestamp:.3f}",
        "-i", video_path,
        "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-vf", f"scale={frame_w}:{frame_h}",
        "pipe:1"
    ]
    res = _run_cmd(cmd, timeout=10)
    if not res or not res.stdout:
        return None
    frame = np.frombuffer(res.stdout, dtype=np.uint8)
    if frame.size != frame_w * frame_h * 3:
        return None
    frame_bgr = frame.reshape((frame_h, frame_w, 3))
    return detect_face_crop(frame_bgr, frame_w, frame_h)

def _apply_top_padding(
    face_top_y: int, face_height: int, face_width: int,
    frame_height: int, frame_width: int,
) -> Tuple[int, int, int]:
    """Return an even 9:16 crop with the face starting 30% from the top."""
    target_face_w = 270
    target_aspect = 9 / 16
    max_crop_w = min(frame_width, int(frame_height * target_aspect))
    if face_width > 0:
        face_w_clamped = max(face_width, 80)
        scale = target_face_w / face_w_clamped
        crop_w = int(1080 / scale)
    else:
        crop_w = int(face_height * 3.0 * target_aspect)

    min_crop_w = min(320, max_crop_w)
    crop_w = max(min_crop_w, min(crop_w, max_crop_w))
    crop_w = max(2, crop_w // 2 * 2)
    crop_h = min(frame_height, int(crop_w / target_aspect) // 2 * 2)
    crop_y = max(0, min(frame_height - crop_h, face_top_y - int(crop_h * 0.30)))

    return crop_y, crop_h, crop_w


def _face_crop(
    face: Tuple[int, int, int, int], confidence: float, frame_width: int, frame_height: int,
) -> Dict:
    """Smoothed 9:16 crop around a face box, with the face about 30% from the top."""
    x, y, w, h = face
    crop_y, crop_h, crop_w = _apply_top_padding(y, h, w, frame_height, frame_width)
    crop_x = max(0, min(x + w // 2 - crop_w // 2, frame_width - crop_w))
    crop_x = _smooth_int(_get_prev_crop_x(), crop_x, alpha=0.25)
    _set_prev_crop_x(crop_x)
    return {
        "x": int(crop_x), "y": int(crop_y),
        "width": int(crop_w), "height": int(crop_h),
        "face_w": int(w), "face_h": int(h),
        "face_x": int(x), "face_y": int(y),
        "confidence": confidence,
    }


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Overlap of two x/y/width/height boxes, 0 to 1."""
    overlap_w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    overlap_h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    overlap = overlap_w * overlap_h
    union = a[2] * a[3] + b[2] * b[3] - overlap
    return overlap / float(union) if union > 0 else 0.0


def _host_encodings() -> list:
    try:
        from utils.face_matcher import get_host_encodings
        return get_host_encodings()
    except Exception:
        return []


def _is_host_face(frame_bgr: np.ndarray, face: Tuple[int, int, int, int], host_encodings: list) -> bool:
    if not host_encodings:
        return False
    try:
        embedding = _extract_embedding(frame_bgr, face)
        if embedding is None:
            return False
        return max(_compute_similarity(embedding, host) for host in host_encodings) >= 0.35
    except Exception:
        return False


def _face_score(
    face: Tuple[int, int, int, int], is_host: bool, is_tracked: bool,
    frame_width: int, frame_height: int,
) -> Optional[float]:
    """How likely this face is the one to crop to; None when it can not be."""
    x, y, w, h = face
    score = float(w * h)
    if score < 2000:
        return None
    norm_x = (x + w / 2.0) / float(frame_width)
    norm_y = (y + h / 2.0) / float(frame_height)
    size_ratio = h / float(frame_height)

    # A small face in the upper middle is someone on the shared screen.
    if not is_host and norm_y < 0.55 and 0.25 < norm_x < 0.75 and h < frame_height * 0.12:
        return None
    if size_ratio > 0.28:
        score *= 0.001
    if 0.05 < size_ratio < 0.22:
        score *= 8.0
    if norm_y > 0.55:
        score *= 3.0
    if norm_x < 0.35 or norm_x > 0.65:
        score *= 3.0
    if is_host:
        score *= 20.0
    if is_tracked:
        score *= 5.0
    return score


def detect_face_crop(frame_bgr: np.ndarray, frame_width: int, frame_height: int) -> Optional[Dict]:
    """Crop for the host matched from reference photos, else for the best detected face."""
    # The facecam bounds let the matcher retry on that region if the full frame fails.
    layout_cfg = load_config().get("layout", {})
    facecam_bounds = layout_cfg.get("facecam") if layout_cfg.get("has_facecam") else None
    host_box = find_host_in_frame(frame_bgr, facecam_bounds=facecam_bounds)
    if host_box:
        face = (host_box["x"], host_box["y"], host_box["width"], host_box["height"])
        crop = _face_crop(face, host_box.get("confidence", 0.9), frame_width, frame_height)
        return {**crop, "is_dynamic_match": True}

    # Compatibility symbol now routes to SCRFD on DirectML GPU.
    from utils.face_detect import detect_faces_yunet
    faces = detect_faces_yunet(frame_bgr, score_threshold=0.5)
    if not faces:
        return None

    host_encodings = _host_encodings()
    last_bbox = _get_last_face_bbox()
    best_face, best_score = None, -1.0
    for x, y, w, h in faces:
        face = (x, y, w, h)
        is_tracked = bool(last_bbox) and _iou(face, last_bbox) > 0.5
        is_host = _is_host_face(frame_bgr, face, host_encodings)
        score = _face_score(face, is_host, is_tracked, frame_width, frame_height)
        if score is not None and score > best_score:
            best_face, best_score = face, score
    if best_face is None or best_score < 10:
        return None

    _set_last_face_bbox(best_face)
    return _face_crop(best_face, min(1.0, best_score / 5000.0), frame_width, frame_height)

def _run_cmd(cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log.warning("Command timeout: %s", " ".join(cmd))
    except Exception as e:
        log.warning("Command failed: %s", e)
    return None

def _frame_stats(frame: bytes) -> Dict:
    if not frame:
        return {"avg": 128.0, "var": 0.0}
    arr = np.frombuffer(frame, dtype=np.uint8).astype(np.float32)
    return {"avg": float(arr.mean()), "var": float(arr.var())}

def _sample_brightness_series(video_path: str, start: float, end: float, sample_count: int = 5) -> List[Dict]:
    duration = max(0.01, end - start)
    sample_count = max(1, min(sample_count, 10))
    frame_size = 160 * 90

    cmd = [
        "ffmpeg", "-y", "-nostdin", *ANALYSIS_THREADS,
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-i", video_path,
        "-vf", f"fps={sample_count}/{duration:.3f},scale=160:90,format=gray",
        "-frames:v", str(sample_count),
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    res = _run_cmd(cmd, timeout=20)
    if not res or res.returncode != 0 or not res.stdout:
        return []

    data = res.stdout
    frames = min(sample_count, len(data) // frame_size)
    return [_frame_stats(data[i * frame_size:(i + 1) * frame_size]) for i in range(frames)]

def detect_black_frames(samples: List[Dict]) -> Dict:
    threshold = load_config().get("quality", {}).get("black_threshold", 20)
    black = [s for s in samples if isinstance(s, dict) and s.get("avg", 255) < threshold and s.get("var", 9999) < 50]
    return {
        "has_black_frames": len(black) > 0,
        "black_ratio": len(black) / len(samples) if samples else 0,
        "is_mostly_black": len(black) / len(samples) > 0.6 if samples else False,
    }

def analyze_lighting(samples: List[Dict]) -> Dict:
    if not samples:
        return {"needs_correction": False}
    avgs = [s.get("avg", 128) for s in samples if isinstance(s, dict)]
    if not avgs:
        return {"needs_correction": False}
    avg = sum(avgs) / len(avgs)
    quality_cfg = load_config().get("quality", {})
    backlit_thresh = quality_cfg.get("backlit_brightness_threshold", 80)
    overexposed_thresh = quality_cfg.get("overexposed_brightness_threshold", 210)
    if avg < backlit_thresh:
        return {"needs_correction": True, "lighting_filter": "eq=gamma=1.3:contrast=1.1"}
    elif avg > overexposed_thresh:
        return {"needs_correction": True, "lighting_filter": "eq=gamma=0.8:contrast=0.9"}
    return {"needs_correction": False}

def _has_vertical_divider(frame_array: np.ndarray, width: int) -> bool:
    center = width // 2
    band_width = 3
    left_band = frame_array[:, max(0, center - band_width - 5):max(0, center - band_width)]
    right_band = frame_array[:, center + band_width:center + band_width + 5]
    center_band = frame_array[:, center - band_width:center + band_width]
    if left_band.size == 0 or right_band.size == 0 or center_band.size == 0:
        return False
    center_avg = float(center_band.mean())
    left_avg = float(left_band.mean())
    right_avg = float(right_band.mean())
    left_right_avg = (left_avg + right_avg) / 2
    has_bright_divider = center_avg > left_right_avg + 25  # white divider
    has_dark_divider = center_avg < left_right_avg - 25     # dark divider
    has_sharp_edge = abs(left_avg - right_avg) > 40
    return has_bright_divider or has_dark_divider or has_sharp_edge


def _detect_faces_per_half(frame_array: np.ndarray, width: int) -> dict:
    # frame_array is 320x180 grayscale from ffmpeg pipe
    # Convert to BGR 3-channel for DNN, resize to 300x300 for better detection
    gray_3ch = cv2.cvtColor(frame_array, cv2.COLOR_GRAY2BGR)
    left_half = gray_3ch[:, :width // 2]
    right_half = gray_3ch[:, width // 2:]
    from utils.face_detect import detect_faces
    left_faces = detect_faces(left_half, score_threshold=0.3)
    right_faces = detect_faces(right_half, score_threshold=0.3)
    return {"left": len(left_faces), "right": len(right_faces)}

def _is_screen_share_frame(frame_array: np.ndarray) -> bool:
    overall_var = float(frame_array.var())
    grad = np.abs(np.diff(frame_array.astype(np.int16), axis=1))
    edge_density = float(grad.mean())
    bright_pixels = np.sum(frame_array > 210)
    dark_pixels = np.sum(frame_array < 40)
    contrast_ratio = (bright_pixels + dark_pixels) / frame_array.size
    return bool(overall_var > 500 and edge_density > 6 and contrast_ratio > 0.18)


def _is_obstructive_lower_third(frame_array: np.ndarray) -> bool:
    """Detect the stream's opaque chat callout where a portrait crop cuts it in half."""
    guard = load_config().get("layout", {}).get("source_overlay_guard", {})
    if not guard.get("enabled", True) or frame_array.size == 0:
        return False
    height, width = frame_array.shape[:2]
    region = frame_array[
        int(height * 0.76):int(height * 0.97),
        int(width * 0.30):int(width * 0.52),
    ]
    if region.size == 0:
        return False
    dark_ratio = float(np.mean(region < 35))
    bright_ratio = float(np.mean(region > 180))
    return bool(
        dark_ratio >= float(guard.get("dark_ratio", 0.58))
        and bright_ratio >= float(guard.get("bright_text_ratio", 0.025))
    )

def _sample_layout_frames(video_path: str, start: float, end: float) -> List[np.ndarray]:
    """Up to 12 evenly spaced 320x180 gray frames."""
    duration = max(0.01, end - start)
    cmd = [
        "ffmpeg", "-y", "-nostdin", *ANALYSIS_THREADS,
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-i", video_path,
        "-vf", f"fps=12/{duration:.3f},scale=320:180,format=gray",
        "-frames:v", "12",
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"
    ]
    res = _run_cmd(cmd)
    if not res or not res.stdout:
        return []
    data, frame_size = res.stdout, 320 * 180
    return [
        np.frombuffer(data[i * frame_size:(i + 1) * frame_size], dtype=np.uint8).reshape(180, 320)
        for i in range(len(data) // frame_size)
    ]


def _is_black_panel(half: np.ndarray) -> bool:
    return float(half.mean()) < 25 and float(half.var()) < 100


def _layout_votes(frame: np.ndarray) -> List[str]:
    """Which layout signs one sampled frame shows."""
    faces = _detect_faces_per_half(frame, 320)
    signs = {
        "black_right": _is_black_panel(frame[:, 160:]),
        "black_left": _is_black_panel(frame[:, :160]),
        "divider": _has_vertical_divider(frame, 320),
        "dual_face": faces["left"] > 0 and faces["right"] > 0,
        "screen_share": _is_screen_share_frame(frame),
        "overlay": _is_obstructive_lower_third(frame),
    }
    return [name for name, seen in signs.items() if seen]


def detect_layout(video_path: str, start: float, end: float) -> Dict:
    """
    Layout decision table:
      solo                → crop + scale to 9:16 (you solo in frame)
      split + both cams   → vertical stack (guest has video)
      split + one black   → crop to active half only (guest cam off → DROP)
      screen share        → vertical stack (blurred bg + sharp content)
    """
    votes = Counter()
    for frame in _sample_layout_frames(video_path, start, end):
        votes.update(_layout_votes(frame))

    black_panel_side = None
    if votes["black_right"] + votes["black_left"] >= 2:
        black_panel_side = "right" if votes["black_right"] >= votes["black_left"] else "left"
    # True split-screen: divider present AND faces on both halves
    is_split_screen = votes["divider"] >= 2 and votes["dual_face"] >= 2
    # Screen share: high edge density but no split-screen
    is_screen_share = votes["screen_share"] >= 3 and not is_split_screen
    guard = load_config().get("layout", {}).get("source_overlay_guard", {})

    if is_screen_share:
        layout_type = "screen_share"
    elif is_split_screen:
        layout_type = "split_guest_off" if black_panel_side else "split_both_active"
    else:
        layout_type = "solo"

    log.debug(
        "Layout: %s | divider=%d dual_face=%d screen_share=%d black_panel=%s",
        layout_type, votes["divider"], votes["dual_face"], votes["screen_share"], black_panel_side,
    )

    return {
        "layout_type": layout_type,
        "prefer_solo": layout_type == "solo",
        "has_black_panel": black_panel_side is not None,
        "black_panel_side": black_panel_side,
        "guest_cam_off": layout_type == "split_guest_off",
        "guest_cam_on": layout_type == "split_both_active",
        "is_screen_share": is_screen_share,
        "obstructive_overlay": votes["overlay"] >= max(1, int(guard.get("min_votes", 2))),
        "obstructive_overlay_votes": votes["overlay"],
    }

def _get_video_dimensions(video_path: str) -> Dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json", video_path,
    ]
    res = _run_cmd(cmd)
    if not res or not res.stdout:
        return {"width": 1920, "height": 1080}
    try:
        data = json.loads(res.stdout)
        streams = data.get("streams", [])
        if not streams:
            return {"width": 1920, "height": 1080}
        s = streams[0]
        return {"width": int(s.get("width", 1920)), "height": int(s.get("height", 1080))}
    except Exception:
        return {"width": 1920, "height": 1080}

def detect_dead_air(video_path: str, start: float, end: float) -> Dict:
    duration = max(0.01, end - start)
    cmd = [
        "ffmpeg", "-y", "-nostdin", *ANALYSIS_THREADS, "-ss", str(start), "-t", str(duration),
        "-i", video_path,
        "-af", "silencedetect=noise=-35dB:d=1",
        "-f", "null", "-"
    ]
    res = _run_cmd(cmd, timeout=30)
    if not res:
        return {"has_dead_air": False}
    silence_count = res.stderr.decode(errors="replace").count("silence_start")
    return {"has_dead_air": silence_count > 0}

def select_face_crop(
    face_candidates: List[Dict],
    has_facecam: bool,
    facecam: Optional[Dict] = None,
    clip_id: str = "clip",
) -> Tuple[Optional[Dict], bool]:
    """Pick crop face from sampled candidates.

    Returns (face_crop, no_face).
    - no_face=True only when candidates is empty (no crop possible).
    - Facecam miss with other faces still returns a crop and no_face=False.
    Never raises on empty candidates.
    Priority: dynamic match → best in facecam bounds → largest area*conf → none.
    """
    facecam = facecam or {}

    def _best(cands: List[Dict]) -> Optional[Dict]:
        if not cands:
            return None
        return max(
            cands,
            key=lambda f: (f.get("face_w", 0) * f.get("face_h", 0)) * f.get("confidence", 0.0),
        )

    if not face_candidates:
        return None, True

    dynamic_matches = [f for f in face_candidates if f.get("is_dynamic_match")]
    if dynamic_matches:
        log.info("[%s] Found dynamic face match using reference photos", clip_id)
        return max(dynamic_matches, key=lambda f: f.get("confidence", 0.0)), False

    if has_facecam:
        log.info("[%s] No dynamic match; validating config facecam bounds", clip_id)
        fc_x, fc_y = facecam.get("x", 0), facecam.get("y", 0)
        fc_w, fc_h = facecam.get("width", 320), facecam.get("height", 180)
        in_bounds: List[Dict] = []
        for f in face_candidates:
            fx = f.get("face_x", f.get("x", 0))
            fy = f.get("face_y", f.get("y", 0))
            fw = f.get("face_w", f.get("width", 0))
            fh = f.get("face_h", f.get("height", 0))
            cx, cy = fx + fw / 2.0, fy + fh / 2.0
            if (fc_x - 50) <= cx <= (fc_x + fc_w + 50) and (fc_y - 50) <= cy <= (fc_y + fc_h + 50):
                in_bounds.append(f)
        if in_bounds:
            return _best(in_bounds), False
        log.warning(
            "[%s] No face in configured facecam bounds — falling back to best detected face",
            clip_id,
        )
        return _best(face_candidates), False

    return _best(face_candidates), False


def _sample_faces(video_path: str, start: float, end: float, info: Dict) -> List[Dict]:
    """Face crops found at 5 points of the clip."""
    margin = min(0.5, (end - start) * 0.1)
    faces = [
        _detect_face_at_timestamp(video_path, float(t), info["width"], info["height"])
        for t in np.linspace(start + margin, end - margin, num=5)
    ]
    return [face for face in faces if face]


def _speech_tempo(
    transcript_segments: Optional[List[Dict]], start: float, end: float, clip_id: str,
) -> Tuple[bool, float]:
    """(is the speech fast, share of the clip that is silent), estimated from the word count."""
    if not transcript_segments:
        return False, 0.0
    text = " ".join(s["text"] for s in transcript_segments if s["start"] < end and s["end"] > start)
    words = len(text.split())
    duration = end - start
    wpm = (words / (duration / 60)) if duration > 0 else 0
    is_fast_paced = wpm > 150
    # A word takes about 0.35s; the rest is silence.
    silence_ratio = max(0.0, (duration - words * 0.35) / duration) if duration > 0 else 0.0
    log.debug("[%s] Tempo: %.1f WPM (fast=%s), Silence: %.1f%%", clip_id, wpm, is_fast_paced, silence_ratio * 100)
    return is_fast_paced, silence_ratio


def _speed_factor(silence_ratio: float, is_fast_paced: bool) -> float:
    """Speed up silence most and fast speech slightly; the global factor multiplies later."""
    if silence_ratio > 0.5:
        return 1.35
    if silence_ratio > 0.3:
        return 1.25
    return 1.15 if is_fast_paced else 1.0


def _is_real_screen_share(layout: Dict, face_crop: Optional[Dict], frame_height: int, clip_id: str) -> bool:
    """Screen share wins over a face, unless the face is so large it is a misread facecam shot."""
    if not layout.get("is_screen_share", False):
        return False
    if not face_crop:
        return True
    face_dominance = face_crop.get("face_h", 0) / max(frame_height, 1)
    if face_dominance > 0.25:
        log.debug("[%s] Screen-share overridden: face dominance=%.2f", clip_id, face_dominance)
        return False
    log.debug("[%s] Screen-share kept (face dominance=%.2f < 0.25)", clip_id, face_dominance)
    return True


def _framing(
    layout: Dict, is_screen_share: bool, face_crop: Optional[Dict], mostly_black: bool, clip_id: str,
) -> Dict:
    """How to frame the clip, and whether to drop it."""
    framing = {
        "use_solo_frame": False,
        "use_vertical_stack": False,
        "should_drop": False,
        "hard_reject_reason": None,
    }
    if layout.get("guest_cam_on", False):
        framing["use_vertical_stack"] = True
        log.info("[%s] Guest cam ON → vertical stack", clip_id)
    elif layout.get("guest_cam_off", False):
        framing["should_drop"] = True
        log.info("[%s] Guest cam OFF (black panel) → DROP", clip_id)
    elif is_screen_share:
        # export.py reads is_screen_share and uses the blurred-background canvas.
        log.info("[%s] Screen share → 9:16 shorts canvas", clip_id)
    else:
        framing["use_solo_frame"] = face_crop is not None
        framing["should_drop"] = mostly_black or face_crop is None
        if framing["should_drop"]:
            log.info("[%s] Solo but no face detected → DROP", clip_id)

    if layout.get("obstructive_overlay", False):
        framing["should_drop"] = True
        framing["hard_reject_reason"] = "obstructive_source_overlay"
        log.info("[%s] Source lower-third obstructs portrait crop → DROP", clip_id)
    return framing


def analyze_clip(
    video_path: str,
    start: float,
    end: float,
    transcript_segments: Optional[List[Dict]] = None,
    clip_id: str = "clip"
) -> Dict:
    log.info("[%s] Analyzing clip...", clip_id)

    # Reset temporal crop smoothing — prevents history bleeding from previous clips
    reset_crop_state()

    samples = _sample_brightness_series(video_path, start, end)
    black = detect_black_frames(samples)
    lighting = analyze_lighting(samples)
    layout = detect_layout(video_path, start, end)
    silence = detect_dead_air(video_path, start, end)
    info = _get_video_dimensions(video_path)

    layout_cfg = load_config().get("layout", {})
    face_samples = _sample_faces(video_path, start, end, info)
    face_crop, no_face = select_face_crop(
        face_samples,
        has_facecam=layout_cfg.get("has_facecam", False),
        facecam=layout_cfg.get("facecam", {}),
        clip_id=clip_id,
    )
    if no_face:
        log.info("[%s] No faces detected in sample frames", clip_id)

    is_fast_paced, silence_ratio = _speech_tempo(transcript_segments, start, end, clip_id)

    is_screen_share = _is_real_screen_share(layout, face_crop, info["height"], clip_id)
    if layout.get("is_screen_share", False) and not is_screen_share:
        layout["prefer_solo"] = True
    framing = _framing(layout, is_screen_share, face_crop, black.get("is_mostly_black", False), clip_id)

    speed_factor = _speed_factor(silence_ratio, is_fast_paced)
    log.info("[%s] Variable speed: %.2fx (silence=%.1f%%, fast_paced=%s)",
            clip_id, speed_factor, silence_ratio * 100, is_fast_paced)

    strategy = {
        **framing,
        "has_black_panel": layout.get("has_black_panel", False),
        "black_panel_side": layout.get("black_panel_side"),
        "guest_cam_on": layout.get("guest_cam_on", False),
        "guest_cam_off": layout.get("guest_cam_off", False),
        "is_screen_share": is_screen_share,
        "active_crop": face_crop,
        "no_face": no_face,
        "speed_factor": speed_factor,
        "apply_lighting_fix": lighting["needs_correction"],
        "lighting_filter": lighting.get("lighting_filter", ""),
        "skip_silence": silence["has_dead_air"],
        "export_aspect_ratio": "9:16",
    }

    return {
        "black_frames": black,
        "source_dimensions": info,
        "face_samples": face_samples,
        "lighting": lighting,
        "layout": layout,
        "dead_air": silence,
        "export_strategy": strategy,
    }
