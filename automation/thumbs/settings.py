"""Tunable design numbers for the thumbs-v1 engine (opinion-derived: keep them config values)."""

from __future__ import annotations

from typing import Mapping

CANVAS = {"9:16": (1080, 1920)}

DEFAULTS: dict = {
    "frames": 16,                 # fixed-grid candidates per clip (CRAFT OCR ~1.5-3 s/frame on CPU)
    "max_upscale": 1.3,           # plan B1; cover_design.py used 2.0 (the blur)
    "variants": 3,
    "templates": None,            # list of template names in order of preference; None = by content type
    "min_variant_gap_s": 1.5,
    "rank_tie_margin": 0.02,      # ranker scores this close are a tie; the better host frame installs
    "host_threshold": 0.35,       # same cut-off utils/face_matcher.find_host_in_frame uses
    "host_penalty": 2.0,          # frame-score demotion when the face does not match the host
    "sharp_weight": 0.8,
    "safe_bottom_9x16": 1580,     # cover_design.TEXT_BOTTOM: feed title/buttons cover the rest
    "layout_weight": 0.5,         # frame-score demotion per unit of window cost (hair cut, off-centre, small...)
    "head_height": 870,           # planner's hair-to-chin height in canvas px; each template sets its own (`head` in its spec)
    "max_head_height": 1000,      # a taller head leaves no room for the title: that frame is not used
    "max_shift": 120,             # canvas px the face may sit left/right of the middle so the jacket reaches both sides
    "title_font_min": 84,         # ~21 px at feed size; lets long names (SURYAVANSHI) fit
    "mask_neighbours": 2,         # frames either side whose overlay text also masks a frame (callouts fade in/out)
    "overlay_side_margin": 0.034, # share of the source width kept clear beside overlay text (panel chrome, faint text)
    "source_bottom_margin": 0.17, # share of the source height never shown: this stream parks a translucent chat callout/controls there (its panel is wider than its text, so OCR boxes miss it)
    "jpeg_quality": 92,
    "jpeg_max_bytes": 2_000_000,
    "legibility_ocr": True,       # EasyOCR (cpu) at feed size, recorded as ocr_similarity
    "feed_size": (270, 480),
}


def resolve(overrides: Mapping | None = None) -> dict:
    """DEFAULTS < config.yaml thumbnail.thumbs < explicit overrides."""
    merged = dict(DEFAULTS)
    from utils.config import load_config
    merged.update((load_config().get("thumbnail", {}) or {}).get("thumbs", {}) or {})
    merged.update(overrides or {})
    return merged
