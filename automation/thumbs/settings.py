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
    # The frame comes from the whole stream (owner 2026-12-25), not only from the clip. 0 frames = clip only.
    "stream_frames": 240,         # faces looked at (0.03-0.06 s each to decode); the scan is kept for the next clip
    "stream_candidates": 24,      # of those, the best ones go through the slow overlay check
    "stream_free_heads": 6,       # another 24 (3 times at most) while fewer heads than this are free of panels
    "stream_gap_s": 10,           # two candidates are at least this far apart
    "stream_reuse_gap_s": 30,     # and this far from the cover frame of another clip of the same stream
    "stream_face": {"look_down": .15, "blink": .35, "jaw_open": .15, "yaw": .3},   # good face: at most this
    "stream_lens": .08,           # iris this high = eyes to the lens; such faces go first (chat 0.03-0.07, lens 0.08-0.11)
    "stream_hair_room": .8,       # face heights free above the landmarks; faces with room for the hair go first
    "stream_lid": .23,            # and at least this open an eye (height / width; median of two streams 0.28-0.29)
    "face_blocked": .08,          # hand or popup share of the face; measured: free 0.05-0.07, popup 0.10, hand 0.23
    # Looser limits, only for a clip that gets no cover with the ones above. Measured 2026-12-25 on 24 spots of 6
    # streams: 3 spots without a frame -> 1.
    "loose_max_upscale": 1.5,
    "loose_max_shift": 200,
    # Light and warmth of the host's skin in the owner's own photos (median Lab of 16 photos: L 64, b 22). The streams
    # give L 38-54, b 9-16: that was the "black" face. The cover is brought to these values, never past them.
    "skin_light": 64,
    "skin_warm": 21,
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
