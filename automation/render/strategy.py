"""Clean the analysis export strategy: speed, lighting and layout values ffmpeg can trust."""

from __future__ import annotations

from typing import Dict


SAFE_LIGHTING_FILTERS = ("eq=", "curves=", "hue=")


def normalize_speed(speed: float) -> float:
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        speed = 1.0
    if speed <= 0:
        speed = 1.0
    return max(0.25, min(speed, 4.0))


def sanitize_lighting_filter(value) -> str:
    if not isinstance(value, str):
        return ""
    candidate = value.strip()
    if not candidate or ";" in candidate or "[" in candidate or "]" in candidate or "\n" in candidate:
        return ""
    if not candidate.startswith(SAFE_LIGHTING_FILTERS):
        return ""
    return candidate


def merge_highlight_speed(strategy: dict, info: dict) -> dict:
    """Merge a highlight-level speed_factor into the export strategy.

    The duration-compression speed (from the clip YAML, computed so interesting
    content fits within the target seconds) is combined with the frame-analysis
    speed. The stronger of the two wins, since both aim to shorten output.
    """
    if not isinstance(strategy, dict):
        strategy = {}
    if not isinstance(info, dict):
        return strategy
    yaml_speed = normalize_speed(info.get("speed_factor", 1.0))
    if yaml_speed <= 1.0:
        return strategy
    current = normalize_speed(strategy.get("speed_factor", 1.0))
    strategy["speed_factor"] = max(current, yaml_speed)
    return strategy


def sanitize_strategy(raw_strategy) -> Dict:
    if not isinstance(raw_strategy, dict):
        raw_strategy = {}

    active_crop = raw_strategy.get("active_crop")
    if isinstance(active_crop, dict):
        try:
            cw = max(2, int(active_crop.get("width", 0)))
            ch = max(2, int(active_crop.get("height", 0)))
            if cw < 200 or ch < 356:
                active_crop = None
            else:
                active_crop = {
                    "x": max(0, int(active_crop.get("x", 0))),
                    "y": max(0, int(active_crop.get("y", 0))),
                    "width": cw,
                    "height": ch,
                }
                try:
                    face = {
                        "face_x": max(0, int(raw_strategy["active_crop"]["face_x"])),
                        "face_y": max(0, int(raw_strategy["active_crop"]["face_y"])),
                        "face_w": max(0, int(raw_strategy["active_crop"]["face_w"])),
                        "face_h": max(0, int(raw_strategy["active_crop"]["face_h"])),
                    }
                    if face["face_w"] >= 24 and face["face_h"] >= 24:
                        active_crop.update(face)
                except (KeyError, TypeError, ValueError, OverflowError):
                    pass
        except (TypeError, ValueError, OverflowError):
            active_crop = None
    else:
        active_crop = None

    overlay_blurs = raw_strategy.get("source_overlay_blurs", [])
    if not isinstance(overlay_blurs, list) or len(overlay_blurs) > 4:
        raise ValueError("Invalid source overlay blur list")
    clean_blurs = []
    for region in overlay_blurs:
        try:
            if not active_crop:
                raise ValueError()
            values = [region[k] for k in ("x", "y", "width", "height")]
            if any(type(v) is not int for v in values):
                raise ValueError()
            x, y, w, h = values
            if (min(x, y) < 0 or min(w, h) < 2 or x + w > active_crop["width"]
                    or y + h > active_crop["height"]
                    or w * h > .1 * active_crop["width"] * active_crop["height"]):
                raise ValueError()
            clean_blurs.append(dict(zip(("x", "y", "width", "height"), values)))
        except (KeyError, TypeError, ValueError):
            raise ValueError("Invalid source overlay blur bounds; explicit small camera-local regions required") from None

    return {
        "use_solo_frame": bool(raw_strategy.get("use_solo_frame", False)),
        "use_vertical_stack": bool(raw_strategy.get("use_vertical_stack", False)),
        "has_black_panel": bool(raw_strategy.get("has_black_panel", False)),
        "black_panel_side": raw_strategy.get("black_panel_side"),
        "guest_cam_on": bool(raw_strategy.get("guest_cam_on", False)),
        "guest_cam_off": bool(raw_strategy.get("guest_cam_off", False)),
        "is_screen_share": bool(raw_strategy.get("is_screen_share", False)),
        "active_crop": active_crop,
        "source_overlay_blurs": clean_blurs,
        "speed_factor": normalize_speed(raw_strategy.get("speed_factor", 1.0)),
        "apply_lighting_fix": bool(raw_strategy.get("apply_lighting_fix", False)),
        "lighting_filter": sanitize_lighting_filter(raw_strategy.get("lighting_filter", "")),
        "skip_silence": bool(raw_strategy.get("skip_silence", False)),
        "active_segments": raw_strategy.get("active_segments", []) if isinstance(raw_strategy.get("active_segments"), list) else [],
        "should_drop": bool(raw_strategy.get("should_drop", False)),
        "hard_reject_reason": str(raw_strategy.get("hard_reject_reason", "") or ""),
    }
