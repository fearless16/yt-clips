"""The ffmpeg filter graph of a portrait clip: crop, look, captions and logo."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

from automation.render.media import get_fade_durations
from automation.render.strategy import sanitize_lighting_filter, sanitize_strategy
from utils.config import load_config
from utils.logger import get_logger

log = get_logger("export")


def _build_caption_overlay_filter(
    caption: Dict,
    output_duration: Optional[float],
) -> str:
    """Build an optional per-clip caption overlay with a smooth end fade."""
    if not isinstance(caption, dict) or not caption.get("enabled", False):
        return ""
    text = str(caption.get("text", "")).strip()
    if not text or not output_duration or output_duration <= 0:
        return ""

    safe_text = text.replace("\\", r"\\").replace("'", r"\'").replace(":", r"\:")
    duration = max(0.0, min(float(caption.get("duration", output_duration)), output_duration))
    fade_out = max(0.0, min(float(caption.get("fade_out", 0.5)), duration))
    fade_start = max(0.0, duration - fade_out)
    alpha_expr = "1"
    if fade_out > 0:
        alpha_expr = (
            f"if(lt(t,{fade_start:.6f}),1,"
            f"if(lt(t,{duration:.6f}),"
            f"({duration:.6f}-t)/{fade_out:.6f},0))"
        )

    try:
        from_bottom = min(0.9, max(0.0, float(caption.get("from_bottom", 0.4))))
    except (TypeError, ValueError):
        from_bottom = 0.4
    y_expr = f"h-text_h-h*{from_bottom:.6f}"
    font_size = max(1, int(caption.get("font_size", 80)))
    stroke_width = max(0, int(caption.get("stroke_width", 3)))
    font_file = str(caption.get("font_file", "") or "")
    fontfile_opt = ""
    if font_file:
        safe_font = font_file.replace("\\", "/").replace(":", r"\:")
        fontfile_opt = f":fontfile='{safe_font}'"

    return (
        f"drawtext=text='{safe_text}'"
        f":fontsize={font_size}"
        f":fontcolor={caption.get('font_color', 'white')}"
        f":borderw={stroke_width}"
        f":bordercolor={caption.get('stroke_color', 'black')}"
        f":x=(w-text_w)/2:y={y_expr}"
        f"{fontfile_opt}"
        f":alpha='{alpha_expr}'"
        f":enable='between(t,0,{duration:.6f})'"
    )


def _plan_solo_crop(active_crop: Dict, target_w: int, target_h: int) -> Tuple[int, int, int, int]:
    """Fit an even output-aspect crop inside the analyzed face region."""
    region_x = int(active_crop["x"])
    region_y = int(active_crop["y"])
    region_w = int(active_crop["width"])
    region_h = int(active_crop["height"])
    target_aspect = target_w / target_h

    crop_w = min(region_w, int(region_h * target_aspect))
    crop_w = max(2, crop_w // 2 * 2)
    crop_h = min(region_h, int(crop_w / target_aspect))
    crop_h = max(2, crop_h // 2 * 2)

    face_w = int(active_crop.get("face_w", 0))
    face_h = int(active_crop.get("face_h", 0))
    if face_w >= 24 and face_h >= 24:
        face_center_x = int(active_crop["face_x"]) + face_w / 2.0
        crop_x = int(face_center_x - crop_w / 2.0)
        crop_y = int(active_crop["face_y"]) - int(crop_h * 0.30)
    else:
        crop_x = region_x + (region_w - crop_w) // 2
        crop_y = region_y + (region_h - crop_h) // 2

    crop_x = max(region_x, min(crop_x, region_x + region_w - crop_w))
    crop_y = max(region_y, min(crop_y, region_y + region_h - crop_h))
    return crop_x, crop_y, crop_w, crop_h


def _enhance_filter() -> str:
    """Light denoise and sharpen, bounded so a bad config value cannot wreck the picture."""
    export_cfg = load_config().get("export", {})

    def bounded(key, default, high):
        try:
            return max(0.0, min(high, float(export_cfg.get(key, default))))
        except (TypeError, ValueError):
            return default

    denoise = ":".join(f"{value:g}" for value in (
        bounded("denoise_luma_spatial", 0.8, 2.0),
        bounded("denoise_chroma_spatial", 0.6, 2.0),
        bounded("denoise_luma_temporal", 1.2, 3.0),
        bounded("denoise_chroma_temporal", 0.9, 3.0),
    ))
    return f"hqdn3d={denoise},unsharp=3:3:{bounded('sharpen_amount', 0.25, 0.5):g}:3:3:0.0"


def _cover(width: int, height: int) -> str:
    """Fill the canvas and cut what hangs over."""
    return (f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}")


def _centre_crop(width: int, height: int) -> str:
    return f"crop='trunc(ih*9/16)':ih,{_cover(width, height)}"


def _portrait_layout(portrait: Dict, width: int, height: int) -> str:
    """Full-width sharp portrait, never a small inset. Only the otherwise missing
    bottom canvas uses blurred pixels from the source shirt area."""
    cx, cy, cw, ch = portrait["crop"]
    ph, top = portrait["picture_height"], portrait["picture_top"]
    strip_h = max(2, ch//8//2*2)
    return (
        f"crop={cw}:{ch}:{cx}:{cy},split=3[portrait_sharp][portrait_lower][portrait_upper];"
        f"[portrait_lower]crop=iw:{strip_h}:0:ih-{strip_h},"
        f"scale={width}:{height},gblur=sigma=48[portrait_lower_canvas];"
        f"[portrait_upper]crop=iw:16:0:0,scale={width}:{top},gblur=sigma=8[portrait_top_edge];"
        "[portrait_lower_canvas][portrait_top_edge]overlay=0:0[portrait_canvas];"
        f"[portrait_sharp]scale={width}:{ph}:flags=lanczos[portrait_picture];"
        f"[portrait_canvas][portrait_picture]overlay=0:{top}"
    )


def _guest_cam_layout(width: int, height: int) -> str:
    """Guest has video: left half on top, right half below."""
    half_h = height // 2
    fit = (f"scale={width}:{half_h}:flags=lanczos:force_original_aspect_ratio=decrease,"
           f"pad={width}:{half_h}:(ow-iw)/2:(oh-ih)/2")
    return (
        "split=2[left_raw][right_raw];"
        f"[left_raw]crop=iw/2:ih:0:0,{fit}[top];"
        f"[right_raw]crop=iw/2:ih:iw/2:0,{fit}[bot];"
        "[top][bot]vstack=inputs=2"
    )


def _screen_share_layout(width: int, height: int) -> str:
    """Keep the full 16:9 source visible. A blurred cover-fill background avoids black
    bars without cropping off scorecards or charts."""
    return (
        "split=2[screen_bg][screen_fg];"
        f"[screen_bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},gblur=sigma=25[screen_blur];"
        f"[screen_fg]scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=decrease[screen_fit];"
        "[screen_blur][screen_fit]overlay=(W-w)/2:(H-h)/2"
    )


def _face_crop_layout(active_crop: Dict, width: int, height: int, keep_caption_band: bool) -> str:
    """Crop around the detected face; centre crop when the region is unusable."""
    try:
        if keep_caption_band:
            x, y, w, h = (int(active_crop[key]) for key in ("x", "y", "width", "height"))
            return f"crop={w}:{h}:{x}:{y}"
        x, y, w, h = _plan_solo_crop(active_crop, width, height)
        return f"crop={w}:{h}:{x}:{y},scale={width}:{height}:flags=lanczos"
    except (TypeError, ValueError):
        return _centre_crop(width, height)


def _layout(strategy: Dict, portrait: Optional[Dict], width: int, height: int, keep_caption_band: bool) -> str:
    """Pick the crop for what is on screen. "" means: use the picture as it is."""
    active_crop = strategy.get("active_crop")
    if portrait:
        return _portrait_layout(portrait, width, height)
    if strategy.get("guest_cam_on", False):
        log.debug("GUEST CAM ON → vertical stack (both panels)")
        return _guest_cam_layout(width, height)
    if strategy.get("is_screen_share", False):
        log.debug("SCREEN SHARE → 9:16 shorts canvas (blurred bg + fit foreground)")
        return _screen_share_layout(width, height)
    if strategy.get("guest_cam_off", False):
        # Normally dropped upstream; the safe fallback keeps the side that is not black.
        side = strategy.get("black_panel_side")
        log.debug("GUEST CAM OFF fallback → crop active side (%s)", side)
        return f"crop=iw/2:ih:{'0' if side == 'right' else 'iw/2'}:0,{_cover(width, height)}"
    if strategy.get("use_solo_frame", False) and active_crop:
        log.debug("SOLO + face crop → precise 9:16 crop")
        return _face_crop_layout(active_crop, width, height, keep_caption_band)
    if keep_caption_band:
        # Unknown speaker geometry is not permission to crop away the subject.
        # Fit the available source; owner review can request a better region.
        return ""
    log.debug("SOLO center crop → 9:16")
    return _centre_crop(width, height)


def _badge_blurs(regions: list) -> str:
    """Explicit camera-local blur of a small baked source badge. This is not face
    synthesis/removal, and is never inferred or applied to other clips."""
    graph = ""
    for index, region in enumerate(regions):
        x, y, w, h = (region[k] for k in ("x", "y", "width", "height"))
        graph += (
            f",split=2[badge_base{index}][badge_src{index}];"
            f"[badge_src{index}]crop={w}:{h}:{x}:{y},gblur=sigma=20[badge_blur{index}];"
            f"[badge_base{index}][badge_blur{index}]overlay={x}:{y}"
        )
    return graph


def _caption_band(width: int, height: int) -> str:
    """Place the picture above the caption capsule on a blurred copy of itself.

    Both layers split the SAME trimmed source after camera-region cropping, so their
    timestamps are identical; never pad a blurred canvas later. The subject is genuinely
    smaller, not a narrower crop enlarged back to the old face scale. The panel bottom
    sits 40px above the visible capsule (32px inside its transparent transport PNG)."""
    picture_bottom = caption_card_y() + 32 - 40
    picture_h = min(int(height * 0.52), picture_bottom - int(height * 0.04)) // 2 * 2
    top = (picture_bottom - picture_h) // 2 * 2
    picture_w = int(width * 0.90) // 2 * 2
    return (
        ",split=2[portrait_bg][portrait_fg];"
        f"[portrait_bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},gblur=sigma=64,eq=brightness=-0.12:saturation=0.65,"
        "colorbalance=bs=0.06:bm=0.02[portrait_blur];"
        f"[portrait_fg]scale={picture_w}:{picture_h}:flags=lanczos:"
        "force_original_aspect_ratio=decrease:force_divisible_by=2[portrait_fit];"
        f"[portrait_blur][portrait_fit]overlay=(W-w)/2:{top}"
    )


def _target_fps() -> float:
    try:
        return float(load_config()["export"].get("fps", 60))
    except (TypeError, ValueError):
        return 60.0


def _fades(output_duration: Optional[float]) -> str:
    if not output_duration:
        return ""
    fade_in, fade_out = get_fade_durations(output_duration)
    graph = f",fade=t=in:st=0:d={fade_in:.6f}" if fade_in > 0 else ""
    if fade_out > 0:
        graph += f",fade=t=out:st={max(0.0, output_duration - fade_out):.6f}:d={fade_out:.6f}"
    return graph


def _finish_graph(graph: str, use_logo: Optional[bool]) -> str:
    """Name the input and output, and put the round channel logo bottom-left."""
    if use_logo is None:
        use_logo = Path(load_config()["thumbnail"].get("template_path", "channel_logo.png")).exists()
    scale_format = "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1,format=yuv420p"
    if use_logo:
        # 30px from the left, 280px from the bottom: above YouTube's own buttons.
        return (
            f"[v_src]{graph}[v_tmp];"
            f"[1:v]scale=200:-1,format=rgba,"
            f"geq=lum='p(X,Y)':a='if(lt(pow(X-W/2,2)+pow(Y-H/2,2),pow(W/2,2)),255,0)'[logo];"
            f"[v_tmp][logo]overlay=30:H-h-280,{scale_format}[v_out]"
        )
    if ";" in graph:
        return f"[v_src]{graph}[v_tmp];[v_tmp]{scale_format}[v_out]"
    return f"[v_src]{graph},{scale_format}[v_out]"


def build_enhance_stack(
    analysis: Dict,
    source_fps: float = 30.0,
    use_logo: Optional[bool] = None,
    output_duration: Optional[float] = None,
) -> str:
    """Build the filtergraph `[v_src]…[v_out]` from the frame analysis.

    Order: clean up → layout → lighting → frame rate → caption band → fades →
    text overlay → logo. YouTube classifies Shorts by shape and duration, so every
    layout stays on the configured vertical canvas.
    """
    cfg = load_config()
    export_cfg = cfg.get("export", {})
    strategy = sanitize_strategy(analysis.get("export_strategy", {}))
    width, height = int(cfg["export"]["width"]), int(cfg["export"]["height"])
    keep_caption_band = export_cfg.get("reserve_caption_band", False)

    portrait = None
    from automation.compositions import PORTRAIT_COMPOSITION
    if analysis.get("composition", export_cfg.get("composition")) == PORTRAIT_COMPOSITION:
        from automation.portrait_layout import plan_portrait
        portrait = plan_portrait(analysis, width, height)

    layout = _layout(strategy, portrait, width, height, keep_caption_band)
    if portrait:
        analysis["portrait_layout"] = portrait
    graph = ",".join(filter(None, (_enhance_filter(), layout)))

    if strategy.get("apply_lighting_fix"):
        lighting = sanitize_lighting_filter(strategy.get("lighting_filter", ""))
        graph += f",{lighting}" if lighting else ""

    target_fps = _target_fps()
    if target_fps > source_fps + 5:
        graph += f",framerate=fps={target_fps:.6f}"

    full_canvas = portrait or strategy.get("is_screen_share", False) or strategy.get("guest_cam_on", False)
    if keep_caption_band and not full_canvas:
        graph += _badge_blurs(strategy.get("source_overlay_blurs", [])) + _caption_band(width, height)

    graph += _fades(output_duration)
    caption = _build_caption_overlay_filter(analysis.get("caption_overlay", {}), output_duration)
    graph += f",{caption}" if caption else ""
    return _finish_graph(graph, use_logo)


def caption_options(analysis: dict) -> tuple[dict, bool, bool]:
    """Use the same per-highlight caption contract in preparation and rendering."""
    cfg = load_config()
    options = cfg.get("export", {}).get("captions", {})
    from automation.centre_export import caption_style as centre_style
    from automation.compositions import COMPOSITIONS
    layout = COMPOSITIONS.get(analysis.get("composition", cfg.get("export", {}).get("composition")))
    if layout and layout.renderer:
        style = layout.caption_style or centre_style(cfg.get("export", {}))
        return {**options, "enabled": True, "require_word_timing": True, "style": style}, True, True
    enabled = options.get("enabled", False)
    overlay = analysis.get("caption_overlay")
    if isinstance(overlay, dict):
        enabled = overlay.get("enabled", enabled)
    return options, bool(enabled), bool(enabled and options.get("require_word_timing", False))


def caption_card_y() -> int:
    cfg = load_config()
    if cfg["export"].get("captions", {}).get("style") == "portrait-glass-v1":
        from automation.portrait_layout import caption_geometry
        return caption_geometry(int(cfg["export"]["width"]), int(cfg["export"]["height"]))["transport_y"]
    height = int(cfg["export"]["height"])
    from_bottom = float(cfg["export"].get("captions", {}).get("from_bottom", 0.20))
    if not math.isfinite(from_bottom) or not 0.18 <= from_bottom <= 0.4:
        raise ValueError("Caption bottom exclusion must be between 18% and 40%")
    return int(height * (1 - from_bottom) - 320)
