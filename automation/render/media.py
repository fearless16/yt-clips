"""What a media file contains, whether a render is valid, and its audio filters."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

from automation.render.strategy import normalize_speed
from utils.config import load_config
from utils.logger import get_logger

log = get_logger("export")

MIN_OUTPUT_BYTES = 5_000


def _parse_fps(rate: str) -> float:
    if not rate:
        return 30.0
    try:
        if "/" in rate:
            num, den = rate.split("/", 1)
            fps = float(num) / float(den)
        else:
            fps = float(rate)
    except (TypeError, ValueError, ZeroDivisionError):
        return 30.0
    return fps if fps > 0 else 30.0


def get_video_info(path: str) -> Dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "json", path
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        data = json.loads(result.stdout)
        stream = data.get("streams", [{}])[0]
        fps = _parse_fps(stream.get("r_frame_rate", "30/1"))
        return {"width": int(stream.get("width") or 1920), "height": int(stream.get("height") or 1080), "fps": fps}
    except Exception as e:
        log.error("Failed to get video info: %s", e)
        return {"width": 1920, "height": 1080, "fps": 30.0}


def has_audio_stream(path: str) -> bool:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0",
           "-show_entries", "stream=codec_type", "-of", "json", path]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        data = json.loads(result.stdout)
        return bool(data.get("streams"))
    except Exception:
        return False


def is_readable_media_input(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        return True
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=codec_type", "-of", "json", str(path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        data = json.loads(result.stdout)
        return bool(data.get("streams"))
    except Exception:
        return False


def check_free_space(output_path: str, clip_duration: float) -> bool:
    output_dir = Path(output_path).parent
    usage = shutil.disk_usage(output_dir if output_dir.exists() else Path("."))
    bitrate = str(load_config()["export"].get("video_bitrate", "8M")).strip().upper()
    multiplier = 1_000_000 if bitrate.endswith("M") else 1_000
    try:
        bits_per_second = float(bitrate[:-1]) * multiplier if bitrate[-1] in {"M", "K"} else float(bitrate)
    except (ValueError, IndexError):
        bits_per_second = 8_000_000
    estimated_bytes = max(MIN_OUTPUT_BYTES, int((bits_per_second / 8) * max(clip_duration, 1) * 2.5))
    if usage.free < estimated_bytes:
        log.error("Not enough disk space: free=%.1f MB need≈%.1f MB",
                  usage.free / 1_048_576, estimated_bytes / 1_048_576)
        return False
    return True


def validate_output(path: str, expected_duration: float = 0.0) -> bool:
    cfg = load_config()
    output = Path(path)
    min_bytes = int(cfg["export"].get("min_output_bytes", MIN_OUTPUT_BYTES))
    if not output.exists():
        log.error("Output file missing: %s", output)
        return False
    if output.stat().st_size < min_bytes:
        log.error("Output too small: %s (%d bytes)", output, output.stat().st_size)
        return False
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(output)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        data = json.loads(result.stdout)
        duration = float(data.get("format", {}).get("duration") or 0)
        if duration <= 0:
            log.error("Output has invalid duration: %s", output)
            return False
            
        if expected_duration > 0 and abs(duration - expected_duration) > 3.0:
            log.error("Output duration %.1fs deviates too much from expected %.1fs: %s", duration, expected_duration, output)
            return False

        min_duration = float(cfg.get("highlight", {}).get("min_duration", 3.0))
        if duration < min_duration:
            log.error("Output is too short (%.1fs) to be a valid Short: %s", duration, output)
            return False
            
    except Exception as e:
        log.error("Output validation failed for %s: %s", output, e)
        return False
    return True


def validate_av_sync(video_path: str, clip_id: str, tolerance: float = 0.1) -> bool:
    """Check encoded stream timing; this cannot certify content/lip synchronization."""
    from automation.delivery_qc import av_timing_issues
    try:
        cmd = ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,duration",
               "-of", "json", video_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=True)
        issues = av_timing_issues(json.loads(result.stdout)["streams"], start_tolerance=tolerance)
        if issues:
            log.warning("[%s] Encoded A/V timing held: %s", clip_id, "; ".join(issues))
        return not issues
    except Exception as e:
        log.warning("[%s] Encoded A/V timing unavailable; holding export: %s", clip_id, e)
        return False


def build_audio_filter(
    speed: float,
    trim_start: float = 0.0,
    trim_duration: Optional[float] = None,
    output_duration: Optional[float] = None,
) -> str:
    speed = normalize_speed(speed)
    filters = []
    if trim_duration is not None:
        filters.append(f"atrim=start={trim_start:.6f}:duration={trim_duration:.6f}")
        filters.append("asetpts=PTS-STARTPTS")
    filters.append("aresample=44100")
    tempo = speed
    while tempo < 0.5:
        filters.append("atempo=0.500000")
        tempo *= 2.0
    while tempo > 2.0:
        filters.append("atempo=2.000000")
        tempo /= 2.0
    filters.append(f"atempo={tempo:.6f}")
    filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    chain = ",".join(filters)
    if output_duration is not None:
        chain = _add_audio_fades(chain, output_duration)
    return chain


def get_fade_durations(output_duration: float) -> Tuple[float, float]:
    transitions = load_config()["export"].get("transitions", {})
    try:
        fade_in = float(transitions.get("fade_in_duration", 0.0))
    except (TypeError, ValueError):
        fade_in = 0.0
    try:
        fade_out = float(transitions.get("fade_out_duration", 0.0))
    except (TypeError, ValueError):
        fade_out = 0.0
    max_each = max(0.0, output_duration / 3.0)
    return max(0.0, min(fade_in, max_each)), max(0.0, min(fade_out, max_each))


def _add_audio_fades(filter_chain: str, output_duration: float) -> str:
    transitions = load_config()["export"].get("transitions", {})
    try:
        fade_in = float(transitions.get("audio_fade_in", 0.0))
    except (TypeError, ValueError):
        fade_in = 0.0
    try:
        fade_out = float(transitions.get("audio_fade_out", 0.0))
    except (TypeError, ValueError):
        fade_out = 0.0
    fade_in = max(0.0, min(fade_in, output_duration / 3.0))
    fade_out = max(0.0, min(fade_out, output_duration / 3.0))
    if fade_in > 0:
        filter_chain += f",afade=t=in:st=0:d={fade_in:.6f}"
    if fade_out > 0:
        filter_chain += f",afade=t=out:st={max(0.0, output_duration - fade_out):.6f}:d={fade_out:.6f}"
    return filter_chain
