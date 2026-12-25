"""Which H.264 encoder this machine has, and the one way to run an ffmpeg render."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from threading import Lock
from typing import List, Tuple

from automation.render.media import validate_output
from utils.config import load_config
from utils.logger import get_logger

log = get_logger("export")

_BEST_ENCODER = None
_BEST_ENCODER_LOCK = Lock()


# Mapping: vendor → ordered list of preferred hardware encoders
VENDOR_ENCODER_ORDER = {
    "amd":    ["h264_amf", "h264_nvenc", "h264_qsv", "h264_vaapi", "h264_videotoolbox"],
    "nvidia": ["h264_nvenc", "h264_qsv", "h264_amf", "h264_vaapi", "h264_videotoolbox"],
    "intel":  ["h264_qsv", "h264_nvenc", "h264_amf", "h264_vaapi", "h264_videotoolbox"],
}


DEFAULT_ENCODER_ORDER = ["h264_nvenc", "h264_amf", "h264_videotoolbox", "h264_qsv", "h264_vaapi"]


def detect_gpu_vendor(wmic_output: str = None) -> str | None:
    """Detect GPU vendor from system info. Returns 'amd', 'nvidia', 'intel', or None."""
    if wmic_output is None:
        try:
            r = subprocess.run(
                ["powershell", "-Command",
                 "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
                capture_output=True, text=True, timeout=5,
            )
            wmic_output = r.stdout
        except Exception:
            return None
    lower = (wmic_output or "").lower()
    if "amd" in lower or "radeon" in lower:
        return "amd"
    if "nvidia" in lower or "geforce" in lower or "rtx" in lower or "gtx" in lower:
        return "nvidia"
    if "intel" in lower:
        return "intel"
    return None


def get_best_encoder() -> str:
    global _BEST_ENCODER
    with _BEST_ENCODER_LOCK:
        if _BEST_ENCODER:
            return _BEST_ENCODER

        vendor = detect_gpu_vendor()
        if vendor:
            log.info("GPU vendor detected: %s", vendor)
            candidates = [e for e in VENDOR_ENCODER_ORDER.get(vendor, DEFAULT_ENCODER_ORDER)]
        else:
            log.info("GPU vendor unknown — trying all hardware encoders")
            candidates = list(DEFAULT_ENCODER_ORDER)

        try:
            result = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True, timeout=15)
            available = result.stdout
            for enc in candidates:
                if enc in available:
                    log.info("Testing encoder: %s ...", enc)
                    if _smoke_test_encoder(enc):
                        log.info("Using encoder: %s", enc)
                        _BEST_ENCODER = enc
                        return enc
                    log.warning("%s failed smoke test, skipping", enc)
        except Exception as e:
            log.error("Encoder detection error: %s", e)
        log.info("Using software encoder: libx264")
        _BEST_ENCODER = "libx264"
        return _BEST_ENCODER


def _smoke_test_encoder(encoder: str) -> bool:
    temp_test = "temp/smoke_test.mp4"
    os.makedirs("temp", exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        "-f", "lavfi", "-i", "color=c=black:s=1280x720:d=0.5",
        "-vf", "format=yuv420p", "-c:v", encoder,
    ]
    if encoder == "h264_nvenc":
        cmd.extend(["-preset", "p4"])
    elif encoder == "h264_amf":
        cmd.extend(["-quality", "speed"])
    cmd.extend(["-t", "0.5", temp_test])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        success = res.returncode == 0 and Path(temp_test).exists()
        if not success:
            log.warning("Smoke test failed for %s: %s", encoder, res.stderr[-300:])
        if Path(temp_test).exists():
            Path(temp_test).unlink()
        return success
    except Exception as e:
        log.warning("Smoke test crashed for %s: %s", encoder, e)
        return False


def x264_preset() -> str:
    value = str(load_config().get("export", {}).get("encoder_preset", "medium")).strip().lower()
    allowed = {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"}
    return value if value in allowed else "medium"


def libx264_fallback_cmd(cmd: List[str]) -> List[str]:
    fallback = list(cmd)
    if "-c:v" in fallback:
        fallback[fallback.index("-c:v") + 1] = "libx264"
    remove_with_value = {"-preset", "-tune", "-rc", "-cq", "-spatial-aq", "-b_ref_mode"}
    cleaned = []
    skip_next = False
    for item in fallback:
        if skip_next:
            skip_next = False
            continue
        if item in remove_with_value:
            skip_next = True
            continue
        cleaned.append(item)
    insert_at = cleaned.index("-movflags") if "-movflags" in cleaned else max(0, len(cleaned) - 1)
    cleaned[insert_at:insert_at] = ["-preset", x264_preset(), "-crf", str(load_config()["export"].get("crf", 23))]
    return cleaned


def without_logo_cmd(cmd: List[str], logo_file: Path, filter_complex: str) -> List[str]:
    no_logo = list(cmd)
    logo_input = str(logo_file)
    for index in range(len(no_logo) - 1):
        if no_logo[index] == "-i" and no_logo[index + 1] == logo_input:
            del no_logo[index:index + 2]
            break
    if "-filter_complex" in no_logo:
        no_logo[no_logo.index("-filter_complex") + 1] = filter_complex
    return no_logo


def _ffmpeg_timeout() -> int:
    try:
        return int(load_config()["export"].get("ffmpeg_timeout_seconds", 900))
    except (TypeError, ValueError):
        return 900


def _compact_text(text: str, max_lines: int = 20) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines[-max_lines:])


def run_ffmpeg_with_retry(cmd: List[str], output_path: str, clip_id: str, attempts: int = 2, expected_duration: float = 0.0) -> Tuple[bool, str]:
    last_error = ""
    output = Path(output_path)
    timeout = _ffmpeg_timeout()
    for attempt in range(1, attempts + 1):
        if output.exists():
            try:
                output.unlink()
            except OSError:
                pass
        log.debug("[%s] FFmpeg: %s", clip_id, shlex.join(cmd))
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            last_error = f"FFmpeg timed out after {timeout}s"
            log.warning("[%s] attempt %d/%d: %s", clip_id, attempt, attempts, last_error)
            continue
        if res.returncode == 0 and validate_output(output_path, expected_duration):
            return True, ""
        last_error = _compact_text(res.stderr) or f"FFmpeg exited {res.returncode}"
        log.warning("[%s] attempt %d/%d failed: %s", clip_id, attempt, attempts, last_error)
    return False, last_error
