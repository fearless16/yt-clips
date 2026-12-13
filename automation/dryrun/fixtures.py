"""Synthetic data and files the dry run serves instead of real media and answers."""

import base64
import io
import json
import logging
import struct
from pathlib import Path

log = logging.getLogger("dry_run")

SEGMENTS = [
    {"start": 0.0, "end": 5.0, "text": "Kohli waits for the slower ball."},
    {"start": 5.0, "end": 25.0, "text": "Today coaly is batting brilliantly. Kohli waits for the slower ball and hits a six over the boundary. That batting patience wins the over."},
    {"start": 30.0, "end": 55.0, "text": "Kohli hits a massive six. The bowler misses the yorker and Kohli clears the boundary to finish the cricket match with that six."},
    {"start": 60.0, "end": 85.0, "text": "bumra bowls a perfect yorker. Bumrah changes the bowling angle and takes the wicket because the batter cannot reach the ball."},
    {"start": 120.0, "end": 145.0, "text": "India take a catch in the deep. That wicket ends the batting partnership and India can defend the target with accurate bowling."},
    {"start": 175.0, "end": 180.0, "text": "And that's the end of the over."},
]

TRANSCRIPT = {
    "segments": SEGMENTS,
    "source": "api",
}

SEO_JSON = json.dumps({
    "cover_text": "KOHLI KA CHHAKKA",
    "title": "🔴 Kohli ne maara CHHAKKA! 💥 | RCB vs CSK IPL 2026 | Live Score #Shorts",
    "description": (
        "📝 Virat Kohli smashes a massive six over long-on! The crowd at Chinnaswamy "
        "goes absolutely wild as Kohli deposits Jadeja into the stands!\n\n"
        "🔥 Current Match Situation:\n"
        "RCB is chasing 185 and Kohli is on fire! After a slow start, "
        "the King has shifted gears with back-to-back boundaries. RCB at 95/2 "
        "after 12 overs, needing 90 from 48 balls.\n\n"
        "👉 If you love cricket, please SUBSCRIBE! We are growing together.\n\n"
        "🏟️ Match Info:\n"
        "Series: Indian Premier League 2026 (Match 42)\n"
        "Teams: Royal Challengers Bengaluru (RCB) vs Chennai Super Kings (CSK)\n"
        "Venue: M. Chinnaswamy Stadium, Bengaluru\n"
        "Toss: CSK won the toss and elected to bat.\n\n"
        "🏏 Key Players Today:\n"
        "RCB: Virat Kohli, Rajat Patidar (c), Jacob Bethell, Krunal Pandya\n"
        "CSK: Ruturaj Gaikwad (c), Ravindra Jadeja, Matheesha Pathirana\n\n"
        "⚠️ Disclaimer: This is a watch-along and scorecard video. No live match "
        "footage or audio from official broadcasters. All logos belong to respective owners.\n\n"
        "🏷️ Tags: kohli six, rcb vs csk live, ipl 2026 live, aaj ka match, "
        "virat kohli batting, cricket live match today\n\n"
        "#️⃣ #RCBvsCSK #ViratKohli #IPL2026 #RCB #CSK #LiveCricket #Shorts"
    ),
    "hashtags": [
        "#Shorts", "#ViratKohli", "#RCB", "#CSK", "#IPL2026",
        "#RCBvsCSK", "#LiveCricket", "#CricketLive", "#IPL",
        "#Kohli", "#Cricket", "#T20", "#LiveScore", "#RCBvCSK", "#KohliSix"
    ],
    "search_terms": [
        "kohli six", "rcb vs csk live score", "ipl 2026 match 42",
        "virat kohli batting today", "rcb vs csk highlights",
        "aaj ka match", "live cricket match", "aaj ka match live",
        "ipl live kaise dekhe", "cricket live match today online",
        "लाइव क्रिकेट स्कोर", "kohli six chinnaswamy",
        "rcb vs csk ipl 2026", "live ipl match", "cricket live",
        "ipl 2026 live", "kohli batting rcb", "csk vs rcb scorecard",
        "ipl live stream", "how to watch ipl live",
        "cricket live commentary hindi", "rcb chase",
        "kohli jadeja six", "ipl live score today", "rcb winning"
    ],
})

FFPROBE_OUTPUT = json.dumps({
    "streams": [{"width": 1080, "height": 1920, "codec_type": "video"}],
    "format": {"duration": "180.0"},
})

PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def jpeg(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    """A real JPEG, so cover analysis and upload checks run on decodable pixels."""
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def silent_wav(num_samples: int = 16000) -> bytes:
    """Return a minimal valid 16-bit mono 16kHz WAV file."""
    data_size = num_samples * 2  # 16-bit = 2 bytes per sample
    sample_rate = 16000
    fmt_data = struct.pack('<HHIIHH', 1, 1, sample_rate, sample_rate * 2, 2, 16)
    buf = bytearray()
    buf += b'RIFF'
    buf += struct.pack('<I', 36 + data_size)
    buf += b'WAVE'
    buf += b'fmt '
    buf += struct.pack('<I', 16)
    buf += fmt_data
    buf += b'data'
    buf += struct.pack('<I', data_size)
    buf += b'\x00' * data_size
    return bytes(buf)


def create_fake_video(path: str, size_mb: int = 10):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_bytes(b"X" * (size_mb * 1024 * 1024))
        log.debug("  [FAKE] Created %s (%d MB)", path, size_mb)


def write_transcript_fixture(
    paths: dict, video_path: str, skip_transcribe: bool
) -> Path | None:
    """Create a temporary transcript only when a dry-run skips transcription."""
    if not skip_transcribe:
        return None
    transcript_dir = Path(paths.get("transcripts", "transcripts"))
    transcript_path = transcript_dir / f"{Path(video_path).stem}.json"
    if transcript_path.exists():
        return None
    transcript_dir.mkdir(parents=True, exist_ok=True)
    transcript_path.write_text(
        json.dumps(TRANSCRIPT, ensure_ascii=False), encoding="utf-8"
    )
    return transcript_path


def ffmpeg_output(cmd, root: Path) -> Path | None:
    """Accept only an explicit final output, never a searched-for input file."""
    if not isinstance(cmd, (list, tuple)) or len(cmd) < 2:
        raise ValueError("Dry-run FFmpeg requires an argument list")
    final = str(cmd[-1])
    if final in ("-", "NUL", "/dev/null") or final.startswith("pipe:"):
        return None
    output = Path(final).resolve()
    inputs = {
        Path(str(cmd[i + 1])).resolve()
        for i, value in enumerate(cmd[:-1]) if value == "-i"
    }
    if output in inputs:
        raise ValueError("Dry-run refuses to overwrite an FFmpeg input")
    if output.suffix.lower() not in {".mp4", ".wav", ".nut", ".jpg", ".png", ".pcm"}:
        return None
    if not output.is_relative_to(root.resolve()):
        raise ValueError("Dry-run FFmpeg output escaped its sandbox")
    return output
