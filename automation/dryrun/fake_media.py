"""Stand-ins for ffmpeg, ffprobe, yt-dlp, Pillow's decoder and the cover renderer."""

import io
import json
import logging
import re
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

from automation.dryrun.fixtures import (FFPROBE_OUTPUT, PNG_1X1, create_fake_video, ffmpeg_output,
                                        jpeg, silent_wav)

log = logging.getLogger("dry_run")

SOURCE_SECONDS = 180.0
_LOUDNESS = ('{"input_i":"-16.0","input_tp":"-1.5","input_lra":"1.0",'
             '"input_thresh":"-26.0","target_offset":"0.0"}')
_ENCODERS = ("Encoders:\n V..... libx264              "
             "H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (codec h264)\n")


class FakeMedia:
    """Answers media subprocesses and remembers the duration of every file it "rendered"."""

    def __init__(self, video_path: str):
        from PIL import Image
        self._real_image_open = Image.open
        self.video_path = video_path
        # Real local cover bytes let the uploader's image preflight and CDN pixel
        # check run; real 16:9 frame grabs let cover analysis run.
        self.cover = jpeg((1080, 1920), (25, 35, 55))
        self._frame = jpeg((1920, 1080), (60, 90, 70))
        self._last_duration = 10.0
        self._durations: dict[str, float] = {}
        self.audio_ranges: dict[str, tuple[float, float]] = {}

    # ── subprocess ─────────────────────────────────────────────────────────

    def run(self, cmd, *_args, **kwargs):
        line = _command_line(cmd)
        low = line.lower()
        text_mode = kwargs.get("text", kwargs.get("universal_newlines", False))

        def done(stdout="", stderr=""):
            return subprocess.CompletedProcess(cmd, 0, stdout if text_mode else stdout.encode(),
                                               stderr if text_mode else stderr.encode())

        if "ffprobe" in low:
            log.debug("  [FAKE ffprobe] %s", line[:100])
            return done(self._probe(cmd, low))
        if "ffmpeg" in low:
            log.debug("  [FAKE ffmpeg] %s", line[:120])
            return self._ffmpeg(cmd, line, done)
        if "yt" in low and "dlp" in low:
            log.debug("  [FAKE yt-dlp] %s", line[:100])
            create_fake_video(self.video_path)
            if "dump" in low:
                return done(json.dumps({"id": "4ylLhtICj1I", "title": "Cricket Highlights",
                                        "duration": 180, "ext": "mp4", "width": 1920, "height": 1080}))
            return done()
        if "aria2c" in low:             # download.py checks for its version
            return done("aria2c 1.36.0")
        if "nvidia-smi" in low or "apt-get" in low or "apt " in low:
            return done()
        # A missing boundary stub must fail, not run pip/scripts/network for real.
        raise RuntimeError(f"Dry-run has no safe subprocess stub for: {line[:120]}")

    def _probe(self, cmd, low: str) -> str:
        """ffprobe JSON holding the fields this call asked for."""
        target = str(Path(str(cmd[-1])).resolve()) if isinstance(cmd, (list, tuple)) else ""
        is_source = target == str(Path(self.video_path).resolve()) or Path(target).name == "fixture.mp4"
        width, height = (1920, 1080) if is_source else (1080, 1920)
        duration = str(self._durations.get(target, SOURCE_SECONDS))
        if "-show_streams" in low:
            answer = {"streams": [
                {"codec_type": "video", "width": width, "height": height, "start_time": "0.0", "duration": duration},
                {"codec_type": "audio", "start_time": "0.0", "duration": duration}],
                "format": {"duration": duration}}
        elif "stream=duration" in low:
            answer = {"streams": [{"duration": duration}]}
        elif "format=duration" in low and "show_entries" in low:
            answer = {"format": {"duration": duration}}
        elif "r_frame_rate" in low:
            answer = {"streams": [{"width": width, "height": height, "r_frame_rate": "30/1"}]}
        elif "stream=width,height" in low and "codec_type" not in low:
            answer = {"streams": [{"width": width, "height": height}]}
        elif "stream=codec_type,start_time,duration" in low:
            answer = {"streams": [{"codec_type": kind, "start_time": "0.0", "duration": duration}
                                  for kind in ("video", "audio")]}
        elif "codec_type" in low:
            answer = {"streams": [{"codec_type": "audio"}]}
        else:
            return FFPROBE_OUTPUT
        return json.dumps(answer)

    def _ffmpeg(self, cmd, line: str, done):
        low = line.lower()
        if "blackdetect=" in low:
            # External decoder boundary only: the real no-frame guard,
            # interval subtraction and selector still run. Synthetic
            # non-dark frames are not visual approval of actual media.
            return done(stderr="frame= 5400 time=00:03:00.00\n")
        if "print_format=json" in low:
            return done(stderr=_LOUDNESS)
        if "-encoders" in low:
            return done(_ENCODERS)
        if "rawvideo" in low and "bgr24" in low and "-vf" in cmd:
            size = re.search(r"scale=(\d+):(\d+)", cmd[cmd.index("-vf") + 1])
            if size:
                # Decode/model boundary fixture; real face crop selection,
                # motion-envelope planning and final filter routing still run.
                width, height = map(int, size.groups())
                return subprocess.CompletedProcess(cmd, 0, bytes([96]) * (width * height * 3), b"")
        duration = self._requested_duration(cmd)
        output = ffmpeg_output(cmd, Path.cwd())
        if output:
            self._write_output(cmd, line, output, duration)
        return done()

    def _requested_duration(self, cmd) -> float:
        """The command's last readable ``-t``, else the one of the command before it."""
        for flag, value in zip(cmd, cmd[1:]):
            if flag == "-t":
                try:
                    self._last_duration = float(value)
                except ValueError:
                    pass
        return self._last_duration

    def _write_output(self, cmd, line: str, output: Path, duration: float) -> None:
        trimmed = re.search(r"(?<!a)trim=start=[0-9.]+:duration=([0-9.]+)", line)
        speed = re.search(r"setpts=\(PTS-STARTPTS\)/([0-9.]+)", line)
        if trimmed:
            duration = float(trimmed.group(1))
        if speed:
            duration /= float(speed.group(1))
        self._durations[str(output)] = duration
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix == ".wav":
            start = float(cmd[cmd.index("-ss") + 1]) if "-ss" in cmd else 0
            self.audio_ranges[str(output)] = (start, start + duration)
            output.write_bytes(silent_wav(16000))
        elif output.suffix == ".jpg":
            output.write_bytes(self._frame)
        else:
            output.write_bytes(b"F" * 1024 * 500)

    def popen(self, cmd, *_args, **_kwargs):
        line = _command_line(cmd)
        log.debug("  [FAKE Popen] %s", line[:100])
        if "yt-dlp" in line.lower():
            create_fake_video(self.video_path)
        return _FinishedProcess(cmd)

    # ── Pillow ─────────────────────────────────────────────────────────────

    def open_image(self, *args, **kwargs):
        """Decode real JPEG/PNG bytes; anything else is a blank 1080x1920 stand-in."""
        if args and isinstance(args[0], io.BytesIO):
            return self._real_image_open(*args, **kwargs)
        if args and isinstance(args[0], (str, Path)):
            candidate = Path(args[0])
            if candidate.is_file():
                with candidate.open("rb") as handle:
                    header = handle.read(8)
                if header.startswith(b"\xff\xd8") or header == b"\x89PNG\r\n\x1a\n":
                    return self._real_image_open(*args, **kwargs)
        img = MagicMock(width=1080, height=1920, mode="RGB", size=(1080, 1920))
        for method in (img.convert, img.resize, img.crop, img.__enter__):
            method.return_value = img
        img.save.side_effect = self._save_image
        return img

    def _save_image(self, path, **_options):
        target = Path(path).resolve()
        if not target.is_relative_to(Path.cwd()):
            raise ValueError("Fake image output escaped sandbox")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.cover if target.suffix.lower() in (".jpg", ".jpeg") else b"fake-image")


class _FinishedProcess:
    """A Popen that already ended without output."""

    def __init__(self, cmd):
        self.args = cmd
        self.returncode = 0
        self.stdout = io.StringIO("")
        self.stderr = io.StringIO("")

    def communicate(self, input=None, timeout=None):
        return ("", "")

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def _command_line(cmd) -> str:
    return " ".join(str(part) for part in cmd) if isinstance(cmd, list) else str(cmd)


def render_html(html, *, size, out_png, **_):
    Path(out_png).write_bytes(b"fake-html-render")
    return {"sha256": "0" * 64, "size": list(size), "chromium_version": "dry-run",
            "measure": {"box": [0, 0, 1, 1], "font_size": 1, "lines": 1}}


def build_covers(clip, *, variants=3, fmt="9:16", output_jpg=None, evidence_path=None, **_kw):
    """Same files and result shape as automation.thumbs.engine.build_covers, minus ffmpeg/Chromium."""
    from automation.thumbs.engine import CoverBatchResult
    clip = Path(clip)
    thumb = Path(output_jpg) if output_jpg else clip.with_name(f"{clip.stem}_thumb.jpg")
    cover_json = Path(evidence_path) if evidence_path else clip.with_name(f"{clip.stem}_cover.json")
    rank_json = clip.with_name(f"{clip.stem}_cover_rank.json")
    covers_dir = clip.with_name(f"{clip.stem}_covers")
    covers_dir.mkdir(exist_ok=True)
    rows = []
    for index in range(1, max(1, int(variants)) + 1):
        vid = f"v{index:02d}"
        png = covers_dir / f"{vid}.png"
        png.write_bytes(PNG_1X1)
        rows.append({"variant_id": vid, "template": "burst", "frame_t": float(index), "png": str(png),
                     "sha256": "0" * 64, "metrics": {}, "layout": "cutout", "hard": {}})
    ranking = {"order": [r["variant_id"] for r in rows], "method": "dry-run", "weights_version": None,
               "scores": {}}
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(jpeg((1080, 1920), (25, 35, 55)))       # a real cover: without one the uploader holds the clip
    rank_json.write_text(json.dumps({
        "schema_version": 1, "engine": "thumbs-v1", "format": fmt, "variants": rows, "ranking": ranking,
        "installed": "v01", "review_status": "NOT CHECKED"}), encoding="utf-8")
    cover_json.write_text(json.dumps({
        "engine": "thumbs-v1", "variant": "v01", "review_status": "NOT CHECKED",
        "rank_file": rank_json.name}), encoding="utf-8")
    return CoverBatchResult(rows, ranking, "v01", thumb, cover_json, rank_json, covers_dir)
