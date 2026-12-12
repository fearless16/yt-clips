"""Centred 16:9 Short: the original stream frame, whole, in the middle of the
1080x1920 canvas. No gameplay panel, no third-party footage, no publisher credit.

The frame is aspect-fitted (never cropped) into a 1080x608 band centred on the
canvas. Above and below it sits a blurred, dimmed copy of the same frame, or
black (`export.centre.background`), tinted by the caption palette. Captions sit under
the frame and above the Shorts title/UI: the marker line by default (`marker-royal-v1`,
`automation/marker_caption.py`); `export.centre.caption_style` picks another palette, the
older word-by-word pop (`centre-pop-v1`) or the still stadium ink (`stadium-reference-v1`).
All caption cards play as one timed image track (a concat list), so a Short with
hundreds of word states is still one ffmpeg input and one overlay. Audio normalisation,
delivery QC and the finishing pass (pause cuts + edit plan) are the same as the
gameplay path; effects use this frame for both stickers and stock cutaways.

The gameplay compositions stay in the code: set `export.composition` back to
`cricket-gameplay-stadium-v1` to use them again.
"""

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from automation.artifacts import atomic_json
from automation.cricket_gameplay import CENTRE_COMPOSITION as COMPOSITION
from automation.marker_caption import STYLES as MARKER_STYLES, palette
CANVAS = [1080, 1920]
FRAME = [0, 656, 1080, 608]          # 16:9 band, vertically centred: (1920-608)/2 = 656
CAPTION_STYLE = "marker-royal-v1"                     # default
CAPTION_STYLES = (*MARKER_STYLES, "centre-pop-v1", "stadium-reference-v1")
PLAIN_TINT = ("0x0E1420", "0x080B12", 0.70)           # canvas colour for captions without a palette
POP_MAX_WORDS = 3                                     # pop captions read best short
CAPTION_TRANSPORT_Y = 1232            # 224px text plane at 1280-1504: under the frame, above the Shorts UI
BACKGROUNDS = ("blur", "black")
X264_THREADS = 4                    # pinned: 3 export workers x 4 threads, and x264 output depends on it (D5)
# Effects-layer geometry: stock cutaways cover the frame; the emoji sits centred on its lower
# edge, above the caption line; the progress bar is off (one moving thing is enough).
PANELS = {"host": FRAME, "cutaway": FRAME, "inset": 0, "sticker": (540, 1228), "progress_bar": False,
          "page": (1290, 1530)}                         # caption strip left open in a full-screen newspaper page
SIDECAR = "_layout.json"


def background(options):
    value = (options.get("centre") or {}).get("background", "blur")
    if value not in BACKGROUNDS:
        raise ValueError(f"export.centre.background must be one of {BACKGROUNDS}, got {value!r}")
    return value


def caption_style(options):
    value = (options.get("centre") or {}).get("caption_style", CAPTION_STYLE)
    if value not in CAPTION_STYLES:
        raise ValueError(f"export.centre.caption_style must be one of {CAPTION_STYLES}, got {value!r}")
    return value


def caption_track(cards, duration):
    """Write an ffconcat list that shows each card for its window and nothing between."""
    from PIL import Image
    folder = Path(cards[0].path).resolve().parent
    blank = folder / "caption_blank.png"
    if not blank.exists():
        Image.new("RGBA", (1080, 320), (0, 0, 0, 0)).save(blank)

    def quoted(path):
        return Path(path).resolve().as_posix().replace("'", "'\\''")

    def entry(path, seconds):
        return f"file '{quoted(path)}'\nduration {seconds:.6f}\n"

    text, clock = "ffconcat version 1.0\n", 0.0
    for card in sorted(cards, key=lambda c: c.start):
        if card.start > clock + 1e-6:
            text += entry(blank, card.start - clock)
        text += entry(card.path, card.end - max(card.start, clock))
        clock = card.end
    text += entry(blank, max(duration - clock, 0.04))
    text += f"file '{quoted(blank)}'\n"      # the demuxer honours the last duration only when repeated
    track = folder / "captions.ffconcat"
    track.write_text(text, encoding="utf-8")
    return track


def preflight():
    """Local render dependencies, checked before download/ASR spend."""
    from automation.stadium_layout import preflight_runtime, stadium_font
    stadium_font()          # caption ink font
    preflight_runtime()     # ffmpeg, ffprobe, caption browser


def build_command(source, start, end, output, analysis, cards, options):
    from automation.gameplay_export import _duration, source_audio_filter
    duration = end - start
    if not math.isfinite(start + end) or start < 0 or duration <= 0:
        raise ValueError("Invalid retained source range")
    if end > _duration(source) + .001:
        raise ValueError("Source range exceeds actual media duration")
    dims = analysis["source_dimensions"]
    if int(dims["width"]) <= 0 or int(dims["height"]) <= 0:
        raise ValueError("Invalid source dimensions")
    fps = int(options.get("fps", 30))
    if not 1 <= fps <= 60:
        raise ValueError("FPS must be 1-60")
    mode = background(options)
    x, y, w, h = FRAME
    head = f"[0:v]trim=duration={duration:.6f},setpts=PTS-STARTPTS,fps={fps}"
    # Whole source frame, aspect fitted: nothing cropped, nothing synthesized.
    fit = f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
    if mode == "blur":
        # Only the light of the stream is left, under the palette's colour: no shapes, so nothing
        # behind the captions competes with them. Tinted before the blur, which melts the two
        # halves into one gradient. Blurred at 1/8 size: same look, a fraction of the cost.
        style = caption_style(options)
        top, bottom, cover = palette(style)["tint"] if style in MARKER_STYLES else PLAIN_TINT
        graph = (f"{head},split=2[src][soft];"
                 "[soft]scale=135:240:force_original_aspect_ratio=increase,crop=135:240,"
                 f"drawbox=0:0:135:120:c={top}@{cover}:t=fill,drawbox=0:120:135:120:c={bottom}@{cover}:t=fill,"
                 "gblur=sigma=34,scale=1080:1920:flags=bicubic,setsar=1[bg];"
                 f"[src]{fit}[frame]")
    else:
        graph = (f"color=c=black:s=1080x1920:r={fps}:d={duration:.6f}[bg];"
                 f"{head},{fit}[frame]")
    # Centre whatever size the fit produced, so a non-16:9 source stays centred too.
    graph += f";[bg][frame]overlay=(W-w)/2:{y}+({h}-h)/2:shortest=1[base]"
    cmd = ["ffmpeg", "-nostdin", "-n", "-v", "error", "-xerror", "-ss", f"{start:.6f}",
           "-t", f"{duration:.6f}", "-i", str(source)]
    ordered = sorted(cards, key=lambda c: c.start)
    for card, following in zip(ordered, ordered[1:] + [None]):
        if not 0 <= card.start < card.end <= duration + .02:
            raise ValueError("Caption outside retained source range")
        if following is not None and following.start < card.end - .001:
            raise ValueError("Caption cards overlap")
    last = "base"
    if cards:
        cmd += ["-f", "concat", "-safe", "0", "-i", str(caption_track(cards, duration))]
        graph += (f";[1:v]format=rgba,setsar=1[cap];[base][cap]overlay=0:{CAPTION_TRANSPORT_Y}:"
                  "eof_action=pass[captioned]")
        last = "captioned"
    graph += f";[{last}]format=yuv420p[vout]"
    audio_filter, audio_evidence = source_audio_filter(source, start, duration)
    cmd += ["-filter_complex", graph, "-map", "[vout]", "-map", "0:a:0", "-af", audio_filter,
            "-c:v", "libx264", "-threads", str(X264_THREADS),
            "-preset", str(options.get("encoder_preset", "medium")),
            "-crf", str(options.get("crf", 18)), "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration:.6f}", "-movflags", "+faststart",
            "-map_metadata", "-1", "-map_chapters", "-1",
            "-metadata", "artist=Cricket With Prajjwal", str(output)]
    return cmd, {"composition": COMPOSITION, "canvas": CANVAS, "frame": FRAME,
                 "background": mode, "caption_style": caption_style(options),
                 "caption_cards": len(cards),
                 "caption_transport_y": CAPTION_TRANSPORT_Y,
                 "source_dimensions": [int(dims["width"]), int(dims["height"])],
                 "fit": "whole source frame, aspect fitted and centred; no gameplay, no crop",
                 "audio": "source input 0 only; no fades; natural speed",
                 "audio_normalization": audio_evidence}


def render_centre_clip(source, start, end, output, analysis, transcript, config):
    from automation.caption_engine import prepare_clip_captions
    from automation.cricket_gameplay import sha256
    from automation.delivery_qc import check_delivery
    from automation.speech_alignment import alignment_issues
    options = config.get("export", {})
    if (int(options.get("width", 1080)), int(options.get("height", 1920))) != tuple(CANVAS):
        raise ValueError("Centred 16:9 layout requires a 1080x1920 canvas")
    if not transcript or alignment_issues(transcript, start, end):
        raise ValueError("Centred layout requires intact source-word alignment")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Preserve existing export: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(config.get("paths", {}).get("temp", "temp"))
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="centre_", dir=temporary_root) as directory:
        scratch = Path(directory)
        captions = options.get("captions", {})
        style = caption_style(options)
        max_words = captions.get("max_words_per_cue", 4)
        if style == "centre-pop-v1":
            max_words = min(max_words, POP_MAX_WORDS)
        cards = prepare_clip_captions(transcript, start, end, scratch,
            max_words_per_cue=max_words, require_word_timing=True,
            hinglish_model=captions.get("model"),
            allow_documented_successor=captions.get("allow_documented_successor", False),
            caption_style=style)
        if not cards:
            raise ValueError("Centred layout requires nonempty source-word captions")
        cmd, evidence = build_command(source, start, end, str(output), analysis, cards, options)
        subprocess.run(cmd, check=True, capture_output=True,
                       timeout=float(options.get("ffmpeg_timeout_seconds", 900)))
        for name, suffix in (("caption_design.json", "_caption_design.json"),
                             ("caption_processing.json", "_captions.json")):
            if (scratch / name).exists():
                shutil.copy2(scratch / name, output.with_name(output.stem + suffix))
    sidecar = output.with_name(output.stem + SIDECAR)
    evidence["media_sha256"] = sha256(output)
    atomic_json(sidecar, evidence)
    qc = check_delivery(output, expected_duration=end - start)
    if qc.get("status") != "PASS":
        raise ValueError("Encoded delivery QC failed; preserve draft and QC for diagnosis")
    timeline = [{"source_start": start, "source_end": end, "speed": 1.0,
                 "output_start": 0.0, "output_end": end - start}]
    if (options.get("finish") or {}).get("enabled", False):
        from automation.post_edit import finish_clip
        timeline, finish = finish_clip(output, timeline, config, panels=PANELS)
        atomic_json(output.with_name(output.stem + "_finish.json"), finish)
        evidence["finish"] = {k: finish.get(k) for k in ("status", "removed_seconds", "error")}
        if finish.get("status") == "finished":
            check_delivery(output, expected_duration=timeline[-1]["output_end"])
    evidence["media_sha256"] = sha256(output)
    atomic_json(sidecar, evidence)
    analysis["centre_layout"] = evidence
    analysis["edit_timeline"] = timeline
    return str(output)
