"""Render a long-form plan into one 1920x1080 video with chapters.

Per segment: cut from the source at 1080p 30 fps (lanczos downscale keeps 4K
detail crisp), two-pass loudness-normalized voice (-16 LUFS, the Shorts
target), then measured-silent pauses shrink to a short breath
(clean_cuts.plan). Segments are joined without another encode and carry
MP4 chapters plus a description chapter list. No music, no added audio.
"""

import json
import os
import subprocess
from pathlib import Path

from automation import clean_cuts
from automation import post_edit as pe
from automation.gameplay_export import source_audio_filter

VIDEO = ("scale=1920:1080:flags=lanczos:force_original_aspect_ratio=decrease,"
         "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,fps=30,format=yuv420p")


FRAME = (0, 0, 1920, 1080)


def _stamp(seconds):
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


def _meta(text):
    """FFMETADATA value: one line, with its special characters escaped."""
    text = " ".join(str(text or "").split())
    return "".join("\\" + c if c in "=;#\\" else c for c in text)


def youtube_chapters(chapters, shortest=10.0):
    """Description chapter lines. YouTube needs the first at 0:00 and each at
    least 10 s, so a short chapter is folded into the one before it (the first
    into the one after it)."""
    merged = []
    for chapter in chapters:
        if merged and (chapter["end"] - chapter["start"] < shortest
                       or merged[-1]["end"] - merged[-1]["start"] < shortest):
            if merged[-1]["end"] - merged[-1]["start"] < shortest:
                merged[-1] = {**chapter, "start": merged[-1]["start"]}  # short first one: keep the later title
            else:
                merged[-1] = {**merged[-1], "end": chapter["end"]}
            continue
        merged.append(dict(chapter))
    if merged:
        merged[0]["start"] = 0.0
    return [f"{_stamp(c['start'])} {' '.join(str(c['title']).split())}" for c in merged]


def render_segment(source, segment, output, scratch, *, max_pause=0.5, pad=0.15, crf=18, preset="medium"):
    duration = segment["end"] - segment["start"]
    audio_filter, audio = source_audio_filter(source, segment["start"], duration)
    raw = Path(scratch) / (Path(output).stem + "_raw.mp4")  # near-lossless intermediate
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{segment['start']:.3f}",
                    "-t", f"{duration:.3f}", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0",
                    "-vf", VIDEO, "-af", audio_filter, "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "12", "-c:a", "aac", "-b:a", "256k", "-t", f"{duration:.3f}", str(raw)],
                   check=True, capture_output=True, timeout=3600)
    length = pe._duration(raw)
    silences = pe.detect_silences(raw, pe.silence_threshold(raw))
    keeps, joins, cut_plan = clean_cuts.plan(silences, length, clean_cuts.panel_frames(raw),
                                             max_pause=max_pause, pad=pad)
    look = {}
    if not all(join["clean"] for join in joins):
        look = clean_cuts.shots(raw, FRAME, keeps, joins)
    subprocess.run(pe.cut_command(raw, output, keeps, crf=crf, preset=preset, **look),
                   check=True, capture_output=True, timeout=3600)
    raw.unlink(missing_ok=True)
    return {"source_range": [segment["start"], segment["end"]], "keeps": keeps, "cut_plan": cut_plan,
            "joins": {"total": len(joins), "shot_changes": sum(not j["clean"] for j in joins)},
            "removed_seconds": round(length - sum(b - a for a, b in keeps), 2),
            "duration": round(pe._duration(output), 3), "audio": audio}   # input measurement AND the verified output loudness


def render_plan(source, plan, out_dir, *, preset="medium"):
    """Writes <out_dir>/longform.mp4, chapters.txt, render.json. Returns the evidence."""
    out_dir = Path(out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts, cursor, chapters = [], 0.0, []
    for index, segment in enumerate(plan["segments"]):
        part = parts_dir / f"part{index:02d}.mp4"
        info = render_segment(source, segment, part, parts_dir, preset=preset)
        chapters.append({"title": segment["chapter"], "start": round(cursor, 3),
                         "end": round(cursor + info["duration"], 3)})
        cursor += info["duration"]
        parts.append({**info, "file": part.name, "chapter": segment["chapter"]})
    (parts_dir / "list.txt").write_text("".join(f"file '{p['file']}'\n" for p in parts), encoding="utf-8")
    meta = [";FFMETADATA1", f"title={_meta(plan.get('title', ''))}"]
    for chapter in chapters:
        meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(chapter['start'] * 1000)}",
                 f"END={int(chapter['end'] * 1000)}", f"title={_meta(chapter['title'])}"]
    (parts_dir / "chapters.ffmeta").write_text("\n".join(meta) + "\n", encoding="utf-8")
    # Written under a temporary name: the orchestrator treats any longform.mp4 as done,
    # so a killed concat must never leave a truncated file under the final name.
    final, partial = out_dir / "longform.mp4", out_dir / "longform.partial.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                    "-i", str(parts_dir / "list.txt"), "-i", str(parts_dir / "chapters.ffmeta"),
                    "-map", "0", "-map_metadata", "1", "-map_chapters", "1", "-c", "copy",
                    "-movflags", "+faststart", str(partial)], check=True, capture_output=True, timeout=1800)
    os.replace(partial, final)
    lines = youtube_chapters(chapters)
    (out_dir / "chapters.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    evidence = {"source": str(source), "title": plan.get("title"), "hook": plan.get("hook"),
                "duration": round(pe._duration(final), 3), "parts": parts, "chapters": chapters,
                "removed_seconds": round(sum(p["removed_seconds"] for p in parts), 2),
                "music": "none added", "verification": "owner watch-through and rights review required"}
    (out_dir / "render.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=1), encoding="utf-8")
    for part in parts:  # the joined file is the deliverable
        (parts_dir / part["file"]).unlink(missing_ok=True)
    return evidence
