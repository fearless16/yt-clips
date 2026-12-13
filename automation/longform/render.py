"""Render a long-form plan into one 1920x1080 video with chapters.

Per segment: cut from the source at 1080p 30 fps (lanczos downscale keeps 4K
detail crisp), two-pass loudness-normalized voice (-16 LUFS, the Shorts
target), then measured-silent pauses shrink to a short breath
(clean_cuts.plan). Segments are joined without another encode and carry
MP4 chapters plus a description chapter list. No music, no added audio.

Three kinds of work run side by side, each on its own hardware: the segments are
decoded and scaled (CPU), their sound is listened to for abuse (GPU compute,
audio_check), and the cut versions are encoded (the GPU's video encoder). No step waits for the
listening: a segment with abuse, which is rare, is cut and encoded a second time. Its new sound
is listened to again, and when abuse is still heard the segment is taken out whole.
"""

import json
import logging
import os
import subprocess
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path

from automation import clean_cuts
from automation import post_edit as pe
from automation.gameplay_export import source_audio_filter
from automation.longform import audio_check, premiere
from automation.render.encoder import get_best_encoder

log = logging.getLogger(__name__)

VIDEO = ("fps=30,scale=1920:1080:flags=lanczos:force_original_aspect_ratio=decrease,"
         "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,format=yuv420p")
FRAME = (0, 0, 1920, 1080)
PREPARE_AT_ONCE = 3     # CPU decode: the GPU has one video engine and the encodes below fill it
FINISH_AT_ONCE = 2
# The render fills every CPU core, and Whisper needs a little CPU to keep the GPU busy: it goes first.
BEHIND_WHISPER = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
SHORTEST_PART = 8.0     # seconds left after an abuse is cut; less is not a chapter any more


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


def prepare_segment(source, segment, raw):
    """The segment at 1080p30 with its final loudness, near-lossless, uncut. Returns the audio evidence."""
    duration = segment["end"] - segment["start"]
    audio_filter, audio = source_audio_filter(source, segment["start"], duration)
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{segment['start']:.3f}",
                    "-t", f"{duration:.3f}", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0",
                    "-vf", VIDEO, "-af", audio_filter, "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "12", "-c:a", "aac", "-b:a", "256k", "-t", f"{duration:.3f}", str(raw)],
                   check=True, capture_output=True, timeout=3600, creationflags=BEHIND_WHISPER)
    return audio


def plan_cuts(raw, remove=(), *, max_pause=0.5, pad=0.15):
    """What stays of a prepared segment: shorter pauses, and nothing of the `remove` ranges."""
    length = pe._duration(raw)
    silences = pe.detect_silences(raw, pe.silence_threshold(raw))
    keeps, joins, cut_plan = clean_cuts.plan(silences, length, clean_cuts.panel_frames(raw),
                                             max_pause=max_pause, pad=pad, remove=remove)
    look = {}
    if not all(join["clean"] for join in joins):
        look = clean_cuts.shots(raw, FRAME, keeps, joins)
    return {"length": length, "keeps": keeps, "joins": joins, "cut_plan": cut_plan, "look": look,
            "kept": sum(b - a for a, b in keeps)}


def encode_part(raw, output, cuts, encoder, *, crf=18, preset="medium"):
    subprocess.run(pe.cut_command(raw, output, cuts["keeps"], crf=crf, preset=preset, encoder=encoder, **cuts["look"]),
                   check=True, capture_output=True, timeout=3600, creationflags=BEHIND_WHISPER)


def _make_parts(source, segments, parts_dir, preset):
    """(parts, audio check evidence, encoder). Every part is encoded as soon as it is prepared, while
    the parts behind it are prepared and the sound is listened to. Only a part with abuse is done twice."""
    count = range(len(segments))
    raws = [parts_dir / f"part{i:02d}_raw.mp4" for i in count]
    outputs = [parts_dir / f"part{i:02d}.mp4" for i in count]
    # All parts must come from ONE encoder: they are joined without another encode.
    encoder = "h264_amf" if get_best_encoder() == "h264_amf" else "libx264"
    broken, cuts = [], {}

    def encode(i):
        if broken:
            return
        try:
            encode_part(raws[i], outputs[i], cuts[i], encoder, preset=preset)
        except (subprocess.SubprocessError, OSError) as exc:
            if encoder == "libx264":
                raise
            broken.append(exc)

    def finish(i):
        prepared[i].result()
        cuts[i] = plan_cuts(raws[i])
        encode(i)

    try:
        with (ThreadPoolExecutor(1) as listener, ThreadPoolExecutor(PREPARE_AT_ONCE) as preparer,
              ThreadPoolExecutor(FINISH_AT_ONCE) as finisher):
            listening = listener.submit(audio_check.find_abuse,
                                        [(source, s["start"], s["end"]) for s in segments], parts_dir)
            prepared = [preparer.submit(prepare_segment, source, segments[i], raws[i]) for i in count]
            finished = [finisher.submit(finish, i) for i in count]
            work = [listening, *prepared, *finished]
            done, waiting = wait(work, return_when=FIRST_EXCEPTION)
            for future in waiting:      # one failure ends the edit: do not render the rest first
                future.cancel()
            for future in done:
                future.result()
        heard = listening.result()
        for i, spans in heard["spans"].items():
            cuts[i] = plan_cuts(raws[i], spans)
            if cuts[i]["kept"] < SHORTEST_PART:
                cuts[i] = None
        again = [i for i in heard["spans"] if cuts[i]]
        with ThreadPoolExecutor(FINISH_AT_ONCE) as pool:
            list(pool.map(encode, again))
            if broken:
                log.warning("GPU encode of the long-form failed, every part again on the CPU: %s", broken[0])
                broken.clear()
                encoder = "libx264"
                list(pool.map(encode, [i for i in count if cuts[i]]))
    finally:
        for raw in raws:
            raw.unlink(missing_ok=True)
    parts = []
    checked = {"passes": heard["passes"], "unheard_seconds": heard["unheard_seconds"],
               "cut": [{"chapter": segments[h["piece"]]["chapter"], **h} for h in heard["heard"]],
               "parts_taken_out": [{"chapter": segments[i]["chapter"], "why": "too little left after the cut"}
                                   for i in count if not cuts[i]]}
    for i in count:
        cut = cuts[i]
        if cut:
            parts.append({"source_range": [segments[i]["start"], segments[i]["end"]], "keeps": cut["keeps"],
                          "cut_plan": cut["cut_plan"],
                          "joins": {"total": len(cut["joins"]),
                                    "shot_changes": sum(not j["clean"] for j in cut["joins"])},
                          "removed_seconds": round(cut["length"] - cut["kept"], 2),
                          "duration": round(pe._duration(outputs[i]), 3),
                          "audio": prepared[i].result(),    # input measurement AND the verified output loudness
                          "file": outputs[i].name, "chapter": segments[i]["chapter"], "abuse_cut": i in heard["spans"]})
    if not parts:
        raise RuntimeError("no part of the long-form is left after the abuse check")
    return parts, checked, encoder


def _join(parts, parts_dir, title, output):
    """Parts -> one file with chapters, no new encode. Returns the chapters."""
    chapters, cursor = [], 0.0
    for part in parts:
        chapters.append({"title": part["chapter"], "start": round(cursor, 3),
                         "end": round(cursor + part["duration"], 3)})
        cursor += part["duration"]
    (parts_dir / "list.txt").write_text("".join(f"file '{p['file']}'\n" for p in parts), encoding="utf-8")
    meta = [";FFMETADATA1", f"title={_meta(title)}"]
    for chapter in chapters:
        meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(chapter['start'] * 1000)}",
                 f"END={int(chapter['end'] * 1000)}", f"title={_meta(chapter['title'])}"]
    (parts_dir / "chapters.ffmeta").write_text("\n".join(meta) + "\n", encoding="utf-8")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                    "-i", str(parts_dir / "list.txt"), "-i", str(parts_dir / "chapters.ffmeta"),
                    "-map", "0", "-map_metadata", "1", "-map_chapters", "1", "-c", "copy",
                    "-movflags", "+faststart", str(output)], check=True, capture_output=True, timeout=1800)
    return chapters


def render_plan(source, plan, out_dir, *, preset="medium"):
    """Writes <out_dir>/longform.mp4, chapters.txt, render.json, premiere.xml. Returns the evidence."""
    out_dir = Path(out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts, checked, encoder = _make_parts(source, plan["segments"], parts_dir, preset)
    final, partial = out_dir / "longform.mp4", out_dir / "longform.partial.mp4"
    chapters = _join(parts, parts_dir, plan.get("title", ""), partial)
    # A part that lost a sentence is listened to again; the others were heard with the same sound.
    recut = [i for i, part in enumerate(parts) if part["abuse_cut"]]
    still = {"spans": {}}
    if recut:
        still = audio_check.find_abuse([(partial, chapters[i]["start"], chapters[i]["end"]) for i in recut], parts_dir)
    if still["spans"]:
        dirty = {recut[piece]: piece for piece in still["spans"]}
        for index, piece in dirty.items():
            log.warning("Long-form part '%s' still has abuse after the cut: taken out", parts[index]["chapter"])
            checked["parts_taken_out"].append({"chapter": parts[index]["chapter"], "why": "abuse heard after the cut",
                                               "heard": [h for h in still["heard"] if h["piece"] == piece]})
        parts = [p for i, p in enumerate(parts) if i not in dirty]
        if not parts:
            raise RuntimeError("every part of the long-form has abuse in its sound")
        chapters = _join(parts, parts_dir, plan.get("title", ""), partial)
    unheard = checked.get("unheard_seconds", 0.0)
    status = "PASS" if unheard <= audio_check.UNHEARD_LIMIT else "LISTEN_YOURSELF"
    if status != "PASS":
        log.warning("Long-form: Whisper wrote no words for %.1f s of speech. Listen to the edit before publishing.", unheard)
    # Written under a temporary name until here: the orchestrator treats any longform.mp4 as done,
    # so a killed run must never leave a truncated or unheard file under the final name.
    os.replace(partial, final)
    lines = youtube_chapters(chapters)
    (out_dir / "chapters.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    evidence = {"source": str(source), "title": plan.get("title"), "hook": plan.get("hook"),
                "duration": round(pe._duration(final), 3), "parts": parts, "chapters": chapters,
                "encoder": encoder, "audio_check": {**checked, "status": status},
                "removed_seconds": round(sum(p["removed_seconds"] for p in parts), 2),
                "music": "none added", "verification": "owner watch-through and rights review required"}
    (out_dir / "render.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=1), encoding="utf-8")
    for part in parts_dir.glob("part*.mp4"):  # the joined file is the deliverable
        part.unlink(missing_ok=True)
    try:   # an extra for finishing in Premiere: the finished video must survive its failure
        evidence["premiere_handoff"] = str(premiere.write_handoff(out_dir))
    except Exception as exc:
        log.warning("Premiere handoff not written: %r", exc)
        evidence["premiere_handoff_error"] = repr(exc)
    return evidence
