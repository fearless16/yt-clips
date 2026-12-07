"""Finishing pass for a rendered video: cut long pauses, then the edit plan + effects.

It works on the encoded file, so picture, audio and burned-in captions are cut
together by one edit map (`keeps`, output seconds), and the clip's source-to-
output timeline is recomposed from it. A pause is cut only where the audio is
measured silent (relative to this clip's own speech level): a crowd roar, a
laugh or a game sound with no words is kept. Each cut leaves a short breath (`pad`) so speech
never sounds clipped.

No music is ever added: the only added audio is effects_layer's synthesized SFX.
A failed finishing pass keeps the original render and records the error.
"""

import json
import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULTS = {"enabled": True, "trim_pauses": True, "max_pause": 0.45, "pad": 0.12,
            "min_cut": 0.3, "tail_keep": 0.5, "silence_db": "auto", "effects": True,
            "planner": "llm", "crf": 18, "preset": "medium"}


def detect_silences(path, noise_db=-35, min_seconds=0.25):
    """[(start, end)] of audio below noise_db for at least min_seconds."""
    run = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-i", str(path), "-vn", "-af",
                          f"silencedetect=noise={noise_db}dB:d={min_seconds}", "-f", "null", "-"],
                         capture_output=True, text=True, errors="replace", timeout=900)
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", run.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", run.stderr)]
    return [(max(0.0, s), ends[i] if i < len(ends) else float("inf")) for i, s in enumerate(starts)]


def silence_threshold(path, *, below_speech=18, lowest=-45, highest=-28):
    """dB under which audio counts as a pause: `below_speech` under this clip's
    speech level (70th percentile of 0.5 s RMS), so a noisy stream still works."""
    run = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-i", str(path), "-vn", "-af",
                          "aresample=16000,asetnsamples=8000,astats=metadata=1:reset=1,"
                          "ametadata=print:key=lavfi.astats.Overall.RMS_level", "-f", "null", "-"],
                         capture_output=True, text=True, errors="replace", timeout=900)
    levels = sorted(float(x) for x in re.findall(r"RMS_level=(-?[\d.]+)", run.stderr))
    if not levels:
        return -35.0
    speech = levels[int(0.7 * (len(levels) - 1))]
    return round(min(highest, max(lowest, speech - below_speech)), 1)


def plan_keeps(words, silences, duration, *, max_pause=0.45, pad=0.12, min_cut=0.3, tail_keep=0.5,
               fps=30):
    """Output ranges to keep. The audio decides: every silence longer than
    max_pause shrinks to a breath of 2*pad. ASR word times are not trusted for
    this (they often stretch over a pause, or sit inside measured silence); the
    threshold is already 18 dB under this clip's speech. `words` is kept for
    callers and future use; long videos without word timing pass None."""
    cuts = []
    for s0, s1 in silences:
        s1 = min(s1, duration)
        if s1 - s0 <= max_pause:
            continue
        a = 0.0 if s0 <= 0.05 else s0 + pad
        b = duration if s1 >= duration - 0.05 else s1 - pad
        if b >= duration:
            a = max(a, s0 + tail_keep)
        # Whole frames, so every joined piece has equal audio and video length.
        a, b = round(a * fps) / fps, min(round(b * fps) / fps, duration)
        if b - a >= min_cut:
            cuts.append((round(a, 4), round(b, 4)))
    keeps, cursor = [], 0.0
    for a, b in sorted(cuts):
        if a > cursor:
            keeps.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < duration:
        keeps.append((cursor, round(duration, 3)))
    return [(a, b) for a, b in keeps if b - a >= 0.04]


def remap(t, keeps):
    """Old output second -> new output second (a time inside a cut snaps to the cut)."""
    offset = 0.0
    for a, b in keeps:
        if t < a:
            return round(offset, 3)
        if t <= b:
            return round(offset + t - a, 3)
        offset += b - a
    return round(offset, 3)


def compose_timeline(timeline, keeps):
    """Recompose [{source_start, source_end, speed, output_start, output_end}] after cuts."""
    parts, cursor = [], 0.0
    for a, b in keeps:
        for part in timeline:
            lo, hi = max(a, part["output_start"]), min(b, part["output_end"])
            if hi - lo <= 1e-6:
                continue
            speed = float(part.get("speed", 1.0))
            source = part["source_start"] + (lo - part["output_start"]) * speed
            parts.append({"source_start": round(source, 3),
                          "source_end": round(source + (hi - lo) * speed, 3), "speed": speed,
                          "output_start": round(cursor, 3), "output_end": round(cursor + hi - lo, 3)})
            cursor += hi - lo
    return parts


def cut_command(source, output, keeps, *, crf=18, preset="medium"):
    """One encode that keeps only `keeps`; 10 ms audio fades hide every join."""
    graph, pads = [], []
    for i, (a, b) in enumerate(keeps):
        fade = min(0.01, (b - a) / 4)
        graph.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]")
        graph.append(f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d={fade:.3f},afade=t=out:st={b - a - fade:.3f}:d={fade:.3f}[a{i}]")
        pads.append(f"[v{i}][a{i}]")
    graph.append(f"{''.join(pads)}concat=n={len(keeps)}:v=1:a=1[v][a]")
    return ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source),
            "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)]


def _duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    try:
        return float(json.loads(out.stdout)["format"]["duration"])
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"ffprobe could not read the duration of {path} "
                         f"(exit {out.returncode}): {out.stderr.strip()[-300:]}") from None


def output_words(captions_path, timeline):
    """Caption words (source seconds) placed on the output timeline."""
    data = json.loads(Path(captions_path).read_text(encoding="utf-8"))
    words = []
    for word in data.get("words", []):
        text = (word.get("roman") or word.get("word") or "").strip()
        start, end = float(word["start"]), float(word["end"])
        part = next((p for p in timeline if p["source_start"] - 0.05 <= start <= p["source_end"]), None)
        if text and part:
            speed = float(part.get("speed", 1.0))
            to_out = lambda t: part["output_start"] + (min(max(t, part["source_start"]), part["source_end"])
                                                       - part["source_start"]) / speed  # noqa: E731
            words.append({"start": round(to_out(start), 3), "end": round(to_out(end), 3), "text": text})
    return words


def finish_clip(clip, timeline, config, *, ai=None):
    """Trim pauses and add the edit in place. Returns (timeline, evidence); on any
    failure the original file stays and evidence['error'] says why."""
    opts = {**DEFAULTS, **(config.get("export", {}).get("finish") or {})}
    clip = Path(clip)
    evidence = {"schema_version": 1, "options": opts, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not opts["enabled"]:
        return timeline, {**evidence, "status": "disabled"}
    replaced = False
    try:
        words = output_words(clip.with_name(clip.stem + "_captions.json"), timeline)
        duration = _duration(clip)
        keeps = [(0.0, duration)]
        if opts["trim_pauses"]:
            threshold = opts["silence_db"] if opts["silence_db"] != "auto" else silence_threshold(clip)
            silences = detect_silences(clip, threshold)
            evidence["silence_db"] = threshold
            keeps = plan_keeps(words, silences, duration, max_pause=opts["max_pause"], pad=opts["pad"],
                               min_cut=opts["min_cut"], tail_keep=opts["tail_keep"])
            evidence["silences"] = len(silences)
        removed = round(duration - sum(b - a for a, b in keeps), 3)
        evidence.update(keeps=keeps, removed_seconds=removed, duration_before=round(duration, 3))
        events = []
        # The effects pass re-encodes, so only then is a near-lossless intermediate worth it.
        effects = bool(opts["effects"] and words)
        new_timeline = compose_timeline(timeline, keeps)
        target = sum(p["output_end"] - p["output_start"] for p in new_timeline)
        from automation.delivery_qc import check_delivery
        # Cleanup of the scratch folder can hit a Windows file lock after the clip is
        # already replaced; that must not turn a finished clip into a "failed" one.
        with tempfile.TemporaryDirectory(prefix="finish_", dir=clip.parent,
                                         ignore_cleanup_errors=True) as scratch:
            work, final = clip, None
            if removed > 0:
                work = Path(scratch) / "trimmed.mp4"
                subprocess.run(cut_command(clip, work, keeps, crf=10 if effects else opts["crf"],
                                           preset="veryfast" if effects else opts["preset"]),
                               check=True, capture_output=True, timeout=1800)
                words = [{**w, "start": remap(w["start"], keeps), "end": remap(w["end"], keeps)} for w in words]
                duration = _duration(work)
            if effects:
                try:
                    events, final = _render_effects(clip, work, Path(scratch), words, duration,
                                                    opts, evidence, target, ai=ai)
                except Exception as exc:  # the pause trim alone is still worth shipping
                    events = []
                    evidence["effects_error"] = f"{type(exc).__name__}: {exc}"[:400]
                    log.warning("[%s] effects pass failed, keeping the pause trim: %s", clip.stem, exc)
            if final is None and removed > 0:
                final = work
                if effects:  # `work` is the near-lossless intermediate: encode it for delivery
                    final = Path(scratch) / "trimmed_final.mp4"
                    subprocess.run(cut_command(clip, final, keeps, crf=opts["crf"], preset=opts["preset"]),
                                   check=True, capture_output=True, timeout=1800)
                qc = check_delivery(final, target)
                if qc.get("status") != "PASS":
                    raise ValueError("finished file failed delivery QC: " + "; ".join(qc.get("errors", [])))
            if final is None:
                return timeline, {**evidence, "status": "unchanged"}
            duration_after = round(_duration(final), 3)
            os.replace(final, clip)
            replaced = True
        evidence.update(status="finished", duration_after=duration_after,
                        effects=[{"kind": e.kind, "start": e.start, "cue": e.cue,
                                  "pick": e.text or e.tag} for e in events])
        return new_timeline, evidence
    except Exception as exc:  # the plain render is still a valid Short
        error = f"{type(exc).__name__}: {exc}"[:400]
        if replaced:  # the file on disk is the finished one; its timeline must match it
            log.warning("[%s] finished, but post-replace step failed: %s", clip.stem, exc)
            return new_timeline, {**evidence, "status": "finished", "warning": error}
        log.warning("[%s] finishing pass failed, keeping the plain render: %s", clip.stem, exc)
        return timeline, {**evidence, "status": "failed", "error": error}


def _render_effects(clip, work, scratch, words, duration, opts, evidence, target, *, ai=None):
    """Plan and render the effects pass. Returns (events, file) or raises with the reason."""
    from automation import effects_layer as fx
    from automation.delivery_qc import check_delivery
    stock = fx.load_stock_index()
    if opts["planner"] == "llm":
        from automation.edit_plan import plan_with_llm
        events, evidence["edit_plan"] = plan_with_llm(words, duration, stock, ai=ai, seed=clip.stem)
    else:
        events = fx.plan_events(words, duration, stock, seed=clip.stem)
    final = scratch / "final.mp4"
    fx.render(work, final, events, duration, scratch / "fx", crf=opts["crf"], preset=opts["preset"])
    qc = check_delivery(final, target)
    if qc.get("status") != "PASS":
        raise ValueError("effects render failed delivery QC: " + "; ".join(qc.get("errors", [])))
    return events, final
