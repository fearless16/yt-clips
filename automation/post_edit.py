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

import numpy as np

from automation import clean_cuts
from automation.clean_cuts import punch_filter

log = logging.getLogger(__name__)

DEFAULTS = {"enabled": True, "trim_pauses": True, "max_pause": 0.45, "pad": 0.12,
            "min_cut": 0.3, "tail_keep": 0.5, "silence_db": "auto", "effects": True,
            "hide_jumps": True, "planner": "llm", "crf": 18, "preset": "medium"}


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


# As good as x264 medium crf 18 at 1080p30, measured on one minute of stream (2026-12-13):
# VMAF 98.05 in 31.5 MB against 98.07 in 35.5 MB, in half the time.
AMF_QUALITY = ["-quality", "quality", "-rc", "cqp", "-qp_i", "18", "-qp_p", "20"]


def cut_command(source, output, keeps, *, crf=18, preset="medium", sizes=None, rect=None, centres=None, encoder="libx264"):
    """One encode that keeps only `keeps`; 10 ms audio fades hide every join.

    `sizes` (one per kept piece, see clean_cuts.punches) enlarges the speaker panel
    `rect` around its `centres` entry in that piece, so a cut that would jump reads as a new shot.
    `encoder="h264_amf"` encodes on the GPU instead (AMF_QUALITY, crf and preset unused).
    """
    graph, pads = [], []
    half = 0.5 / clean_cuts.FPS  # a picture time sits on the cut itself; half a frame early is never ambiguous
    for i, (a, b) in enumerate(keeps):
        fade = min(0.01, (b - a) / 4)
        size = sizes[i] if sizes and rect else 1.0
        graph.append(f"[0:v]trim=start={max(0.0, a - half):.5f}:end={b - half:.5f},setpts=PTS-STARTPTS[{'w' if size > 1 else 'v'}{i}]")
        if size > 1:
            graph.append(punch_filter(rect, size, centres[i], f"w{i}") + f";[w{i}_z]setsar=1[v{i}]")
        graph.append(f"[0:a]atrim=start={a:.5f}:end={b:.5f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d={fade:.3f},afade=t=out:st={b - a - fade:.3f}:d={fade:.3f}[a{i}]")
        pads.append(f"[v{i}][a{i}]")
    graph.append(f"{''.join(pads)}concat=n={len(keeps)}:v=1:a=1[v][a]")
    return ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source),
            "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
            *(["-c:v", "h264_amf", *AMF_QUALITY] if encoder == "h264_amf" else
              ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)]


def _duration(path):
    """Length of the whole file, picture and sound."""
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


def finish_clip(clip, timeline, config, *, ai=None, panels=None):
    """Trim pauses and add the edit in place. Returns (timeline, evidence); on any
    failure the original file stays and evidence['error'] says why."""
    opts = {**DEFAULTS, **(config.get("export", {}).get("finish") or {})}
    clip = Path(clip)
    evidence = {"schema_version": 1, "options": opts, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not opts["enabled"]:
        return timeline, {**evidence, "status": "disabled"}
    replaced = False
    from automation.effects_layer import STADIUM_PANELS
    rect = tuple((panels or STADIUM_PANELS)["host"])
    try:
        words = output_words(clip.with_name(clip.stem + "_captions.json"), timeline)
        duration = _duration(clip)
        keeps, joins, look, stream_cuts = [(0.0, duration)], [], {}, []
        if opts["trim_pauses"]:
            threshold = opts["silence_db"] if opts["silence_db"] != "auto" else silence_threshold(clip)
            silences = detect_silences(clip, threshold)
            evidence["silence_db"] = threshold
            frames = clean_cuts.panel_frames(clip, rect)
            stream_cuts = [i / clean_cuts.FPS for i in np.flatnonzero(clean_cuts.motion(frames) > clean_cuts.SPIKE)]
            keeps, joins, evidence["cut_plan"] = clean_cuts.plan(
                silences, duration, frames, max_pause=opts["max_pause"], pad=opts["pad"],
                min_cut=opts["min_cut"], tail_keep=opts["tail_keep"],
                min_duration=float((config.get("clip_selection") or {}).get("output_min_duration", 0)))
            if opts["hide_jumps"] and not all(j["clean"] for j in joins):
                look = clean_cuts.shots(clip, rect, keeps, joins)
            evidence["silences"] = len(silences)
            stream_cuts = [remap(t, keeps) for t in stream_cuts if any(a <= t <= b for a, b in keeps)]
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
                                           preset="veryfast" if effects else opts["preset"], **look),
                               check=True, capture_output=True, timeout=1800)
                words = [{**w, "start": remap(w["start"], keeps), "end": remap(w["end"], keeps)} for w in words]
                duration = _duration(work)
            if effects:
                try:
                    events, final = _render_effects(clip, work, Path(scratch), words, duration,
                                                    opts, evidence, target, ai=ai, panels=panels,
                                                    cuts=[*stream_cuts, *(j["at"] for j in joins if not j["clean"])])
                except Exception as exc:  # the pause trim alone is still worth shipping
                    events = []
                    evidence["effects_error"] = f"{type(exc).__name__}: {exc}"[:400]
                    log.warning("[%s] effects pass failed, keeping the pause trim: %s", clip.stem, exc)
            if final is None and removed > 0:
                final = work
                if effects:  # `work` is the near-lossless intermediate: encode it for delivery
                    final = Path(scratch) / "trimmed_final.mp4"
                    subprocess.run(cut_command(clip, final, keeps, crf=opts["crf"], preset=opts["preset"],
                                               **look),
                                   check=True, capture_output=True, timeout=1800)
                qc = check_delivery(final, target)
                if qc.get("status") != "PASS":
                    raise ValueError("finished file failed delivery QC: " + "; ".join(qc.get("errors", [])))
            evidence["cut_check"] = _cut_check(final or clip, joins, events, stream_cuts, rect, evidence)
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


def _cut_check(path, joins, events, stream_cuts, rect, evidence):
    """clean_cuts.check on the finished file; a check that cannot run asks for the owner's eyes."""
    from automation.effects_layer import DISSOLVE
    try:
        return clean_cuts.check(path, joins, rect=rect, source_cuts=stream_cuts,
                                effects=[(e.start, e.start + e.duration) for e in events if e.kind != "card"],
                                # only a photo that is fully in hides the picture behind it
                                covers=[(e.start + DISSOLVE, e.start + e.duration - DISSOLVE)
                                        for e in events if e.kind == "stock"],
                                limit=evidence.get("cut_plan", {}).get("clean_limit", clean_cuts.CLEAN_JUMP[1]))
    except Exception as exc:
        log.warning("cut check could not run on %s: %s", path, exc)
        return {"status": "REVIEW", "problems": [f"cut check could not run: {type(exc).__name__}: {exc}"[:300]],
                "joins": []}


def _render_effects(clip, work, scratch, words, duration, opts, evidence, target, *, ai=None, panels=None,
                    cuts=()):
    """Plan and render the effects pass. Returns (events, file) or raises with the reason."""
    from automation import effects_layer as fx
    from automation.broll.newspaper import add_cards
    from automation.delivery_qc import check_delivery
    stock, missing = add_cards(fx.load_stock_index(), words, band=(panels or {}).get("page"))
    if missing:
        evidence["news_cards_missing"] = missing
    if opts["planner"] == "llm":
        from automation.edit_plan import plan_with_llm
        events, evidence["edit_plan"] = plan_with_llm(words, duration, stock, ai=ai, seed=clip.stem)
    else:
        events = fx.plan_events(words, duration, stock, seed=clip.stem)
    events, added = fx.ensure_news(events, words, duration, stock, seed=clip.stem)
    if added:
        evidence["news_added"] = added
    events, moved = fx.clear_of_cuts(events, sorted(cuts), duration)
    if moved:
        evidence["moved_for_cuts"] = moved
    card = None
    if (opts.get("broll") or {}).get("enabled"):  # decoration: a failed card never costs the clip
        try:
            from automation.broll.cards import attach_card
            card, evidence["broll"] = attach_card(words, duration, opts["broll"], panels, scratch / "broll",
                                                  seed=clip.stem)
        except Exception as exc:
            evidence["broll"] = {"status": "dropped", "reason": f"{type(exc).__name__}: {exc}"[:400]}
    final = scratch / "final.mp4"

    def attempt(cards):
        """One render that also passes delivery QC, or raises with the reason."""
        fx.render(work, final, [*events, *cards], duration, scratch / "fx", crf=opts["crf"],
                  preset=opts["preset"], panels=panels)
        qc = check_delivery(final, target)
        if qc.get("status") != "PASS":
            raise ValueError("effects render failed delivery QC: " + "; ".join(qc.get("errors", [])))

    if card is not None:
        try:
            attempt([card])
            return events, final
        except Exception as exc:  # a render OR QC failure of the card version drops only the card
            evidence["broll"] = {**evidence["broll"], "status": "dropped",
                                 "reason": f"{type(exc).__name__}: {exc}"[:400]}
            log.warning("[%s] B-roll card dropped, rendering the effects without it: %s", clip.stem, exc)
    attempt([])
    return events, final
