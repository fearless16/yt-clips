import _fix_encoding  # noqa: F401 — force UTF-8 on Windows cp1252

import json
import math
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from automation.render.encoder import (
    get_best_encoder, libx264_fallback_cmd, run_ffmpeg_with_retry, without_logo_cmd, x264_preset)
from automation.render.filters import build_enhance_stack, caption_card_y, caption_options
from automation.render.media import (
    build_audio_filter, check_free_space, get_video_info, has_audio_stream, is_readable_media_input, validate_av_sync)
from automation.render.packaging import (
    collect_instagram, collect_seo, instagram_pool, instagram_worker, llm_gate_plan, selection_rank, seo_worker,
    source_context)
from automation.render.speech import spoken_words
from automation.render.strategy import merge_highlight_speed, normalize_speed, sanitize_strategy
from utils.config import load_config
from utils.logger import get_logger
from frame_analyzer import analyze_clip

log = get_logger("export")

ANALYSIS_WORKERS = 2  # pre-filter analyze_clip pool; each ffmpeg decode is capped at -threads 2


def _new_export_batch_id() -> str:
    """Return a sortable batch ID that cannot collide within one second."""
    return f"{time.strftime('%Y-%m-%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def _load_transcript_segments(transcript_path: Optional[str]) -> Optional[List[Dict]]:
    if not transcript_path:
        return None
    path = Path(transcript_path)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        log.warning("Could not load transcript %s: %s", path, e)
        return None
    if isinstance(data, dict):
        data = data.get("segments", [])
    if not isinstance(data, list):
        return None
    segments = []
    for seg in data:
        if not isinstance(seg, dict):
            continue
        try:
            start = float(seg["start"])
            end = float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(start) and math.isfinite(end) and start >= 0 and end > start:
            # Do not discard reviewed word text, alignment or provenance. Invalid
            # word evidence is held by range validation, not silently replaced.
            segments.append({**seg, "start": start, "end": end, "text": str(seg.get("text", ""))})
    return segments or None


def _clip_speed(strategy: dict, clip_id: str) -> float:
    cfg = load_config()
    analysed = normalize_speed(strategy.get("speed_factor", 1.0))
    if cfg["export"].get("enable_variable_speed", True):
        log.info("[%s] Using variable speed: %.2fx", clip_id, analysed)
        return analysed
    speed = normalize_speed(cfg["export"].get("global_speed_factor", 1.0))
    if analysed > 1.0:
        log.warning("[%s] Variable speed disabled — speed_factor %.2fx ignored, using global %.2fx",
                    clip_id, analysed, speed)
    log.debug("[%s] Variable speed disabled, using global speed: %.2fx", clip_id, speed)
    return speed


def _usable_logo(clip_id: str) -> Optional[Path]:
    logo = Path(load_config()["thumbnail"].get("template_path", "channel_logo.png"))
    if not logo.exists():
        return None
    if not is_readable_media_input(logo):
        log.warning("[%s] Logo not readable; skipping logo.", clip_id)
        return None
    return logo


def _pre_seek() -> float:
    try:
        return max(0.0, float(load_config()["export"].get("pre_seek", 4.0)))
    except (TypeError, ValueError):
        return 4.0


def _caption_cards(segments: List[Dict], start: float, end: float, cards_dir: Path,
                   options: dict, output_file: Path, clip_id: str) -> list:
    """Draw the word-timed caption cards into cards_dir. Optional captions may fail; required ones may not."""
    try:
        from automation.caption_engine import prepare_clip_captions
        cards = prepare_clip_captions(
            segments,
            clip_start=start,
            clip_end=end,
            output_dir=cards_dir,
            max_words_per_cue=options.get("max_words_per_cue", 4),
            require_word_timing=options.get("require_word_timing", False),
            hinglish_model=options.get("model"),
            allow_documented_successor=options.get("allow_documented_successor", False),
            caption_style=options.get("style", "neon-reference-v2"),
        )
        # Preserve provenance before scratch is cleaned; model processing is
        # never equivalent to listening approval.
        for filename, suffix in (("caption_processing.json", "_captions.json"),
                                 ("caption_design.json", "_caption_design.json")):
            evidence = cards_dir / filename
            if evidence.is_file():
                output_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(evidence, output_file.with_name(output_file.stem + suffix))
    except Exception as e:
        if options.get("require_word_timing", False):
            raise RuntimeError(f"Required captions failed for {clip_id}: {e}") from e
        log.warning("[%s] Caption generation skipped: %s", clip_id, e)
        return []
    if cards:
        log.info("[%s] Generated %d caption cards", clip_id, len(cards))
    return cards


@dataclass
class _ClipRender:
    """One portrait clip: everything its ffmpeg command needs."""
    video_path: str
    output_path: str
    clip_id: str
    analysis: dict
    fps: float
    start: float
    end: float
    speed: float
    encoder: str
    logo: Optional[Path]
    has_audio: bool
    cards: list = field(default_factory=list)

    @property
    def input_seek(self) -> float:
        return max(0.0, self.start - _pre_seek())

    @property
    def trim_start(self) -> float:
        return self.start - self.input_seek

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def output_duration(self) -> float:
        return self.duration / self.speed

    def filter_graph(self, use_logo: bool) -> Tuple[str, str]:
        """The video graph and the name of its last output."""
        stack = build_enhance_stack(self.analysis, source_fps=self.fps,
                                    use_logo=use_logo, output_duration=self.output_duration)
        graph = [f"[0:v]trim=start={self.trim_start:.6f}:duration={self.duration:.6f},"
                 f"setpts=(PTS-STARTPTS)/{self.speed:.6f}[v_src];{stack}"]
        last, first_card = "[v_out]", 2 if use_logo else 1
        for i, card in enumerate(self.cards):
            out = f"[v_cap_{i}]" if i < len(self.cards) - 1 else "[v_cap_final]"
            graph.append(f"{last}[{first_card + i}:v]overlay=0:{caption_card_y()}:"
                         f"enable='gte(t,{card.start / self.speed:.6f})*lt(t,{card.end / self.speed:.6f})'{out}")
            last = out
        return ";".join(graph), last

    def command(self) -> List[str]:
        export_cfg = load_config()["export"]
        cmd = ["ffmpeg", "-y", "-nostdin",
               "-threads", "0",
               "-ss", f"{self.input_seek:.6f}",
               "-t", f"{self.trim_start + self.duration:.6f}",
               "-i", self.video_path]
        for picture in ([str(self.logo)] if self.logo else []) + [card.path for card in self.cards]:
            cmd.extend(["-i", picture])

        graph, last = self.filter_graph(use_logo=self.logo is not None)
        cmd.extend(["-filter_complex", graph,
                    "-map", last,
                    "-c:v", self.encoder,
                    "-b:v", str(export_cfg.get("video_bitrate", "8M")),
                    "-maxrate", "15M",
                    "-bufsize", "24M"])
        if self.has_audio:
            cmd.extend(["-map", "0:a:0?"])
            audio = build_audio_filter(self.speed, trim_start=self.trim_start,
                                       trim_duration=self.duration, output_duration=self.output_duration)
            if audio:
                cmd.extend(["-af", audio])
            cmd.extend(["-c:a", "aac",
                        "-b:a", str(export_cfg.get("audio_bitrate", "192k")),
                        "-shortest"])
        if self.encoder == "h264_nvenc":
            cmd.extend(["-preset", "p4", "-tune", "hq", "-rc", "vbr",
                        "-cq", "26", "-spatial-aq", "1", "-b_ref_mode", "middle"])
        elif self.encoder == "libx264":
            cmd.extend(["-preset", x264_preset(), "-crf", str(export_cfg.get("crf", 23))])
        return cmd + ["-movflags", "+faststart", self.output_path]

    def run(self, cmd: List[str]) -> Optional[str]:
        """Render; when ffmpeg fails, drop the logo and then the hardware encoder."""
        clip_id, began = self.clip_id, time.perf_counter()
        log.info("[%s] 🎬 Exporting %.1fs (speed=%.2fx, encoder=%s)...",
                 clip_id, self.duration, self.speed, self.encoder)

        def render(command, **kwargs):
            return run_ffmpeg_with_retry(command, self.output_path, clip_id,
                                         expected_duration=self.output_duration, **kwargs)

        def done(note: str) -> str:
            log.info("✅ [%s] Done in %.1fs (%s)", clip_id, max(time.perf_counter() - began, 0.001), note)
            return self.output_path

        success, error = render(cmd)
        if success:
            took = max(time.perf_counter() - began, 0.001)
            return done(f"{self.output_duration / took:.1f}x real-time")
        if self.logo:
            log.warning("[%s] Retrying without logo...", clip_id)
            cmd = without_logo_cmd(cmd, self.logo, self.filter_graph(use_logo=False)[0])
            success, error = render(cmd, attempts=1)
            if success:
                return done("logo skipped")
        if self.encoder != "libx264":
            log.warning("[%s] %s failed; retrying with libx264...", clip_id, self.encoder)
            success, error = render(libx264_fallback_cmd(cmd), attempts=1)
            if success:
                return done("libx264 fallback")
        log.error("[%s] Export failed: %s", clip_id, error)
        return None


def export_clip(
    video_path: str,
    start: float,
    end: float,
    output_path: str,
    clip_id: str = "clip",
    transcript_segments: Optional[List[Dict]] = None,
    analysis: Optional[Dict] = None,
) -> Optional[str]:
    """Render one clip in its composition. None means dropped or failed (the log says why)."""
    cfg = load_config()
    try:
        start, end = float(start), float(end)
    except (TypeError, ValueError):
        log.error("[%s] Invalid timestamps: start=%r end=%r", clip_id, start, end)
        return None
    if end <= start:
        log.error("[%s] Invalid range: start=%.3f end=%.3f", clip_id, start, end)
        return None

    if analysis is None:
        analysis = analyze_clip(video_path, start, end,
                                transcript_segments=transcript_segments, clip_id=clip_id)
    if not isinstance(analysis, dict) or not isinstance(analysis.get("export_strategy"), dict):
        log.error("[%s] Invalid analysis; skipping.", clip_id)
        return None
    strategy = analysis["export_strategy"] = sanitize_strategy(analysis["export_strategy"])
    if strategy["should_drop"]:
        log.info("[%s] DROP — guest cam off or no face", clip_id)
        return None

    info = get_video_info(video_path)
    analysis["source_dimensions"] = {"width": info["width"], "height": info["height"]}
    from automation.compositions import COMPOSITIONS
    layout = COMPOSITIONS.get(analysis.get("composition", cfg.get("export", {}).get("composition")))
    renderer = layout.load_renderer() if layout else None
    if renderer:
        if not check_free_space(output_path, end - start):
            return None
        return renderer(video_path, start, end, output_path, analysis, transcript_segments, cfg)

    encoder = get_best_encoder()
    logo = _usable_logo(clip_id)
    has_audio = has_audio_stream(video_path)
    if not has_audio:
        log.warning("[%s] No audio stream; exporting silent video.", clip_id)
    options, captions_enabled, required_captions = caption_options(analysis)
    if required_captions and not transcript_segments:
        raise ValueError("Required captions have no word-timed speech evidence")

    clip = _ClipRender(video_path, output_path, clip_id, analysis, info["fps"], start, end,
                       _clip_speed(strategy, clip_id), encoder, logo, has_audio)
    from automation.edit_timeline import RetainedPart
    analysis["edit_timeline"] = [RetainedPart(start, end, clip.speed).to_dict()]
    if not check_free_space(output_path, clip.output_duration):
        return None

    output_file = Path(output_path)
    with tempfile.TemporaryDirectory(prefix="holo_captions_", ignore_cleanup_errors=True) as scratch:
        if captions_enabled and transcript_segments:
            clip.cards = _caption_cards(transcript_segments, start, end, Path(scratch),
                                        options, output_file, clip_id)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = clip.command()  # a graph that cannot be built is a bug, not a failed clip: let it raise
        try:
            return clip.run(cmd)
        except Exception as e:
            log.error("[%s] Export crash: %s", clip_id, e)
            return None


def _parse_time_to_seconds(time_val) -> float:
    if type(time_val) in (int, float):
        return float(time_val)
    if isinstance(time_val, str):
        try:
            parts = time_val.split(":")
            secs = 0.0
            for p in parts:
                secs = secs * 60 + float(p)
            return secs
        except ValueError as exc:
            raise ValueError("Invalid timestamp") from exc
    raise ValueError("Timestamp must be numeric or a timecode")


class ExportBatchError(RuntimeError):
    """A failed sibling cannot erase successfully encoded current-run outputs."""

    def __init__(self, failures, exported):
        super().__init__("Export batch incomplete: " + "; ".join(failures))
        # Keep the caller's (selection) order: sorting paths puts clip10 before clip2.
        self.exported = list(exported)
        self.failures = list(failures)


@dataclass
class _Batch:
    """What every clip of one export shares."""

    video_path: str
    out_dir: Path
    composition: Optional[str]
    gameplay_manifest: Optional[str]
    gameplay_library: Optional[object]
    transcript_segments: Optional[List[Dict]]
    errors: List[str] = field(default_factory=list)


def export_all(
    highlights,
    video_path: str,
    transcript_path: Optional[str] = None,
    generate_seo: bool = True,
    composition: Optional[str] = None,
    gameplay_manifest: Optional[str] = None,
) -> List[Path]:
    """Render every selected clip in parallel and package each one as soon as it is ready.

    Returns the clips in selection order. Raises ``ExportBatchError`` (which still carries
    the good clips) when fewer clips than selected could be exported.
    """
    cfg = load_config()
    composition = composition or cfg.get("export", {}).get("composition")
    gameplay_manifest, gameplay_library = _gameplay_inputs(composition, gameplay_manifest)
    selection_file = Path(highlights) if isinstance(highlights, (str, Path)) else None
    if selection_file is not None:
        import yaml
        highlights = yaml.safe_load(selection_file.read_text(encoding="utf-8")) or {}
    if not isinstance(highlights, dict):
        log.error("Invalid highlights: expected mapping, got %s", type(highlights).__name__)
        return []
    _check_clip_ids(highlights)
    if transcript_path is None:
        transcript_path = _default_transcript(video_path)
    transcript_segments = _load_transcript_segments(transcript_path)

    log.debug("Export batch starting")
    out_dir = Path(cfg["paths"]["shorts"]) / _new_export_batch_id()
    out_dir.mkdir(parents=True, exist_ok=True)
    if selection_file is not None:
        evidence = selection_file.with_suffix(".editorial.json")
        if evidence.exists():
            shutil.copyfile(evidence, out_dir / "editorial.json")

    seo_context = source_context() if generate_seo else {}
    batch = _Batch(video_path, out_dir, composition, gameplay_manifest, gameplay_library, transcript_segments)
    target = sum(info.get("role") != "reserve" for info in highlights.values() if isinstance(info, dict))
    ranges = _clip_ranges(batch, highlights)
    clips = _accepted_clips(batch, ranges)
    log.info("Pre-filter: %d/%d clips passed (degraded mode for dropped)", len(clips), len(ranges))
    if not clips:
        if batch.errors:
            _write_batch_failures(batch, "PARTIAL", [])
            raise ExportBatchError(batch.errors, [])
        log.warning("No clips passed pre-filter — nothing to export")
        return []

    exported = _render_and_package(batch, clips, target, generate_seo, seo_context)
    if len(exported) < target and not batch.errors:
        batch.errors.append(f"Pre-filter held {target-len(exported)} required clip(s)")
    if batch.errors:
        recovered = len(exported) >= target
        _write_batch_failures(batch, "RECOVERED" if recovered else "PARTIAL", exported)
        if not recovered:
            raise ExportBatchError(batch.errors, exported)
        log.warning("Export recovered with reviewed reserves; failed attempts retained in batch_failures.json")
    log.info("✨ Export complete: %d clips in %s", len(exported), out_dir)
    return exported


def _gameplay_inputs(composition: Optional[str], manifest: Optional[str]):
    """Check the layout name and load the gameplay recordings a split layout needs."""
    from automation.compositions import GAMEPLAY_COMPOSITIONS, KNOWN_COMPOSITIONS
    if composition and composition not in KNOWN_COMPOSITIONS:
        raise ValueError(f"Unknown composition: {composition}")
    if composition not in GAMEPLAY_COMPOSITIONS:
        if manifest:
            raise ValueError("Gameplay manifest requires a gameplay composition")
        return None, None
    from automation.cricket_gameplay import load_render_library
    from automation.gameplay_export import preflight_library
    manifest = manifest or load_config().get("export", {}).get("gameplay_manifest")
    if not manifest:
        raise ValueError("Gameplay manifest required before export")
    return manifest, preflight_library(load_render_library(manifest), composition)


def _check_clip_ids(highlights: Dict) -> None:
    """IDs become filenames, including sidecars. Reject unsafe names before any
    analysis, directory creation or writes (also on non-Windows test hosts)."""
    seen = set()
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    for clip_id, info in highlights.items():
        if not isinstance(info, dict):
            continue
        if (not isinstance(clip_id, str) or not clip_id or clip_id in (".", "..")
                or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in clip_id)
                or clip_id[-1] in ". " or clip_id.split(".")[0].upper() in reserved
                or clip_id.casefold() in seen):
            raise ValueError(f"Unsafe or colliding clip ID: {clip_id!r}")
        seen.add(clip_id.casefold())


def _default_transcript(video_path: str) -> Optional[str]:
    folder = Path(load_config()["paths"]["transcripts"])
    for candidate in (folder / f"{Path(video_path).stem}.json", folder / "video.json"):
        if candidate.exists():
            return str(candidate)
    return None


def _write_batch_failures(batch: _Batch, status: str, exported: List[Path]) -> None:
    from automation.artifacts import atomic_json
    atomic_json(batch.out_dir / "batch_failures.json",
                {"status": status, "errors": batch.errors, "exported": [str(path) for path in exported]})


def _clip_ranges(batch: _Batch, highlights: Dict) -> list:
    """``(clip_id, start, end, info)`` with a valid source range: primaries first, then reserves, by time."""
    items = []
    for clip_id, info in highlights.items():
        if not isinstance(info, dict):
            continue
        try:
            start = _parse_time_to_seconds(info.get("start_sec", info.get("start", 0.0)))
            end = _parse_time_to_seconds(info.get("end_sec", info.get("end", 0.0)))
            if not all(math.isfinite(t) for t in (start, end)) or start < 0 or end <= start:
                raise ValueError("expected finite 0 <= start < end")
        except (ValueError, TypeError, OverflowError) as exc:
            batch.errors.append(f"{clip_id}: invalid source range: {exc}")
            log.warning("[%s] Invalid source range: %s", clip_id, exc)
            continue
        items.append((clip_id, start, end, info))
    return sorted(items, key=lambda item: (item[3].get("role") == "reserve", item[1]))


def _accepted_clips(batch: _Batch, items: list) -> list:
    """Analyse every clip up front and drop the bad ones before any render.

    Three steps keep the result independent of thread timing (D1/D7):
      A. serial, input order: cheap holds (reserve review, gameplay coverage)
      B. analyze_clip on a small pool; a task never raises into the driver
      C. serial, input order: logs, errors and the accepted list are built from
         the collected results, so the reserve queue sees the same order.
    """
    holds = [_hold_before_analysis(batch, item) for item in items]
    to_analyse = [index for index, hold in enumerate(holds) if hold is None]
    outcomes = {}
    if to_analyse:
        with ThreadPoolExecutor(max_workers=min(ANALYSIS_WORKERS, len(to_analyse)),
                                thread_name_prefix="analyse") as pool:
            pending = [(index, pool.submit(_analyse, batch, items[index])) for index in to_analyse]
            for index, future in pending:  # collected by input index, not completion order
                outcomes[index] = future.result()

    accepted = []
    for index, (clip_id, start, end, info) in enumerate(items):
        if holds[index] is not None:
            warning, error = holds[index]
            log.warning("[%s] %s", clip_id, warning)
            if error:
                batch.errors.append(f"{clip_id}: {error}")
            continue
        analysis, failure = outcomes[index]
        if failure:
            # One failed detector must not erase siblings or prevent
            # already-reviewed reserve recovery.
            batch.errors.append(f"{clip_id}: analysis failed: {failure}")
            log.warning("[%s] Analysis held: %s", clip_id, failure)
            continue
        if _apply_clip_settings(batch, clip_id, info, analysis):
            accepted.append((clip_id, start, end, info, analysis))
    return accepted


def _hold_before_analysis(batch: _Batch, item: tuple) -> Optional[Tuple[str, Optional[str]]]:
    """``(warning, batch error or None)`` when the clip must not be analysed, else None."""
    _, start, end, info = item
    if info.get("role") == "reserve":
        from shorts_intelligence.completeness import completeness_value
        if (completeness_value({**info, "start": start, "end": end}) is not True
                or info.get("semantic_review") != "text_only"):
            return "Reserve held: missing/stale final completeness review", None
    if batch.gameplay_library is not None:
        from automation.cricket_gameplay import select_gameplay
        try:
            select_gameplay(batch.gameplay_library, end-start, "coverage-preflight")
        except ValueError as exc:
            # Preserve sibling successes and bounded, reviewed reserve
            # recovery, but reject this range before analysis/alignment/SEO.
            return f"Gameplay coverage held: {exc}", f"gameplay coverage preflight: {exc}"
    return None


def _analyse(batch: _Batch, item: tuple) -> Tuple[Optional[dict], Optional[str]]:
    clip_id, start, end, _ = item
    try:
        analysis = analyze_clip(batch.video_path, start, end,
                                transcript_segments=batch.transcript_segments, clip_id=clip_id)
        if not isinstance(analysis, dict):
            raise ValueError("expected an analysis object")
        return analysis, None
    except Exception as exc:  # per candidate, like rendering: report it, never raise
        return None, f"{type(exc).__name__}: {exc}"


def _apply_clip_settings(batch: _Batch, clip_id: str, info: dict, analysis: dict) -> bool:
    """Put the batch layout and the clip's own options into the analysis; False rejects the clip."""
    from automation.compositions import GAMEPLAY_COMPOSITIONS
    if batch.composition:
        analysis["composition"] = batch.composition
    if batch.composition in GAMEPLAY_COMPOSITIONS:
        analysis["gameplay_manifest"] = str(batch.gameplay_manifest)
    # Duration-compression speed from the clip YAML (interesting content
    # must complete within the target seconds) overrides the frame-analysis speed.
    strategy = analysis["export_strategy"] = merge_highlight_speed(analysis.get("export_strategy", {}), info)
    if strategy.get("should_drop", False):
        if strategy.get("hard_reject_reason"):
            log.info("[%s] PRE-FILTER hard reject: %s", clip_id, strategy["hard_reject_reason"])
            return False
        # Degraded mode: override to center crop instead of dropping
        log.info("[%s] PRE-FILTER layout=%s — trying degraded center-crop mode",
                 clip_id, analysis.get("layout", {}).get("layout_type", "unknown"))
        strategy.update(should_drop=False, layout_mode="solo")
        # No face position: forces center detection.
        analysis["layout"].update(layout_type="solo", face_in_frame=True, face_cx=None, face_cy=None)
    # Per-highlight opt-in; absent configuration leaves all existing exports unchanged.
    overlay = info.get("caption_overlay", {})
    if isinstance(overlay, dict) and overlay.get("enabled"):
        analysis["caption_overlay"] = overlay
    return True


def _render_clip(batch: _Batch, clip_id: str, start: float, end: float, info: dict, analysis: dict):
    """Render one clip with its evidence files; returns ``(path, info with the spoken text)``."""
    segments = info.get("speech_segments", batch.transcript_segments or [])
    asr_text = None  # the edit script: ASR words actually cut
    if info.get("source_identity") is not None:
        from automation.speech_alignment import _fingerprint
        from shorts_intelligence.completeness import completeness_value
        if (info["source_identity"] != _fingerprint(batch.video_path)
                or completeness_value({**info, "start": start, "end": end}) is not True):
            raise ValueError("Source or cut changed after editorial preflight; review is stale")
    _, _, required_captions = caption_options(analysis)
    if required_captions:
        segments, text, asr_text = spoken_words(
            batch.video_path, clip_id, start, end, segments, batch.transcript_segments, batch.out_dir)
        info = {**info, "text": text}
    path = export_clip(batch.video_path, start, end, str(batch.out_dir / f"{clip_id}.mp4"),
                       clip_id, transcript_segments=segments, analysis=analysis)
    if not path:
        return path, info
    if not Path(path).is_file() or Path(path).stat().st_size == 0:
        raise ValueError(f"{clip_id}: renderer returned missing or empty media")

    # Keep the rendered timeline intact. Transcript display gaps are not
    # verified silence and source times cannot trim a speed-adjusted output.
    # Future pause removal must be planned before rendering and shared by
    # audio, picture and captions through one source-to-output edit map.
    from automation.artifacts import atomic_json
    atomic_json(batch.out_dir / f"{clip_id}_edit.json", {
        "schema_version": 1, "source_path": str(Path(batch.video_path).resolve()),
        "source_start": start, "source_end": end,
        "complete_thought": info.get("complete_thought"),
        "completeness": info.get("completeness"),
        "semantic_review": info.get("semantic_review", "NOT CHECKED"),
        "beats": info.get("beats"),
        "timeline": analysis.get("edit_timeline", []),
        # The cut's ASR words (checked against _speech.json); display_text
        # is what captions and SEO used (see _text.json for its source).
        "text": info.get("text", "") if asr_text is None else asr_text,
        "display_text": info.get("text", ""),
        "active_crop": analysis.get("export_strategy", {}).get("active_crop"),
        "layout_type": analysis.get("layout", {}).get("layout_type"),
        "portrait_layout": analysis.get("portrait_layout"),
        "composition": batch.composition,
        "gameplay_layout": analysis.get("gameplay_layout"),
        "centre_layout": analysis.get("centre_layout"),
        "export_config": load_config().get("export", {}),
        "qc_status": "NOT CHECKED",
    })
    if not validate_av_sync(path, clip_id):
        raise ValueError(f"{clip_id}: encoded A/V timing failed or unavailable")
    return path, info


def _render_workers(clip_count: int) -> int:
    encoder = get_best_encoder()
    configured = int(load_config().get("export", {}).get("max_workers", 0) or 0)
    return max(1, min(configured if configured > 0 else 2 if encoder == "h264_nvenc" else 4, clip_count))


def _render_and_package(batch: _Batch, clips: list, target: int, generate_seo: bool, seo_context: dict) -> List[Path]:
    """Render in parallel. As each clip finishes, its SEO starts at once in its own pool."""
    workers = _render_workers(len(clips))
    log.info("Starting parallel export with %d workers", workers)
    with_seo = bool(generate_seo and seo_context)
    gate = llm_gate_plan(batch.out_dir, batch.video_path) if with_seo else None
    insta_pool = instagram_pool() if generate_seo else None
    exported, seo_tasks, insta_tasks = [], [], []  # exported: (selection rank, path)
    with ThreadPoolExecutor(max_workers=workers) as render_pool:
        seo_pool = ThreadPoolExecutor(max_workers=2) if with_seo else None  # 2 workers max (API rate limits)
        primaries = [clip for clip in clips if clip[3].get("role") != "reserve"]
        reserves = [clip for clip in clips if clip[3].get("role") == "reserve"]
        running = {render_pool.submit(_render_clip, batch, *clip): (number, clip[0])
                   for number, clip in enumerate(primaries, start=1)}
        # A bounded reserve queue: only already aligned/reviewed candidates,
        # never arbitrary backfill. Submit another only when a slot is missing.
        while running or (reserves and len(exported) < target):
            if not running:
                clip = reserves.pop(0)
                running[render_pool.submit(_render_clip, batch, *clip)] = (len(exported) + 1, clip[0])
            future = next(as_completed(running))
            number, clip_id = running.pop(future)
            try:
                path, info = future.result()
                if not path:
                    log.warning("[%d/%d] Export failed or dropped: %s", number, target, clip_id)
                    batch.errors.append(f"{clip_id}: render failed or held by quality checks")
                    continue
                exported.append((selection_rank(clip_id, info), Path(path)))
                log.info("[%d/%d] Exported: %s", number, target, clip_id)
                if seo_pool is not None:
                    seo_tasks.append((seo_pool.submit(seo_worker, clip_id, info, seo_context, gate),
                                      clip_id, info, time.monotonic()))
                if insta_pool is not None:
                    insta_tasks.append(insta_pool.submit(instagram_worker, clip_id, info, Path(path),
                                                         batch.out_dir, seo_context))
            except Exception as e:
                log.error("[%s] Export error: %s", clip_id, e)
                batch.errors.append(f"{clip_id}: {e}")

    try:
        if seo_tasks:
            batch.errors += collect_seo(seo_tasks, seo_context, gate, batch.out_dir)
    finally:
        if seo_pool is not None:
            seo_pool.shutdown(wait=False, cancel_futures=True)
    collect_instagram(insta_tasks)
    if insta_pool is not None:
        insta_pool.shutdown(wait=False)
    # D1: results follow selection order, not the order the renders finished in
    # (upload slots are handed out in this order).
    return [path for _, path in sorted(exported, key=lambda pair: pair[0])]
