"""Acceptance checks on what a dry run actually wrote.

A success log, a counter or an LLM attestation never satisfies one of these:
each check reads the artifacts back and compares them with each other.
"""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("dry_run")


REQUIRED_CONFIG_KEYS = [
    ("ai", "retry_base_delay_seconds"),
    ("ai", "retry_max_delay_seconds"),
    ("youtube", "upload_chunk_size_mb"),
]


def validate_config(cfg: dict) -> list[tuple]:
    """(dotted key, present, value) for every key the pipeline cannot run without."""
    results = []
    for path in REQUIRED_CONFIG_KEYS:
        node, present = cfg, True
        for part in path:
            present = isinstance(node, dict) and part in node
            node = node[part] if present else None
            if not present:
                break
        results.append((".".join(path), present, node))
    return results


@dataclass
class DryRunResult:
    run_id: str = ""
    exported: list = field(default_factory=list)
    uploaded_count: int = 0
    selected_clips: int = 0
    seo_generated: int = 0
    transcript_source: str = "none"
    failures: list = field(default_factory=list)
    total_seconds: float = 0.0


def check_counts(result: DryRunResult, *, with_seo: bool) -> None:
    """Every selected clip was exported, and every export has real LLM metadata."""
    from automation.artifacts import read_metadata
    if not result.exported:
        result.failures.append("acceptance: expected fixture exports, produced zero")
    if len(result.exported) != result.selected_clips:
        result.failures.append("acceptance: selected/exported count mismatch")
    if not with_seo:
        return
    if result.seo_generated != len(result.exported):
        result.failures.append("acceptance: exported/valid metadata count mismatch")
    templated = [Path(c).stem for c in result.exported
                 if (read_metadata(Path(c)) or {}).get("seo_method") != "llm"]
    if templated:
        result.failures.append(f"acceptance: SEO fell back to template for {templated}")


def check_covers(result: DryRunResult, pipeline_result, cfg: dict) -> dict:
    """Count cover files. Missing metadata is reported by check_counts, not again here."""
    from automation.artifacts import read_metadata
    clips = []
    if cfg.get("thumbnail", {}).get("enabled", True):
        clips = [Path(clip) for clip in result.exported if read_metadata(Path(clip)) is not None]
    covers = {clip.name: clip.with_name(f"{clip.stem}_thumb.jpg") for clip in clips}
    missing = [name for name, cover in covers.items() if not cover.is_file() or cover.stat().st_size == 0]
    if missing:
        result.failures.append("acceptance: missing thumbnails: " + ", ".join(missing))
    return {
        "thumbnails_expected": len(clips),
        "thumbnails_generated": getattr(pipeline_result, "thumbnails_generated", 0),
        "thumbnails_preserved": getattr(pipeline_result, "thumbnails_preserved", 0),
        "thumbnails_missing": len(missing),
    }


def check_clips(result: DryRunResult, cfg: dict, *, with_seo: bool) -> dict:
    """Verify word evidence, final edit ranges and layout evidence of every export."""
    from automation.compositions import CENTRE_COMPOSITION, STADIUM_COMPOSITION
    composition = cfg["export"].get("composition")
    passed = Counter()
    for clip in result.exported:
        try:
            edit = _check_speech(clip)
            passed["word_aligned"] += 1
            if _is_face_safe_portrait(edit, cfg):
                passed["portrait"] += 1
            if composition == STADIUM_COMPOSITION:
                _check_stadium(clip, edit, with_seo=with_seo)
                passed["stadium"] += 1
            if composition == CENTRE_COMPOSITION:
                _check_centre(clip, edit, cfg)
                passed["centre"] += 1
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result.failures.append(f"acceptance: word alignment {clip.name}: {exc}")
    return {f"{name}_exports": passed[name] for name in ("word_aligned", "portrait", "stadium", "centre")}


def _sidecar(clip: Path, suffix: str) -> dict:
    return json.loads(clip.with_name(clip.stem + suffix).read_text(encoding="utf-8"))


def _check_speech(clip: Path) -> dict:
    from automation.speech_alignment import alignment_issues, words_in_range
    speech, edit = _sidecar(clip, "_speech.json"), _sidecar(clip, "_edit.json")
    start, end = speech["source_range"]
    if alignment_issues(speech["segments"], start, end):
        raise ValueError("invalid source word evidence")
    if [edit["source_start"], edit["source_end"]] != [start, end]:
        raise ValueError("speech/edit ranges disagree")
    retained = " ".join(str(w["word"]).strip() for w in words_in_range(speech["segments"], start, end))
    if edit["text"] != retained:
        raise ValueError("edit script is not retained speech")
    return edit


def _is_face_safe_portrait(edit: dict, cfg: dict) -> bool:
    layout = edit.get("portrait_layout")
    return (isinstance(layout, dict) and layout["picture_width"] == cfg["export"]["width"]
            and layout["face_bottom"] + 60 <= layout["caption_top"])


def _check_stadium(clip: Path, edit: dict, *, with_seo: bool) -> None:
    from automation.artifacts import read_metadata
    from automation.compositions import STADIUM_COMPOSITION
    from automation.cricket_gameplay import credit_text, sha256
    from automation.stadium_layout import FONT_HASH, GAMEPLAY, HOST, OVERLAY_HASH
    gameplay = _sidecar(clip, "_gameplay.json")
    if (edit.get("composition") != STADIUM_COMPOSITION
            or gameplay["media_sha256"] != sha256(clip)
            or gameplay["top"] != HOST or gameplay["bottom"] != GAMEPLAY
            or gameplay["caption_style"] != "stadium-reference-v1"
            or gameplay["design_assets"]["overlay"]["sha256"] != OVERLAY_HASH
            or gameplay["design_assets"]["font"]["sha256"] != FONT_HASH
            or gameplay["gameplay_crop"] != gameplay["selection"]["asset"]["crop"]):
        raise ValueError("stadium layout/crop/asset evidence mismatch")
    if with_seo and credit_text(gameplay["selection"]) not in read_metadata(clip).get("description", ""):
        raise ValueError("gameplay attribution missing after SEO")


def _check_centre(clip: Path, edit: dict, cfg: dict) -> None:
    from automation import centre_export
    from automation.cricket_gameplay import sha256
    layout = _sidecar(clip, centre_export.SIDECAR)
    if (edit.get("composition") != centre_export.COMPOSITION
            or layout["composition"] != centre_export.COMPOSITION
            or layout["media_sha256"] != sha256(clip)
            or layout["frame"] != centre_export.FRAME
            or layout["caption_style"] != centre_export.caption_style(cfg["export"])
            or edit.get("gameplay_layout") is not None
            or clip.with_name(f"{clip.stem}_gameplay.json").exists()):
        raise ValueError("centred 16:9 layout evidence mismatch or gameplay leaked in")


def count_ai_requests(requests: list) -> dict:
    """How many requests asked for high thinking, and how many were a boundary review."""
    cloud_thinking = {"thinking": {"type": "enabled"}}
    return {  # a local request also carries sampling (top_k) and a thinking budget beside the switch
        "editorial_high_requests": sum(
            (r["extra_body"] or {}).get("chat_template_kwargs") == {"enable_thinking": True}
            or (r["reasoning_effort"] == "high" and r["extra_body"] == cloud_thinking) for r in requests),
        "boundary_review_requests": sum(r.get("stage") == "boundary_review" for r in requests),
    }


def check_editorial(result: DryRunResult, validation: dict, composition: str | None) -> None:
    """The configured layout was used, and selection went through every LLM review."""
    from automation.compositions import (CENTRE_COMPOSITION, PORTRAIT_COMPOSITION,
                                             STADIUM_COMPOSITION)
    layouts = {
        PORTRAIT_COMPOSITION: ("portrait_exports", "did not use full-width face-safe portrait layout"),
        STADIUM_COMPOSITION: ("stadium_exports", "did not use approved stadium layout and gameplay evidence"),
        CENTRE_COMPOSITION: ("centre_exports", "did not use the centred 16:9 layout"),
    }
    if composition in layouts:
        counter, problem = layouts[composition]
        if validation[counter] != len(result.exported):
            result.failures.append(f"acceptance: fixture exports {problem}")
    if not 2 <= len(result.exported) <= 3:
        result.failures.append("acceptance: fixture must produce 2-3 complete drafts")
    if validation["editorial_high_requests"] < 2:
        result.failures.append("acceptance: discovery and final review did not use explicit high thinking")
    if validation["boundary_review_requests"] < 1:
        result.failures.append("acceptance: fixture phrase mismatch did not exercise word-ID boundary review")


def check_transcript_correction(url: str) -> dict:
    """The fixture says "coaly"; name correction must have turned it into Kohli."""
    answer = {"transcript_phase_ran": False, "transcript_corrected": False,
              "transcript_before": "", "transcript_after": ""}
    try:
        from automation.transcript import TRANSCRIPT_CACHE
        from utils.transcript_postproc import correct_segments
        segments = (TRANSCRIPT_CACHE.get(Path(url).stem or url) or {}).get("segments") or []
        if len(segments) >= 2:
            before = segments[1]["text"]
            after = correct_segments(segments)[0][1]["text"]
            answer.update(transcript_phase_ran=True, transcript_before=before, transcript_after=after,
                          transcript_corrected="Kohli" in after and "coaly" not in after.lower())
    except Exception as exc:
        log.warning("Transcript validation skipped: %s", exc)
    return answer


def read_stage_records(lines: str, run_id: str) -> dict:
    """Stages this run logged, from the captured structured log."""
    records = []
    for line in lines.splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    mine = [r for r in records if r.get("run_id") == run_id]
    return {
        "struct_records": len(records),
        "logged_stages": sorted({r["stage"] for r in mine if r.get("stage") and r.get("status") != "skipped"}),
        "skipped_stages": sorted({r.get("stage") for r in mine if r.get("status") == "skipped"}),
    }
