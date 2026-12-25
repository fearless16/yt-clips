"""Per-clip SEO and Instagram work that starts as soon as a clip is rendered."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Optional

from utils.config import load_config
from utils.logger import get_logger

log = get_logger("export")


def instagram_worker(clip_id, info, video_path, out_dir, seo_context):
    """Publish one exported clip. All clips of a batch share ``out_dir``, so each keeps its state in its own folder."""
    try:
        from automation.instagram.runner import (
            process_instagram_for_clip,
            resolve_insta_transcript,
        )
        clip_dir = Path(out_dir) / "instagram" / str(clip_id)
        transcript = resolve_insta_transcript(clip_dir, info)
        media_id = process_instagram_for_clip(
            clip_dir=clip_dir,
            transcript=transcript,
            video_title=(seo_context or {}).get("video_title", ""),
            video_description=(seo_context or {}).get("video_description", ""),
            video_path=video_path,
        )
        if media_id:
            log.info("📲 Instagram Reel live: %s (%s)", clip_id, media_id)
        return media_id
    except Exception as e:
        log.error("📲 Instagram worker failed for %s: %s", clip_id, e)
        return None


def seo_worker(clip_id: str, info: dict, ctx: dict, gate: Optional[dict] = None) -> dict:
    """Build metadata only; the export thread decides whether to persist it.

    ``gate`` (from ``llm_gate_plan``) routes this clip's LLM calls through the
    single-slot gate: served by (priority, clip order), budget from dequeue,
    seeded and cached. ``None`` keeps the original ungated call.
    """
    from automation.beats import cover_craving
    from automation.seo.seo import build_metadata
    args = (clip_id, info.get("text", ""), ctx.get("video_title", ""), ctx.get("video_description", ""))
    extra = {"craving": cover_craving(info)} if cover_craving(info) else {}
    if not gate:
        return build_metadata(*args, **extra)
    from utils import llm_gate
    seed = gate["seed"] if gate.get("seed") is not None else llm_gate.derive_seed(
        gate.get("fingerprint"), clip_id, "seo")
    with llm_gate.scope(priority=llm_gate.PRIORITY_SEO, order=(selection_rank(clip_id, info), "seo"),
                        seed=seed, temperature=gate.get("temperature"), budget_s=gate.get("budget_s"),
                        total_s=gate.get("budget_s"),
                        cache_dir=gate.get("cache_dir") if gate.get("cache") else None,
                        label=f"seo:{clip_id}") as sc:
        meta = build_metadata(*args, **extra)
    meta["llm_gate"] = sc.evidence()  # the seed that was sent, recorded with the result
    return meta


def llm_gate_plan(out_dir: Path, video_path: str) -> Optional[dict]:
    """ai.llm_gate -> the plan handed to ``seo_worker``; None when disabled (old path)."""
    from utils import llm_gate
    settings = llm_gate.settings(load_config().get("ai"))
    if not settings["enabled"]:
        return None
    try:
        from automation.speech_alignment import _fingerprint
        fingerprint = _fingerprint(video_path)
    except Exception:  # fingerprint only seeds sampling; never block packaging on it
        fingerprint = [str(video_path)]
    fixed = settings.get("seed")
    return {
        "seed": fixed if isinstance(fixed, int) and not isinstance(fixed, bool) else None,
        "temperature": float(settings["temperature"]) if settings.get("temperature") is not None else None,
        "cache": bool(settings["cache"]), "cache_dir": out_dir / str(settings["cache_dir"]),
        "budget_s": seo_budget_seconds(), "fingerprint": fingerprint,
    }


def selection_rank(clip_id: str, info: Optional[dict] = None) -> tuple:
    """Stable selection order: primaries before reserves, then natural id order.

    Selection writes clip1..clipN best-first, but yaml.dump sorts the keys, so
    the file order (clip1, clip10, clip2) is not the selection order. Export
    completion order is timing, never content (determinism rule D1).
    """
    import re
    reserve = isinstance(info, dict) and info.get("role") == "reserve"
    natural = tuple(int(part) if part.isdigit() else part.casefold()
                    for part in re.split(r"(\d+)", str(clip_id)))
    return (reserve, natural)


def seo_budget_seconds() -> float:
    """Per-clip ceiling: four bounded provider calls (write + check, one retry) plus slack (never batch-wide)."""
    per_call = float(load_config().get("seo", {}).get("clip_timeout_seconds", 90))
    return 4 * max(10.0, per_call) + 30.0


def source_context() -> dict:
    """Title, description and scorecard of the stream, read once per batch.

    Current search/match research is intentionally done per clip, from that clip's transcript.
    """
    input_dir = Path(load_config()["paths"]["input"])
    try:
        meta = {}
        meta_file = input_dir / "video_metadata.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        context = {
            "video_title": meta.get("title", ""),
            "video_description": meta.get("description", ""),
            "scorecard": _match_context(input_dir / "match_context.json"),
            "live_stream_url": meta.get("live_stream_url", ""),
        }
        log.debug("Source context loaded for per-clip SEO research.")
        return context
    except Exception as e:
        log.warning("Could not load trend context: %s", e)
        return {}


def _match_context(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        match = json.loads(path.read_text(encoding="utf-8"))
        return (
            f"Tournament: {match.get('tournament', '')}\n"
            f"Match: {match.get('match', '')}\n"
            f"Teams: {', '.join(match.get('teams', []))}\n"
            f"Result: {match.get('result', '')}\n"
            f"Key Players: {', '.join(f'{k}: {v}' for k, v in match.get('key_players', {}).items())}\n"
            f"Highlights: {', '.join(match.get('highlights', []))}\n"
            f"Venue: {match.get('venue', '')}"
        )
    except Exception as exc:
        log.warning("Could not load local match context: %s", exc)
        return ""


def instagram_pool() -> Optional[ThreadPoolExecutor]:
    """IG fan-out pool: None unless config enables it and env allows.

    YT_CLIPS_INSTA_DRYRUN=1 forces enablement (dry_run gate).
    """
    if load_config().get("release_review", {}).get("required", False):
        log.info("Instagram fan-out held: pilot packages require completed owner review")
        return None
    if os.environ.get("YT_CLIPS_SKIP_INSTAGRAM") == "1":
        return None
    if os.environ.get("YT_CLIPS_INSTA_DRYRUN") != "1":
        try:
            if not ((load_config() or {}).get("instagram") or {}).get("enabled", False):
                return None
        except Exception:
            return None
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="insta")


def collect_instagram(futures: list) -> None:
    if futures:
        log.info("📲 Waiting for %d Instagram tasks...", len(futures))
    for future in futures:
        try:
            future.result(timeout=1200)
        except Exception as e:
            log.error("Instagram task error: %s", e)


def collect_seo(tasks: list, context: dict, gate: Optional[dict], out_dir: Path) -> list[str]:
    """Write each clip's metadata; return the clips whose metadata could not be written.

    ``tasks`` holds ``(future, clip_id, info, submitted_at)``. Packaging is per clip: a slow or
    failed provider call degrades only that clip to template packaging (owner review), never
    its siblings (C4/A2).
    """
    from automation.seo.seo import write_metadata
    budget, gate_cap, errors = seo_budget_seconds(), 0.0, []
    log.info("Waiting for %d SEO tasks (per-clip budget %.0fs%s)...", len(tasks), budget,
             ", gated: counted from dequeue" if gate else "")
    if gate:
        # Gated requests are bounded by their own HTTP timeout once they leave
        # the queue, so no per-clip deadline from submit exists. This cap only
        # stops a hang outside the HTTP call: every clip to its full budget, and as much again for the edit
        # plan and caption calls that take the same slot in between.
        gate_cap = len(tasks) * 2 * budget + 30.0
        wait([task[0] for task in tasks], timeout=gate_cap)
        tasks = sorted(tasks, key=lambda task: selection_rank(task[1], task[2]))
    for future, clip_id, info, submitted in tasks:
        try:
            if gate and not future.done():
                raise TimeoutError(f"SEO queue did not drain within {gate_cap:.0f}s")
            meta = future.result(timeout=None if gate else max(1.0, submitted + budget - time.monotonic()))
        except Exception as exc:  # timeout or worker crash: this clip only
            future.cancel()
            reason = f"{type(exc).__name__}: {str(exc) or 'packaging exceeded per-clip budget'}"
            log.warning("[%s] SEO degraded to template: %s", clip_id, reason)
            meta = _template(info, context, reason)
        try:
            write_metadata(out_dir, clip_id, meta)
            log.info("SEO done (%s): %s", meta.get("seo_method"), clip_id)
        except (OSError, ValueError) as exc:
            errors.append(f"{clip_id}: could not write metadata: {exc}")
    return errors


def _template(info: dict, context: dict, reason: str) -> dict:
    from automation.seo.seo import template_metadata
    from automation.beats import cover_craving
    inputs = {"transcript": info.get("text", ""), "video_title": context.get("video_title", ""),
              "video_description": context.get("video_description", "")}
    meta = {**template_metadata(*inputs.values()), "seo_method": "template", "seo_error": reason,
            "metadata_valid": True, "seo_inputs": inputs}
    if cover_craving(info):  # retry_failed_seo rebuilds from seo_inputs: the cover keeps its question
        inputs["craving"] = cover_craving(info)
    return meta
