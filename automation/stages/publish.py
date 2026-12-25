"""Stage 8: copy the batch to Drive and upload the approved clips to YouTube."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from automation.artifacts import read_metadata
from automation.stages.state import RunState, log
from utils.logger import log_skipped, run_phase


def sync_exports(run: RunState) -> None:
    exported = run.result.exported
    if not exported:
        return
    if not run.options.wants_sync:
        log_skipped(log, "Drive sync", "sync", run.run_id, "sync not requested or explicitly skipped")
        return
    try:
        with run_phase(log, "stage 8a Sync", "sync", run_id=run.run_id):
            from sync import sync_to_drive
            sync_to_drive(folder_path=str(exported[0].parent))
    except Exception as exc:
        run.result.failures.append(f"stage8a: {exc}")


def should_upload(*, auto_upload: bool, has_auth: bool) -> bool:
    """Require both explicit user intent and usable YouTube credentials."""
    return bool(auto_upload and has_auth)


def upload_clips(run: RunState) -> None:
    result, auto_upload = run.result, run.options.auto_upload
    if not result.exported:
        return
    # Upload authenticates with the OAuth token only; cookies.txt is for downloads.
    if not should_upload(auto_upload=auto_upload, has_auth=Path("yt_channel_token.json").exists()):
        log_skipped(log, "YouTube upload", "upload", run.run_id,
                    "no auth: yt_channel_token.json is missing (run: python setup_auth.py)" if auto_upload
                    else "--upload was not requested")
        return
    try:
        with run_phase(log, "stage 8b Upload", "upload", run_id=run.run_id) as ph:
            import upload  # noqa: F401  (fail here, before any slot is reserved)
            eligible = _eligible_clips(run)
            privacy = run.cfg.get("youtube", {}).get("privacy_status", "scheduled")
            schedule = run.options.auto_schedule
            if privacy == "scheduled" and not schedule:
                log.info("privacy_status is 'scheduled', auto-enabling scheduling")
                schedule = True
            slots = _publish_slots(run, eligible) if schedule else {}
            skipped = _upload_each(run, eligible, "scheduled" if schedule else privacy, slots)
            ph.set(uploaded=result.uploaded_count, skipped_no_meta=skipped)
            failures = sum(failure.startswith("stage8b") for failure in result.failures)
            if failures:
                ph.outcome("partial", failures=failures)
    except Exception as exc:
        result.failures.append(f"stage8b: {exc}")


def _eligible_clips(run: RunState) -> list[Path]:
    """Clips with valid metadata, a cover and, when required, a READY release review."""
    from automation.youtube_delivery import cover_problem, receipt_path
    result, eligible = run.result, []
    review_required = run.cfg.get("release_review", {}).get("required", False)
    for clip in result.exported:
        if read_metadata(clip) is None:
            result.failures.append(f"stage8b {clip.name}: {_metadata_error(clip)}")
            continue
        problem = None if receipt_path(clip).exists() else cover_problem(clip, run.cfg)
        if problem:                                     # before a publish slot is reserved for it
            result.release_held += 1
            result.failures.append(f"stage8b {clip.name}: {problem}")
            continue
        if review_required:
            from automation.release_review import release_status
            status, reasons = release_status(clip)
            if status != "READY":
                result.release_held += 1
                result.failures.append(f"stage8b {clip.name}: {status}: {'; '.join(reasons)}")
                continue
        result.release_ready += 1
        eligible.append(clip)
    return eligible


def _metadata_error(clip: Path) -> str:
    error = "missing, invalid or failed SEO metadata"
    marker = clip.with_name(f"{clip.stem}_seo_failed.json")
    try:
        if marker.exists():
            error = json.loads(marker.read_text(encoding="utf-8")).get("error") or error
    except (OSError, ValueError, AttributeError):
        pass
    return error


def _publish_slots(run: RunState, eligible: list[Path]) -> dict[str, datetime]:
    from automation.youtube_delivery import wants_slot
    from scheduler import assign_clips_to_slots, occupied_publish_times

    schedule_cfg = run.cfg.get("upload_schedule", {})
    # Existing deliveries already have an authorized slot. Do not feed them a newly
    # jittered time on every retry; the uploader must validate/reuse (or hold) its receipt.
    # A private video whose slot passed while it waited does get a new one (C7b).
    new_deliveries = [clip for clip in eligible if wants_slot(clip)]
    # Selection order is already best-first; slots are spaced against every stream's
    # reservations (shorts_root), so no time is taken twice (scheduler.generate_schedule).
    assignments = assign_clips_to_slots(
        clips=[p.stem for p in new_deliveries],
        interval_hours=schedule_cfg.get(
            "interval_hours", run.cfg.get("youtube", {}).get("schedule_interval_hours", 1)),
        schedule_config=schedule_cfg,
        occupied=occupied_publish_times(run.shorts_root),
    ) if new_deliveries else []
    log.info("Schedule generated for %d clips", len(assignments))
    return dict(assignments)


def _upload_each(run: RunState, eligible: list[Path], privacy: str, slots: dict[str, datetime]) -> int:
    """Upload in order; return how many clips had no metadata file left."""
    from scheduler import format_for_youtube
    from upload import upload_video

    result, skipped = run.result, 0
    for index, clip in enumerate(eligible):
        metadata = clip.with_name(f"{clip.stem}_metadata.json")
        if not metadata.exists():
            skipped += 1
            log.warning("No metadata for %s — skipping upload", clip.name)
            continue
        slot = slots.get(clip.stem)
        try:
            video_id = upload_video(str(clip), str(metadata), privacy=privacy,
                                    publish_at=format_for_youtube(slot) if slot else None)
            if not isinstance(video_id, str) or not video_id.strip():
                raise RuntimeError("upload returned no video ID (see upload log for cause)")
            result.uploaded_count += 1
            try:
                from shorts_intelligence.bridge import record_upload
                record_upload(run.cfg, f"{clip.parent.name}/{clip.stem}", video_id)
            except Exception as exc:
                log.warning("[shorts_intelligence] upload link failed: %s", exc)
        except Exception as exc:
            log.error("Upload failed for %s: %s", clip.name, exc, exc_info=True)
            result.failures.append(f"stage8b {clip.name}: {exc}")
            if getattr(exc, "stop_batch", False):
                # Quota/auth refusals repeat for every clip; stop calling the API.
                pending = eligible[index + 1:]
                if pending:
                    result.failures.append("stage8b: upload loop stopped; still pending: "
                                           + ", ".join(p.name for p in pending))
                break
    return skipped
