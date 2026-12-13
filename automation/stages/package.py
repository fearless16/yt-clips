"""Stage 7: check the rendered clips and give each one metadata, a cover and a review."""

from __future__ import annotations

import json
from pathlib import Path

from automation.artifacts import read_metadata
from automation.stages.state import RunState, log
from utils.logger import log_skipped, run_phase


def check_delivery_quality(run: RunState) -> None:
    result = run.result
    if not run.cfg.get("delivery_qc", {}).get("enabled", False):
        return
    from automation.delivery_qc import check_delivery
    passed = []
    for clip in result.exported:
        expected_duration = None
        try:
            edit = json.loads(clip.with_name(f"{clip.stem}_edit.json").read_text(encoding="utf-8"))
            expected_duration = sum(part["output_end"] - part["output_start"] for part in edit["timeline"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        qc = check_delivery(clip, expected_duration)
        if qc["status"] == "PASS":
            passed.append(clip)
        else:
            # Quarantine this clip only; siblings continue (cancer register C5).
            result.failures.append(f"delivery_qc {clip.name}: {'; '.join(qc['errors'])}")
            result.release_held += 1
    result.exported = passed


def complete_metadata(run: RunState) -> None:
    """Upgrade template packaging / legacy failure markers once, before covers, review and
    scheduling. A marker still invalidates metadata under --skip-seo."""
    result = run.result
    if not result.exported:
        return
    if not run.options.skip_seo:
        from automation.seo.seo import retry_failed_seo
        for directory in sorted({p.parent for p in result.exported}):
            try:
                # Templates written moments ago by this run would only repeat the outage.
                retry_failed_seo(str(directory), include_templates=run.options.skip_export)
            except Exception as exc:
                result.failures.append(f"seo_retry: {type(exc).__name__}: {exc}")
    result.seo_generated = sum(read_metadata(p) is not None for p in result.exported)


def make_thumbnails(run: RunState) -> None:
    result = run.result
    if not result.exported:
        return
    if not run.cfg.get("thumbnail", {}).get("enabled", True):
        log_skipped(log, "Thumbnails", "thumbnails", run.run_id, "disabled in config")
        return
    try:
        with run_phase(log, "stage 7b Thumbnails", "thumbnails", run_id=run.run_id) as ph:
            from thumbnail import process_all_thumbnails
            for directory in sorted({clip.parent for clip in result.exported}):
                batch = process_all_thumbnails(str(directory))
                result.thumbnails_generated += len(batch.generated)
                result.thumbnails_preserved += len(batch.preserved)
                for failure in batch.failures:
                    result.failures.append(f"stage7b: {failure}")
                    log.error("[stage7b] %s", failure)
            ph.set(generated=result.thumbnails_generated, preserved=result.thumbnails_preserved,
                   failures=sum(failure.startswith("stage7b:") for failure in result.failures))
            if ph.metadata["failures"]:
                ph.outcome("partial", reason="one or more covers failed")
    except Exception as exc:
        result.failures.append(f"stage7b: {exc}")


def prepare_reviews(run: RunState) -> None:
    """Build/refresh machine-verified reviews; auto mode approves clean clips."""
    review_cfg = run.cfg.get("release_review", {})
    if not review_cfg.get("required", False):
        return
    from concurrent.futures import ThreadPoolExecutor
    from automation.release_review import prepare_review
    mode = review_cfg.get("mode", "manual")
    reviewable = [clip for clip in run.result.exported if read_metadata(clip) is not None]

    def prepare_one(clip):
        # IO-bound and clip-local: prepare_review reads this clip's sidecars and
        # the shared (read-only) source/library, and writes only this clip's
        # *_review.json and its own .review-archive entries. The source hash is
        # memoised, so the first task hashes it once for all of them.
        try:
            prepare_review(clip, Path(run.video_path), mode=mode)
            return None
        except Exception as exc:  # Held(reason): never raise into the pool driver
            return f"{type(exc).__name__}: {exc}"

    if reviewable:
        with ThreadPoolExecutor(max_workers=min(4, len(reviewable)), thread_name_prefix="review") as pool:
            held = list(pool.map(prepare_one, reviewable))  # input order
        for clip, reason in zip(reviewable, held):
            if reason:
                log.warning("Review unavailable for %s: %s", clip.name, reason)
