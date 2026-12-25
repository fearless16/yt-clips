"""orchestrator.py — runs the pipeline: one function per stage, in the order of STAGES.

The stages live in ``automation/stages/``. This module owns the order, the
configuration of a run and the one report every exit path ends with.

Usage::

    from automation.orchestrator import run

    result = run(url="https://youtu.be/...", auto_sync=True, auto_upload=True)
"""

from __future__ import annotations

import logging
import time
from functools import wraps
from inspect import signature

from automation.stages import export, finish, ingest, package, preflight, publish, select
from automation.stages.state import PipelineResult, RunOptions, RunState, log
from utils.config import load_config

STAGES = (
    preflight.check_options,
    preflight.check_layout_assets,
    preflight.learn_and_stop,
    preflight.start_local_llm,
    ingest.pull_from_drive,
    ingest.download_source,
    ingest.transcribe_source,
    select.select_clips,
    export.export_clips,
    package.check_delivery_quality,
    export.remember_moments,
    package.complete_metadata,
    package.make_thumbnails,
    package.prepare_reviews,
    publish.sync_exports,
    publish.upload_clips,
    finish.warn_stale_analytics,
    finish.back_up_database,
)


def _result_status(result: PipelineResult, *, upload_requested: bool = False) -> str:
    if result.selection_status == "REVIEW_REQUIRED":
        return "review"
    if result.failures:
        return "partial" if result.exported else "failed"
    if result.release_held:
        return "review"
    if upload_requested and result.exported and result.uploaded_count < len(result.exported):
        return "partial"
    return "ok" if result.exported else "empty"


def _report_run(function):
    """Finalize every exit path, including early aborts, after phases close."""
    call_signature = signature(function)

    @wraps(function)
    def reported(*args, **kwargs):
        started = time.monotonic()
        options = call_signature.bind(*args, **kwargs)
        options.apply_defaults()
        events = []

        class StageCollector(logging.Handler):
            def emit(self, record):
                if (getattr(record, "stage", None) not in (None, "pipeline")
                        and getattr(record, "status", None) not in (None, "start")):
                    events.append({key: getattr(record, key, None) for key in
                                   ("run_id", "stage", "phase", "status", "duration_ms", "metadata")})

        collector = StageCollector()
        log.addHandler(collector)
        try:
            result = function(*args, **kwargs)
        except (Exception, KeyboardInterrupt) as exc:
            log.error("[EXIT] pipeline interrupted: %s", exc, extra={
                "stage": "pipeline", "status": "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                "duration_ms": int((time.monotonic() - started) * 1000),
                "metadata": {"failures": [str(exc) or type(exc).__name__]},
            })
            raise
        finally:
            log.removeHandler(collector)
            collector.close()
            # Free the ~35 GB model on every exit path, aborts and crashes too.
            try:
                from utils import local_llm
                local_llm.release(load_config())
            except Exception as exc:  # never hide the run's own error
                log.warning("Could not release the local LLM: %s", exc)
        result.total_seconds = time.monotonic() - started
        result.stage_results = [event for event in events if event["run_id"] == result.run_id]
        config = load_config()
        editorial = config.get("clip_selection", {}).get("editorial", {})
        if (not options.arguments["learn_only"]
                and not options.arguments["skip_highlight"] and not options.arguments["skip_export"]
                and not result.failures):
            target = min(int(editorial.get("target_min", 2)),
                         int(config.get("clip_selection", {}).get("max_selected", 3)))
            count = len(result.exported)
            from automation.compositions import GAMEPLAY_COMPOSITIONS
            if (options.arguments.get("composition") or config.get("export", {}).get("composition")) in GAMEPLAY_COMPOSITIONS:
                from automation.cricket_gameplay import count_distinct_exports
                count = count_distinct_exports(result.exported)
            # A shortfall is a quality signal, not a failed run: one good clip still ships.
            # Zero publishable candidates is an honest empty run; drafts that all
            # failed to export is a real failure.
            if count == 0 and result.selected_clips:
                result.failures.append(f"editorial_target: 0 of {result.selected_clips} drafts exported; target {target}")
            elif count < target:
                log.warning("editorial_target: %d/%d exports/distinct moments", count, target)
        status = "ok" if options.arguments["learn_only"] and not result.failures else _result_status(
            result, upload_requested=options.arguments["auto_upload"])
        metadata = {
            "exported": len(result.exported), "uploaded": result.uploaded_count,
            "selected": result.selected_clips, "candidates": result.candidate_count,
            "rejected": result.rejected_clips, "selection_status": result.selection_status,
            "seo_generated": result.seo_generated, "thumbnails_generated": result.thumbnails_generated,
            "thumbnails_preserved": result.thumbnails_preserved,
            "transcript_source": result.transcript_source, "failures": result.failures,
            "clips": finish.clip_rows(result.exported),
            "output_dirs": sorted({str(clip.parent) for clip in result.exported}),
            "log_file": config.get("logging", {}).get("log_file", "logs/pipeline.log"),
            "review_required": config.get("release_review", {}).get("required", False),
            "upload_requested": options.arguments["auto_upload"],
            "stages": result.stage_results,
        }
        log.log(logging.INFO if status == "ok" else logging.WARNING,
                "[EXIT] pipeline run_id=%s status=%s exported=%d uploaded=%d failures=%d elapsed=%.1fs",
                result.run_id, status, len(result.exported), result.uploaded_count,
                len(result.failures), result.total_seconds, extra={
                    "stage": "pipeline", "phase": "Pipeline", "status": status,
                    "run_id": result.run_id, "duration_ms": int(result.total_seconds * 1000),
                    "metadata": metadata,
                })
        return result
    return reported


@_report_run
def run(
    url: str,
    skip_download: bool = False,
    skip_transcribe: bool = False,
    skip_highlight: bool = False,
    skip_export: bool = False,
    skip_sync: bool = False,
    skip_seo: bool = False,
    auto_sync: bool = False,
    auto_upload: bool = False,
    auto_schedule: bool = False,
    sample_minutes: int | None = None,
    sync_from_drive: bool = False,
    learn_only: bool = False,
    existing_exports_dir: str | None = None,
    composition: str | None = None,
    gameplay_manifest: str | None = None,
) -> PipelineResult:
    """Run every stage in order until one stops the run."""
    state = RunState(RunOptions(**locals()), load_config())
    log.info("[START] pipeline run_id=%s url=%s", state.run_id, url, extra={
        "stage": "pipeline", "phase": "Pipeline", "status": "start", "run_id": state.run_id,
        "duration_ms": 0, "metadata": {"source": url, "mode": "LEARN" if learn_only else
                                      "YOUTUBE UPLOAD REQUESTED" if auto_upload else "LOCAL / NO YOUTUBE UPLOAD"},
    })
    for stage in STAGES:
        stage(state)
        if state.stopped:
            break
    return state.result
