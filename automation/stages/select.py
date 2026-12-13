"""Stages 3-5: find, score and rank the moments worth a Short."""

from __future__ import annotations

from automation.stages.state import RunState, log
from utils.logger import log_skipped, run_phase


def select_clips(run: RunState) -> None:
    if run.options.skip_highlight:
        log_skipped(log, "Discovery + selection", "highlight", run.run_id, "--skip-highlight")
        return
    result = run.result
    try:
        with run_phase(log, "stage 3-5 Highlight + Score + Rank", "highlight", run_id=run.run_id) as ph:
            from automation.clip_selection.pipeline import detect_highlights
            diagnostics: dict = {}
            run.highlights = detect_highlights(run.transcript_path, run.video_path, run.highlights_path,
                                               match_key=run.match_key, diagnostics=diagnostics)
            run.reserve_highlights = diagnostics.get("reserves", [])
            run.dedupe_history = diagnostics.get("dedupe_history")
            result.selected_clips = len(run.highlights)
            result.selection_status = diagnostics.get(
                "status", "DRAFTS_SELECTED" if run.highlights else "NO_PUBLISHABLE_CANDIDATES")
            result.candidate_count = diagnostics.get("candidates", 0)
            result.review_candidates = diagnostics.get("review_candidates", 0)
            result.rejected_clips = sum(diagnostics.get(key, 0) for key in
                                        ("hard_rejected", "below_quality", "editorial_rejected"))
            ph.set(candidates=result.candidate_count, selected=result.selected_clips,
                   rejected=result.rejected_clips, review_candidates=result.review_candidates)
            if result.selection_status == "REVIEW_REQUIRED" and not run.highlights:
                ph.outcome("review", reason="no approved drafts")
                return run.abort("stage3-5: editorial review required; no approved drafts")
            if not run.highlights:
                ph.outcome("empty", reason=result.selection_status)
    except Exception as exc:
        return run.abort(f"stage3-5: {exc}")

    if not run.highlights and not run.options.skip_export:
        run.stopped = True
        log.info("[EXIT] no clips selected; no cached highlights will be exported (run_id=%s)", run.run_id)
