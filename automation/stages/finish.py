"""Stage 9: the long-form edit and the bookkeeping, after the Shorts are delivered.

Nothing here can fail a run whose Shorts are already out.
"""

from __future__ import annotations

import json
from pathlib import Path

from automation.stages.state import RunState, log
from utils.logger import run_phase


def make_longform_edit(run: RunState) -> None:
    """One 16:9 edit per stream: the local LLM picks the best parts, code checks them,
    pauses are cut, chapters written. Never uploaded here (long-form upload is not built)."""
    lf_cfg = run.cfg.get("longform", {})
    if (not run.result.exported or not lf_cfg.get("enabled", False)
            or run.options.skip_export or run.options.sample_minutes):
        return
    try:
        with run_phase(log, "stage 9 Long-form", "longform", run_id=run.run_id) as ph:
            from automation.longform.__main__ import make_longform
            from automation.post_edit import _duration
            source_id = _longform_source_id(run)
            output = Path(lf_cfg.get("output", "longform")).resolve()
            done = [video for video in (output / source_id).glob("*/longform.mp4")
                    if _was_listened_to(video) and not _longform_slur(video, run.transcript_path)]
            if done:
                ph.set(status="exists", path=str(done[0]))
            elif _duration(run.video_path) < 60 * float(lf_cfg.get("min_stream_minutes", 30)):
                ph.set(status="stream too short")
            else:
                made = make_longform(source_id, source=run.video_path, transcript=run.transcript_path,
                                     minutes=tuple(lf_cfg.get("minutes", [12, 14])), output=output)
                ph.set(status="made", duration=made.get("duration"))
    except Exception as exc:
        log.warning("[stage9] Long-form edit failed (Shorts unaffected): %s", exc)


def _was_listened_to(video: Path) -> bool:
    """Captions leave some abuse out, so only an edit whose sound was checked counts as done."""
    try:
        made = json.loads((video.parent / "render.json").read_text(encoding="utf-8"))
        heard = made["audio_check"]["status"] in ("PASS", "LISTEN_YOURSELF")
    except (OSError, ValueError, KeyError, TypeError):
        heard = False
    if not heard:
        log.warning("[stage9] %s was never listened to for abuse. Making a new edit.", video)
    return heard


def _longform_slur(video: Path, transcript) -> str | None:
    """The slur in an edit that already exists, or None. Such an edit stays on disk but does not count as done."""
    from automation.longform.plan import banned_in_plan, load_cues
    plan_path = video.parent / "plan.json"
    if not plan_path.exists() or not transcript or not Path(transcript).exists():
        return None
    try:
        word = banned_in_plan(json.loads(plan_path.read_text(encoding="utf-8")), load_cues(transcript))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        word = f"a plan.json nobody can read ({exc!r})"
    if word:
        log.warning("[stage9] %s must not be published, it contains: %s. Making a new edit.", video, word)
    return word


def _longform_source_id(run: RunState) -> str:
    parent = Path(run.video_path).parent
    if parent.resolve() != Path(run.input_dir).resolve():
        return parent.name
    # Unscoped runs (QUICK: youtu.be/local) reuse input/video.mp4 for
    # every stream, so the URL alone cannot tell streams apart.
    import hashlib
    from automation.speech_alignment import _fingerprint
    digest = hashlib.sha1(repr(_fingerprint(run.video_path)).encode()).hexdigest()[:10]
    return f"{run.match_key or 'local'}-{digest}"


def report_learning(run: RunState) -> None:
    if not run.result.exported:
        return
    try:
        from shorts_intelligence.bridge import shadow_status
        log.debug("[shorts_intelligence] %s", shadow_status(run.cfg))
    except Exception as exc:
        log.warning("[shorts_intelligence] shadow status failed: %s", exc)


def back_up_database(run: RunState) -> None:
    """Remote DB backup is a sync side effect, not local telemetry."""
    if not run.result.exported or not run.options.wants_sync:
        return
    try:
        from sync import sync_db_to_drive
        sync_db_to_drive()
    except Exception as exc:
        log.warning("[db_sync] Failed: %s", exc)
