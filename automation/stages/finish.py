"""Stage 9: the bookkeeping, after the Shorts are delivered.

Nothing here can fail a run whose Shorts are already out.
"""

from __future__ import annotations

from automation.stages.state import RunState, log


def warn_stale_analytics(run: RunState) -> None:
    """Say so when the YouTube numbers are missing or old: uploads cannot be judged without them."""
    try:
        from shorts_intelligence.bridge import stale_analytics_warning
        warning = stale_analytics_warning(run.cfg)
        if warning:
            log.warning("[shorts_intelligence] %s", warning)
    except Exception as exc:
        log.warning("[shorts_intelligence] analytics check failed: %s", exc)


def back_up_database(run: RunState) -> None:
    """Remote DB backup is a sync side effect, not local telemetry."""
    if not run.result.exported or not run.options.wants_sync:
        return
    try:
        from sync import sync_db_to_drive
        sync_db_to_drive()
    except Exception as exc:
        log.warning("[db_sync] Failed: %s", exc)
