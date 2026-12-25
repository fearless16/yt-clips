"""Stage 9: the bookkeeping, after the Shorts are delivered.

Nothing here can fail a run whose Shorts are already out.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from automation.artifacts import read_metadata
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


def _side(clip: Path, suffix: str) -> dict:
    try:
        data = json.loads(clip.with_name(f"{clip.stem}{suffix}").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _where(receipt: dict) -> str:
    """Where the Short is now, in words."""
    if not receipt:
        return "only on this computer"
    if receipt.get("status") != "COMPLETE":
        return "on YouTube, private and not finished" if receipt.get("video_id") else "upload not confirmed"
    intent = receipt.get("intent") or {}
    if intent.get("privacy") != "scheduled":
        return f"on YouTube, {intent.get('privacy')}"
    when = datetime.fromisoformat(str(intent["publish_at"]).replace("Z", "+00:00")).astimezone()
    return f"{'goes live' if when > datetime.now().astimezone() else 'live since'} {when:%a %d %b, %H:%M}"


def clip_rows(clips: list[Path]) -> list[dict]:
    """One row per Short for the summary: title, length, cover, where it is. Read from its sidecars, never guessed."""
    rows = []
    for clip in clips:
        row = {"id": clip.stem, "title": "", "seconds": None, "cover": False, "where": "unknown", "url": None}
        rows.append(row)
        try:
            receipt = _side(clip, "_delivery.json")
            row["title"] = str((read_metadata(clip) or {}).get("title", ""))
            row["seconds"] = (_side(clip, "_edit.json").get("timeline") or [{}])[-1].get("output_end")
            # Once it is on YouTube, only the cover that was seen there counts.
            row["cover"] = (receipt.get("thumbnail", {}).get("status") == "VERIFIED" if receipt
                            else clip.with_name(f"{clip.stem}_thumb.jpg").is_file())
            row["where"] = _where(receipt)
            if receipt.get("video_id"):
                row["url"] = f"https://youtu.be/{receipt['video_id']}"
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            log.debug("No full summary row for %s: %s", clip.name, exc)
    return rows
