"""Entry points for the outcome sync, used by the CLI (--learn) and the pipeline."""

from __future__ import annotations


def sync_clip_performance_from_youtube(*, config_path: str = "config.yaml") -> int:
    """Sync the exact channel Shorts shelf and real Analytics outcomes."""
    from shorts_intelligence.config import RuntimeConfig
    from shorts_intelligence.service import sync_shelf
    from shorts_intelligence.store import ShortsStore
    from shorts_intelligence.youtube_source import YouTubeShortsSource

    config = RuntimeConfig.from_yaml(config_path)
    if not config.enabled:
        return 0
    with ShortsStore(config.db_path, channel_id=config.channel_id) as store:
        result = sync_shelf(store, YouTubeShortsSource(config.source_config()))
    return int(result["snapshots_added"])


def generate_daily_insights(*, config_path: str = "config.yaml") -> dict:
    """Return compact store status without network calls."""
    from shorts_intelligence.config import RuntimeConfig
    from shorts_intelligence.store import ShortsStore

    config = RuntimeConfig.from_yaml(config_path)
    if not config.enabled:
        return {"status": "disabled"}
    with ShortsStore(config.db_path, channel_id=config.channel_id) as store:
        return {
            **store.summary(),
            "last_snapshot_at": store.last_snapshot_at(),
            "production_records": store.production_count(),
        }
