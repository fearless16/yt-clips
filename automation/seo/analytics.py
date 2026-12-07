"""Canonical Shorts Intelligence entry points used by the CLI (--learn) and the pipeline."""

from __future__ import annotations


def sync_clip_performance_from_youtube(*, config_path: str = "config.yaml") -> int:
    """Sync the exact channel Shorts shelf and real Analytics outcomes."""
    from shorts_intelligence.config import RuntimeConfig
    from shorts_intelligence.learner import BayesianSegmentLearner
    from shorts_intelligence.service import ShortsIntelligence
    from shorts_intelligence.store import ShortsStore
    from shorts_intelligence.youtube_source import YouTubeShortsSource

    config = RuntimeConfig.from_yaml(config_path)
    if not config.enabled:
        return 0
    with ShortsStore(config.db_path, channel_id=config.channel_id) as store:
        result = ShortsIntelligence(
            store=store,
            source=YouTubeShortsSource(config.source_config()),
            learner=BayesianSegmentLearner(config.learner),
        ).sync_and_fit()
    return int(result["snapshots_added"])


def generate_daily_insights(*, config_path: str = "config.yaml") -> dict:
    """Return compact canonical status without hidden network calls."""
    from shorts_intelligence.config import RuntimeConfig
    from shorts_intelligence.store import ShortsStore

    config = RuntimeConfig.from_yaml(config_path)
    if not config.enabled:
        return {"status": "disabled"}
    with ShortsStore(config.db_path, channel_id=config.channel_id) as store:
        summary = store.summary()
        model = store.latest_model()
        return {
            **summary,
            "production_records": store.production_count(),
            "model_observations": int(model["observations"]) if model else 0,
            "recommendations": len(store.active_recommendations()),
        }
