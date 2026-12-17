"""Collect this channel's Shorts shelf and YouTube Analytics into the store. Nothing is learned here."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Protocol

from shorts_intelligence.store import ShortsStore
from shorts_intelligence.youtube_source import IngestionBatch


class ShortsSource(Protocol):
    """Port implemented by YouTube and deterministic test sources."""

    def fetch(self, *, captured_at: str | None = None) -> IngestionBatch: ...


def sync_shelf(store: ShortsStore, source: ShortsSource, *, captured_at: str | None = None) -> dict:
    """Pull the shelf and its numbers in one transaction; every run, failed or not, is logged."""
    run_id = uuid.uuid4().hex
    started = datetime.now(timezone.utc).isoformat()
    try:
        batch = source.fetch(captured_at=captured_at)
        ingested = store.ingest_batch(batch.records, batch.snapshots)
    except Exception as exc:
        store.log_ingestion_run(run_id, started, "failed", {}, error=repr(exc))
        raise
    summary = store.summary()
    report = {
        "shelf": batch.shelf_count,
        "catalog": summary["shorts"],
        "cricket": summary["cricket"],
        "non_cricket": summary["non_cricket"],
        "unknown": summary["unknown"],
        "snapshots_added": ingested["snapshots_added"],
        "issues": batch.issues,
    }
    store.log_ingestion_run(run_id, started, "ok", report)
    return report
