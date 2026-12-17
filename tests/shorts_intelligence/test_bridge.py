from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

import pytest

from shorts_intelligence.bridge import record_exported, record_upload, stale_analytics_warning
from shorts_intelligence.models import PerformanceSnapshot, ShortRecord
from shorts_intelligence.store import ShortsStore


CHANNEL_ID = "UCQtCMKPc41MHd7hujVuGm5g"


def _config(db_path: Path) -> dict:
    return {
        "channel": {"id": CHANNEL_ID},
        "shorts_intelligence": {
            "enabled": True,
            "db_path": str(db_path),
            "handle": "@channel",
        },
    }


def test_bridge_records_only_exported_highlights_and_pending_upload(tmp_path):
    db = tmp_path / "db.sqlite"
    export_dir = tmp_path / "batch"
    exported = [export_dir / "clip1.mp4"]
    export_dir.mkdir()
    (export_dir / "clip1_metadata.json").write_text(json.dumps({
        "title": "A" * 50,
        "description": "D" * 3000,
        "tags": [f"tag-{index}" for index in range(22)],
        "hashtags": [f"#h{index}" for index in range(12)],
        "provider": "groq",
        "model": "model-x",
        "packaging_version": "promise_v2",
        "promise_alignment_score": 0.82,
        "primary_search_terms": ["player opinion", "cricket analysis"],
    }), encoding="utf-8")
    highlights = [
        {
            "id": "clip1",
            "start": 10.0,
            "end": 22.0,
            "text": "A complete cricket thought",
            "final_score": 72.0,
            "speed_factor": 1.2,
            "agent_scores": {"hook_expert": {"reasoning": "instant_payoff"}},
        },
        {"id": "clip2", "start": 30.0, "end": 50.0, "text": "not exported"},
    ]

    assert record_exported(_config(db), highlights, exported) == 1
    assert record_upload(_config(db), "batch/clip1", "yt-id") is True

    with ShortsStore(db, channel_id=CHANNEL_ID) as store:
        production = store.get_production("batch/clip1")
        assert production["features"]["duration_bucket"] == "under_15"
        assert production["features"]["complete_thought"] == "unknown"
        assert production["features"]["completeness_status"] == "UNVERIFIED"
        assert production["features"]["hook_type"] == "instant_payoff"
        assert production["features"]["seo_title_length_bucket"] == "50_59"
        assert production["features"]["seo_description_length_bucket"] == "2500_3499"
        assert production["features"]["seo_provider"] == "groq"
        assert production["features"]["seo_packaging_version"] == "promise_v2"
        assert production["features"]["seo_promise_alignment_bucket"] == "75_89"
        assert production["features"]["seo_primary_query_count_bucket"] == "2_2"


def test_disabled_bridge_is_a_noop(tmp_path):
    config = _config(tmp_path / "db.sqlite")
    config["shorts_intelligence"]["enabled"] = False

    assert record_exported(config, [], []) == 0
    assert record_upload(config, "batch/clip", "id") is False



def _snapshot_at(db: Path, captured_at: str) -> None:
    with ShortsStore(db, channel_id=CHANNEL_ID) as store:
        store.ingest_batch(
            [ShortRecord(video_id="v1", channel_id=CHANNEL_ID, title="Cricket", description="",
                         published_at="2026-12-01T10:00:00Z", duration_seconds=20, is_short=True)],
            [PerformanceSnapshot(video_id="v1", captured_at=captured_at, views=10)],
        )


@pytest.mark.parametrize("age_days, warns", [(3, False), (4, True)])
def test_stale_analytics_warns_after_three_days(tmp_path, age_days, warns):
    db = tmp_path / "db.sqlite"
    taken = datetime(2026, 12, 13, 14, 0, tzinfo=timezone.utc)
    _snapshot_at(db, taken.isoformat())
    message = stale_analytics_warning(_config(db), now=taken + timedelta(days=age_days))
    assert (message is not None) is warns
    if warns:
        assert "python -m shorts_intelligence sync" in message


def test_no_snapshot_yet_warns(tmp_path):
    message = stale_analytics_warning(_config(tmp_path / "db.sqlite"))
    assert message is not None and "no YouTube numbers" in message


def test_bridge_stores_beats_only_when_the_clip_has_them(tmp_path):
    db = tmp_path / "db.sqlite"
    folder = tmp_path / "batch"
    folder.mkdir()
    beats = {"cue": "a", "craving": "q?", "response": "b", "reward": "c", "flags": ["cue_late"], "complete": False}
    highlights = [{"id": "clip1", "start": 0.0, "end": 20.0, "text": "t", "beats": beats},
                  {"id": "clip2", "start": 0.0, "end": 20.0, "text": "t"}]
    assert record_exported(_config(db), highlights, [folder / "clip1.mp4", folder / "clip2.mp4"]) == 2
    with ShortsStore(db, channel_id=CHANNEL_ID) as store:
        first = store.get_production("batch/clip1")["features"]
        assert first["beats"]["craving"] == "q?"
        assert first["beats_complete"] == "false" and first["beats_flags"] == ["cue_late"]
        assert "beats" not in store.get_production("batch/clip2")["features"]


def test_bridge_stores_the_words_the_short_speaks(tmp_path):
    """Owner 2026-12-17: keep each Short's words in the db so nobody has to run Whisper on it again."""
    db = tmp_path / "db.sqlite"
    folder = tmp_path / "batch"
    folder.mkdir()
    words = [{"word": "जयसवाल", "roman": "Jaisawal", "start": 1.0, "end": 1.5},
             {"word": "की", "roman": "ki", "start": 1.5, "end": 1.7}]
    (folder / "clip1_captions.json").write_text(json.dumps({"words": words}), encoding="utf-8")
    highlights = [{"id": "clip1", "start": 0.0, "end": 20.0, "text": "selection text"},
                  {"id": "clip2", "start": 0.0, "end": 20.0, "text": "selection text"}]
    assert record_exported(_config(db), highlights, [folder / "clip1.mp4", folder / "clip2.mp4"]) == 2
    with ShortsStore(db, channel_id=CHANNEL_ID) as store:
        spoken = store.get_production("batch/clip1")
        assert spoken["transcript"] == "जयसवाल की"
        assert spoken["features"]["transcript_roman"] == "Jaisawal ki"
        assert store.get_production("batch/clip2")["transcript"] == "selection text"   # no captions: old text
