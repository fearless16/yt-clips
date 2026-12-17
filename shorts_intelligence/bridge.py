"""Fail-soft bridge from the pipeline into the outcome store: what was exported, uploaded, and how fresh the numbers are."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from shorts_intelligence.config import RuntimeConfig
from shorts_intelligence.completeness import completeness_status, completeness_value
from shorts_intelligence.store import ShortsStore


ANALYTICS_MAX_AGE_DAYS = 3


def _spoken_words(clip: Path) -> tuple[str, str]:
    """(native, roman) words the Short speaks, from its `_captions.json`; ("", "") when there is none.
    Kept so a Short never has to go through Whisper again (owner 2026-12-17)."""
    try:
        words = json.loads(clip.with_name(f"{clip.stem}_captions.json").read_text(encoding="utf-8")).get("words") or []
    except (OSError, ValueError, AttributeError):
        return "", ""
    join = lambda key: " ".join(str(w.get(key) or "").strip() for w in words if isinstance(w, dict) and w.get(key)).strip()
    return join("word"), join("roman")


def record_exported(
    root_config: dict[str, Any],
    highlights: Iterable[dict[str, Any]],
    exported: Iterable[str | Path],
) -> int:
    """Capture features only for clips that actually reached export."""
    config = RuntimeConfig.from_mapping(root_config)
    if not config.enabled:
        return 0
    paths = [Path(path) for path in exported]
    if not paths:
        return 0
    by_id = {
        str(item.get("id")): item
        for item in highlights
        if isinstance(item, dict) and item.get("id")
    }
    recorded = 0
    with ShortsStore(config.db_path, channel_id=config.channel_id) as store:
        for path in paths:
            item = by_id.get(path.stem)
            if item is None:
                continue
            duration = max(0.0, _float(item.get("end")) - _float(item.get("start")))
            score = _float(item.get("final_score", item.get("score")))
            speed = max(0.0, _float(item.get("speed_factor", 1.0)))
            agent_scores = item.get("agent_scores") or {}
            hook = item.get("hook_type")
            if not hook and isinstance(agent_scores, dict):
                hook = agent_scores.get("hook_expert", {}).get("reasoning")
            features = {
                "duration_bucket": _duration_bucket(duration),
                "selection_score_bucket": _score_bucket(score),
                "speed_bucket": _speed_bucket(speed),
                "complete_thought": {True: "true", False: "false", None: "unknown"}[completeness_value(item)],
                "completeness_status": completeness_status(item),
                "semantic_review": str(item.get("semantic_review", "NOT CHECKED")),
            }
            segments = item.get("intelligence_segments") or []
            if segments:
                features["intelligence_segment"] = str(segments[0])
            if hook:
                features["hook_type"] = str(hook).casefold()
            beats = item.get("beats")
            if isinstance(beats, dict) and beats:
                features["beats"] = {name: beats.get(name, "") for name in ("cue", "craving", "response", "reward")}
                features["beats_complete"] = "true" if beats.get("complete") else "false"
                features["beats_flags"] = [str(flag) for flag in beats.get("flags") or []]
            content_type = item.get("content_type")
            if content_type:
                features["content_type"] = str(content_type).casefold()
            metadata_path = path.with_name(f"{path.stem}_metadata.json")
            if metadata_path.exists():
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    title = str(metadata.get("title", ""))
                    description = str(metadata.get("description", ""))
                    tags = metadata.get("tags") or []
                    hashtags = metadata.get("hashtags") or []
                    features.update({
                        "seo_title_length_bucket": _length_bucket(len(title), (40, 50, 60)),
                        "seo_description_length_bucket": _length_bucket(
                            len(description), (2500, 3500, 4500)
                        ),
                        "seo_tag_count_bucket": _length_bucket(len(tags), (10, 20, 30)),
                        "seo_hashtag_count_bucket": _length_bucket(len(hashtags), (5, 10, 15)),
                    })
                    packaging_version = metadata.get("packaging_version")
                    if packaging_version:
                        features["seo_packaging_version"] = str(packaging_version).casefold()
                    if "promise_alignment_score" in metadata:
                        alignment = round(_float(metadata["promise_alignment_score"]) * 100)
                        features["seo_promise_alignment_bucket"] = _length_bucket(
                            alignment, (50, 75, 90)
                        )
                    primary_queries = metadata.get("primary_search_terms") or []
                    if isinstance(primary_queries, list):
                        features["seo_primary_query_count_bucket"] = _length_bucket(
                            len(primary_queries), (1, 2, 3)
                        )
                    for key in ("provider", "model"):
                        if metadata.get(key):
                            features[f"seo_{key}"] = str(metadata[key]).casefold()
                except (OSError, ValueError, TypeError):
                    pass
            transcript, roman = _spoken_words(path)
            if roman:
                features["transcript_roman"] = roman
            store.record_production(
                clip_id=f"{path.parent.name}/{path.stem}",
                transcript=transcript or str(item.get("text", "")),
                features=features,
            )
            recorded += 1
    return recorded


def record_upload(root_config: dict[str, Any], clip_id: str, video_id: str | None) -> bool:
    """Save a local upload link; outcomes join only after shelf sync."""
    config = RuntimeConfig.from_mapping(root_config)
    if not config.enabled or not video_id:
        return False
    with ShortsStore(config.db_path, channel_id=config.channel_id) as store:
        store.record_upload(clip_id, video_id)
    return True


def stale_analytics_warning(root_config: dict[str, Any], now: datetime | None = None) -> str | None:
    """A message when the YouTube numbers are missing or older than ANALYTICS_MAX_AGE_DAYS, else None."""
    config = RuntimeConfig.from_mapping(root_config)
    if not config.enabled:
        return None
    with ShortsStore(config.db_path, channel_id=config.channel_id) as store:
        last = store.last_snapshot_at()
    fix = "Run: python -m shorts_intelligence sync"
    if last is None:
        return f"Shorts Intelligence has no YouTube numbers yet. {fix}"
    taken = datetime.fromisoformat(last.replace("Z", "+00:00"))
    age_days = ((now or datetime.now(timezone.utc)) - taken).days
    if age_days <= ANALYTICS_MAX_AGE_DAYS:
        return None
    return f"YouTube numbers are {age_days} days old (last pulled {taken.date()}). {fix}"


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _duration_bucket(seconds: float) -> str:
    if seconds < 15:
        return "under_15"
    if seconds < 25:
        return "15_24"
    if seconds < 40:
        return "25_39"
    if seconds < 60:
        return "40_59"
    return "60_plus"


def _score_bucket(score: float) -> str:
    lower = max(0, min(80, int(score // 20) * 20))
    return f"{lower}_{lower + 19}"


def _speed_bucket(speed: float) -> str:
    if speed <= 1.05:
        return "natural"
    if speed <= 1.25:
        return "light"
    if speed <= 1.5:
        return "fast"
    return "very_fast"


def _length_bucket(value: int, limits: tuple[int, int, int]) -> str:
    low, medium, high = limits
    if value < low:
        return f"under_{low}"
    if value < medium:
        return f"{low}_{medium - 1}"
    if value < high:
        return f"{medium}_{high - 1}"
    return f"{high}_plus"
