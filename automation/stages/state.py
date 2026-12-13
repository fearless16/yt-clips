"""What the stages share: the options of a run, its paths and its result."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from utils.logger import get_logger, new_run_id

log = get_logger("orchestrator")


@dataclass
class RunOptions:
    """The arguments of ``orchestrator.run``. Stages may adjust them (a Drive pull skips the download)."""

    url: str
    skip_download: bool = False
    skip_transcribe: bool = False
    skip_highlight: bool = False
    skip_export: bool = False
    skip_sync: bool = False
    skip_seo: bool = False
    auto_sync: bool = False
    auto_upload: bool = False
    auto_schedule: bool = False
    sample_minutes: int | None = None
    sync_from_drive: bool = False
    learn_only: bool = False
    existing_exports_dir: str | None = None
    composition: str | None = None
    gameplay_manifest: str | None = None

    @property
    def wants_sync(self) -> bool:
        return self.auto_sync and not self.skip_sync


@dataclass
class PipelineResult:
    exported: list[Path] = field(default_factory=list)
    uploaded_count: int = 0
    failures: list[str] = field(default_factory=list)
    total_seconds: float = 0.0
    transcript_source: str = "none"
    run_id: str = ""
    selected_clips: int = 0
    rejected_clips: int = 0
    selection_status: str = "NOT_RUN"
    candidate_count: int = 0
    review_candidates: int = 0
    seo_generated: int = 0
    thumbnails_generated: int = 0
    thumbnails_preserved: int = 0
    release_ready: int = 0
    release_held: int = 0
    stage_results: list[dict] = field(default_factory=list)


def url_match_key(url: str | None) -> str | None:
    """Derive a dedup-history namespace key from a run URL, or None.

    Extracts the YouTube video ID (11 chars) from watch/shorts/live/embed
    URLs; falls back to the bare host+path when no ID is parseable so history
    stays isolated across different sources. None only when the URL is empty
    or missing (callers then rely on video_metadata.json / output stem).
    """
    if not url or not str(url).strip():
        return None
    url = str(url).strip()
    try:
        from automation.clip_selection.pipeline import _extract_youtube_id
        video_id = _extract_youtube_id(url)
        if video_id:
            return video_id
    except Exception:
        pass
    host_path = url.split("?")[0].replace("https://", "").replace("http://", "").rstrip("/")
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in host_path)
    slug = "-".join(part for part in slug.split("-") if part)
    return slug[:64].lower() or None


class RunState:
    """Everything one run passes from stage to stage."""

    def __init__(self, options: RunOptions, cfg: dict):
        self.options = options
        self.cfg = cfg
        self.result = PipelineResult(run_id=new_run_id())
        self.stopped = False

        paths = cfg.get("paths", {})
        self.input_dir = paths.get("input", "input")
        self.transcripts_dir = paths.get("transcripts", "transcripts")
        self.highlights_dir = paths.get("highlights", "highlights")
        self.shorts_dir = paths.get("shorts", "shorts")
        # Publish slots are reserved across every stream, not only this one.
        self.shorts_root = paths.get("shorts_root") or self.shorts_dir
        self.use_video(str(Path(self.input_dir) / cfg.get("download", {}).get("output_filename", "video.mp4")))

        self.composition = options.composition or cfg.get("export", {}).get("composition")
        self.highlights: list[dict] = []
        self.reserve_highlights: list[dict] = []
        self.dedupe_history = None

    @property
    def run_id(self) -> str:
        return self.result.run_id

    @cached_property
    def match_key(self) -> str | None:
        """Stable per match, so skip-download / drive-sync runs (which never write
        video_metadata.json) still get isolated history instead of sharing one stem."""
        return url_match_key(self.options.url)

    def use_video(self, video_path: str) -> None:
        """Point the run at a source video; transcript and highlights are named after it."""
        self.video_path = video_path
        self.stem = Path(video_path).stem
        self.transcript_path = str(Path(self.transcripts_dir) / f"{self.stem}.json")
        self.highlights_path = str(Path(self.highlights_dir) / f"{self.stem}.yaml")

    def abort(self, failure: str) -> None:
        """Stop before stale artifacts can leak into dependent stages."""
        self.result.failures.append(failure)
        self.stopped = True
        log.error("[ABORT] required stage failed: %s", failure)
