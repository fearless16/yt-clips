"""Stages 1-2: get the source video and its transcript."""

from __future__ import annotations

import json
from pathlib import Path

from automation.stages.state import RunState, log
from utils.logger import log_skipped, run_phase


def pull_from_drive(run: RunState) -> None:
    if not run.options.sync_from_drive:
        return
    try:
        with run_phase(log, "stage 1b Drive pull", "drive_pull", run_id=run.run_id):
            from sync import download_from_drive
            download_from_drive(filenames=["video.mp4"], dest_dir=run.input_dir)
            download_from_drive(filenames=[f"{run.stem}.json"], dest_dir=run.transcripts_dir)
            download_from_drive(filenames=None, dest_dir=run.shorts_dir)
            run.options.skip_download = True
            run.options.skip_transcribe = True
    except Exception as exc:
        run.abort(f"stage1b: {exc}")


def download_source(run: RunState) -> None:
    if run.options.skip_download:
        log_skipped(log, "Download", "download", run.run_id, "--skip-download; using local input",
                    video_path=run.video_path)
        return
    try:
        with run_phase(log, "stage 1c Download", "download", run_id=run.run_id) as ph:
            from download import download
            run.use_video(str(download(run.options.url, run.video_path,
                                       sample_minutes=run.options.sample_minutes)))
            ph.set(video_path=run.video_path)
    except Exception as exc:
        run.abort(f"stage1c: {exc}")


def transcribe_source(run: RunState) -> None:
    transcript = Path(run.transcript_path)
    if run.options.skip_transcribe:
        if transcript.is_file():
            try:
                cached = json.loads(transcript.read_text(encoding="utf-8"))
                run.result.transcript_source = "cached:" + str(cached.get("source", "unknown"))
            except (OSError, ValueError, AttributeError):
                run.result.transcript_source = "cached:unknown"
        log_skipped(log, "Transcribe", "transcribe", run.run_id, "--skip-transcribe",
                    source=run.result.transcript_source)
        return
    try:
        with run_phase(log, "stage 2 Transcribe", "transcribe", run_id=run.run_id) as ph:
            from automation.transcript import fetch
            data = fetch(run.options.url, output_path=run.transcript_path, video_path=run.video_path)
            if not data or not data.get("segments"):
                raise RuntimeError("Failed to fetch or generate transcript")
            run.result.transcript_source = str(data.get("source", "unknown"))
            with open(transcript, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            ph.set(source=run.result.transcript_source, segments=len(data["segments"]))
    except Exception as exc:
        run.abort(f"stage2: {exc}")
