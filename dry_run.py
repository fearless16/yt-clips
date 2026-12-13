"""
dry_run.py — Execute pipeline with real code, only API calls stubbed.

Calls automation/orchestrator.run() directly — every internal function,
import path, data-flow branch, and observability layer runs for real.
Only external APIs (YouTube Data API, yt-dlp, ffmpeg/ffprobe, Google
Drive, AI providers, PIL, whisper.cpp, HTTP trend fetches, etc.)
are intercepted at the boundary and return plausible fake data.

This catches bugs in function signatures, import paths, config keys,
phase ordering, skip-flag logic, return-type contracts, logging, the
SEO escalate-not-degrade retry queue, and PipelineResult — all locally
in seconds without any network/GPU/disk-IO to external services. The stand-ins,
the sandbox and the acceptance checks live in automation/dryrun/.

Usage:
    python dry_run.py https://youtu.be/4ylLhtICj1I
    python dry_run.py https://youtu.be/4ylLhtICj1I --skip-download --skip-transcribe
    python dry_run.py https://youtu.be/4ylLhtICj1I --upload --sync --schedule
    python dry_run.py --list-external        # list all API-call intercept points
    python dry_run.py --validate-config      # only check required config keys
"""
import _fix_encoding  # noqa: F401 — force UTF-8 on Windows cp1252

import argparse
import io
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# The run changes folder, so a relative "" entry on sys.path would stop finding this repository.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from automation.compositions import KNOWN_COMPOSITIONS
from automation.dryrun import checks
from automation.dryrun.checks import DryRunResult, validate_config
from automation.dryrun.fixtures import create_fake_video, write_transcript_fixture
from automation.dryrun.intercept import StubCalls, intercept_externals
from automation.dryrun.report import list_external_calls, print_config_checks, print_report
from automation.dryrun.sandbox import isolated_run
from utils.config import load_config
from utils.logger import JsonStreamHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("dry_run")


def _run_pipeline(url: str, video_path: str, calls: StubCalls, records: io.StringIO, **options):
    """The real orchestrator with every external call stubbed; a crash becomes a failed result."""
    try:
        with intercept_externals(video_path, calls):
            import automation.orchestrator as orchestrator
            handler = JsonStreamHandler(records)
            orchestrator.log.addHandler(handler)
            try:
                return orchestrator.run(url=url, **options)
            finally:
                orchestrator.log.removeHandler(handler)
    except Exception as exc:
        log.error("Pipeline crashed: %s", exc, exc_info=True)
        return SimpleNamespace(failures=[f"pipeline_crash: {exc}", str(exc)])


@isolated_run
def dry_run(url: str,
            skip_download=False, skip_transcribe=False,
            skip_highlight=False, skip_export=False,
            skip_sync=False, skip_seo=False,
            auto_sync=False, auto_upload=False,
            auto_schedule=False, sample_minutes=None,
            sync_from_drive=False, composition=None) -> dict:
    """Execute the REAL pipeline with all external API calls intercepted.

    ``composition`` is read by the sandbox, which writes it into the run's config.
    """
    start = time.monotonic()
    cfg = load_config()
    # The stubbed Instagram stage must run whatever the owner's config says.
    cfg["instagram"] = {**(cfg.get("instagram") or {}), "enabled": True}
    video_path = str(Path(cfg["paths"]["input"]) / cfg.get("download", {}).get("output_filename", "video.mp4"))
    create_fake_video(video_path)
    temporary_transcript = write_transcript_fixture(cfg["paths"], video_path, skip_transcribe)

    log.info("=" * 64)
    log.info("DRY RUN — real pipeline, ONLY external API calls stubbed")
    log.info("URL: %s", url)
    log.info("Flags: skip_dl=%s skip_tx=%s skip_hl=%s skip_ex=%s skip_sync=%s "
             "skip_seo=%s sync=%s upload=%s schedule=%s",
             skip_download, skip_transcribe, skip_highlight, skip_export,
             skip_sync, skip_seo, auto_sync, auto_upload, auto_schedule)
    log.info("=" * 64)

    calls, records = StubCalls(), io.StringIO()
    try:
        ran = _run_pipeline(
            url, video_path, calls, records,
            skip_download=skip_download, skip_transcribe=skip_transcribe,
            skip_highlight=skip_highlight, skip_export=skip_export,
            skip_sync=skip_sync, skip_seo=skip_seo,
            auto_sync=auto_sync, auto_upload=auto_upload, auto_schedule=auto_schedule,
            sample_minutes=sample_minutes, sync_from_drive=sync_from_drive)
    finally:
        if temporary_transcript is not None:
            temporary_transcript.unlink(missing_ok=True)

    result = DryRunResult(**{name: getattr(ran, name) for name in
                             ("run_id", "exported", "uploaded_count", "selected_clips",
                              "seo_generated", "transcript_source") if hasattr(ran, name)},
                          failures=list(dict.fromkeys(ran.failures)))

    if not skip_export:
        checks.check_counts(result, with_seo=not skip_seo)
    validation = checks.check_covers(result, ran, cfg)
    validation.update(checks.check_clips(result, cfg, with_seo=not skip_seo))
    validation.update(checks.count_ai_requests(calls.ai_requests))
    if not skip_export and not skip_highlight:  # editorial curation is the only selection path
        checks.check_editorial(result, validation, cfg["export"].get("composition"))
    validation.update(checks.check_transcript_correction(url))
    validation["seo_marker_written"] = any(Path(cfg["paths"]["shorts"]).rglob("*_seo_failed.json"))
    stages = checks.read_stage_records(records.getvalue(), result.run_id)
    if not stages["struct_records"]:
        result.failures.append("acceptance: no structured pipeline records captured")

    result.total_seconds = time.monotonic() - start
    log.info("[EXIT] run_id=%s exported=%d uploaded=%d selected=%d seo=%d "
             "failures=%d elapsed=%.2fs transcript=%s",
             result.run_id, len(result.exported), result.uploaded_count,
             result.selected_clips, result.seo_generated,
             len(result.failures), result.total_seconds, result.transcript_source)
    return {
        **vars(result), **stages,
        "exported": [str(p) for p in result.exported],
        "config_checks": validate_config(cfg),
        "validation": validation,
        "export_expected": not skip_export,
        "instagram_calls": calls.instagram,
        "instagram_expected": not skip_export and not skip_seo and os.environ.get("YT_CLIPS_SKIP_INSTAGRAM") != "1",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Dry-run pipeline — real internal code, only external API calls stubbed.")
    parser.add_argument("url", nargs="?", default="https://youtu.be/4ylLhtICj1I")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-transcribe", action="store_true")
    parser.add_argument("--skip-highlight", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--skip-seo", action="store_true")
    parser.add_argument(
        "--skip-instagram", action="store_true",
        help="Skip Instagram Reel publish (sets YT_CLIPS_SKIP_INSTAGRAM=1)")
    parser.add_argument("--sync", action="store_true", dest="auto_sync")
    parser.add_argument("--upload", action="store_true", dest="auto_upload")
    parser.add_argument("--schedule", action="store_true", dest="auto_schedule")
    parser.add_argument("--sample-minutes", type=int, default=None)
    parser.add_argument("--sync-from-drive", action="store_true")
    parser.add_argument("--composition", choices=KNOWN_COMPOSITIONS, default=None)
    parser.add_argument("--list-external", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="Show stub calls and detailed diagnostics")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        from utils.logger import configure_console
        configure_console(verbose=True)

    if args.skip_instagram:
        os.environ["YT_CLIPS_SKIP_INSTAGRAM"] = "1"

    if args.list_external:
        list_external_calls()
        return

    if args.validate_config:
        sys.exit(0 if print_config_checks(validate_config(load_config())) else 1)

    result = dry_run(
        url=args.url,
        skip_download=args.skip_download,
        skip_transcribe=args.skip_transcribe,
        skip_highlight=args.skip_highlight,
        skip_export=args.skip_export,
        skip_sync=args.skip_sync,
        skip_seo=args.skip_seo,
        auto_sync=args.auto_sync,
        auto_upload=args.auto_upload,
        auto_schedule=args.auto_schedule,
        sample_minutes=args.sample_minutes,
        sync_from_drive=args.sync_from_drive,
        composition=args.composition,
    )

    sys.exit(0 if print_report(result) else 1)


if __name__ == "__main__":
    main()
