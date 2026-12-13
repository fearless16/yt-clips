"""Checks that run before anything slow or irreversible."""

from __future__ import annotations

import subprocess

from automation.stages.state import RunState, log


def check_options(run: RunState) -> None:
    from automation.compositions import GAMEPLAY_COMPOSITIONS, KNOWN_COMPOSITIONS

    options = run.options
    if options.existing_exports_dir is not None and not options.skip_export:
        run.abort("--export-dir requires --skip-export")
    elif run.composition and run.composition not in KNOWN_COMPOSITIONS:
        run.abort(f"Unknown composition: {run.composition}")
    elif options.gameplay_manifest and run.composition not in GAMEPLAY_COMPOSITIONS:
        run.abort("--gameplay-manifest requires the gameplay composition")


def _check_fonts(run: RunState) -> None:
    from utils import fonts

    if bundled := fonts.missing(fonts.BUNDLED):
        run.abort(f"render preflight: bundled font missing: {', '.join(bundled)}")
    elif effects := fonts.missing(fonts.EFFECTS):  # a Short without effects still ships
        log.warning("Font missing: %s. Shorts will render without emoji and stock effects.", ", ".join(effects))


def check_layout_assets(run: RunState) -> None:
    """The layout's recordings, background and renderer must work before the long stages start."""
    from automation.compositions import CENTRE_COMPOSITION, GAMEPLAY_COMPOSITIONS

    options, export_cfg = run.options, run.cfg.get("export", {})
    if options.learn_only or options.skip_export:
        return
    _check_fonts(run)
    if run.composition in GAMEPLAY_COMPOSITIONS:
        try:
            from automation.cricket_gameplay import load_delivery_library, load_render_library
            from automation.gameplay_export import pipeline_gameplay_seconds, preflight_library
            manifest = options.gameplay_manifest or export_cfg.get("gameplay_manifest")
            if not manifest:
                raise ValueError("No gameplay recording: supply --gameplay-manifest with cleared local media")
            loader = load_delivery_library if options.auto_upload or options.wants_sync else load_render_library
            preflight_library(loader(manifest), run.composition,
                              required_seconds=pipeline_gameplay_seconds(run.cfg))
        except (ValueError, OSError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            run.abort(f"gameplay preflight: {exc}")
    elif run.composition == CENTRE_COMPOSITION:
        try:
            from automation.centre_export import background, preflight
            background(export_cfg)
            preflight()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            run.abort(f"render preflight: {exc}")


def learn_and_stop(run: RunState) -> None:
    """``--learn-only``: refresh the outcome database, then end the run."""
    if not run.options.learn_only:
        return
    try:
        from automation.seo.analytics import sync_clip_performance_from_youtube

        added = sync_clip_performance_from_youtube(config_path="config.yaml")
        log.info("[shorts_intelligence] canonical sync added=%d", added)
    except Exception as exc:
        run.result.failures.append(f"shorts_intelligence: {exc}")
    run.stopped = True


def start_local_llm(run: RunState) -> None:
    """Every LLM stage needs llama-swap; without it the run downloads for minutes
    and ends in HEURISTIC_DRAFTS. Start it or stop here with the fix.
    Runs that only sync/upload/schedule never call the LLM: do not start it for them.
    """
    options = run.options
    if options.skip_highlight and options.skip_export and options.skip_seo:
        return
    try:
        from utils import local_llm
        local_llm.ensure_ready(run.cfg)
    except RuntimeError as exc:
        run.abort(f"local LLM: {exc}")
