"""Stage 6: render the selected clips, or pick up an existing batch."""

from __future__ import annotations

import json
from pathlib import Path

from automation.artifacts import read_metadata
from automation.stages.state import RunState, log
from utils.logger import log_skipped, run_phase


def export_clips(run: RunState) -> None:
    if run.options.skip_export:
        _resume_batch(run)
        return
    result = run.result
    try:
        with run_phase(log, "stage 6 Export + SEO", "export", run_id=run.run_id) as ph:
            from automation.compositions import GAMEPLAY_COMPOSITIONS
            from export import ExportBatchError, export_all
            layout = {"composition": run.composition} if run.composition else {}
            if run.composition in GAMEPLAY_COMPOSITIONS:
                layout["gameplay_manifest"] = run.options.gameplay_manifest
            try:
                # SEO runs per clip inside export_all().
                result.exported = export_all(run.highlights_path, run.video_path,
                                             transcript_path=run.transcript_path,
                                             generate_seo=not run.options.skip_seo, **layout)
            except ExportBatchError as exc:
                result.exported = exc.exported
                result.failures.append(f"stage6: {exc}")
                ph.outcome("partial" if result.exported else "failed", failures=len(exc.failures))
            if result.exported:
                _record_exports(run)
                if not run.options.skip_seo:
                    result.seo_generated = sum(read_metadata(p) is not None for p in result.exported)
            ph.set(exported=len(result.exported), seo_generated=result.seo_generated)
            if not result.exported and not result.failures:
                ph.outcome("empty", reason="no clips exported")
    except Exception as exc:
        result.failures.append(f"stage6: {exc}")


def _record_exports(run: RunState) -> None:
    """Tell the outcome store what was rendered. It may not fail the export."""
    drafts = run.highlights + run.reserve_highlights
    try:
        from shorts_intelligence.bridge import record_exported

        recorded = record_exported(run.cfg, drafts, run.result.exported)
        if recorded:
            log.info("[shorts_intelligence] recorded %d exports", recorded)
    except Exception as exc:
        log.warning("[shorts_intelligence] export record failed: %s", exc)


def remember_moments(run: RunState) -> None:
    """The next run of this match picks new moments. Runs after delivery QC, so a clip that failed there may come again."""
    if run.options.skip_highlight or run.options.skip_export or not run.result.exported:
        return
    drafts = run.highlights + run.reserve_highlights
    try:
        if run.dedupe_history is None:
            raise KeyError("dedupe_history")
        from automation.clip_selection.pipeline import record_exported_windows
        by_id = {h["id"]: h for h in drafts}
        record_exported_windows(run.dedupe_history,
                                [by_id[p.stem] for p in run.result.exported if p.stem in by_id])
    except (KeyError, OSError) as exc:
        log.warning("[dedupe] could not record exported windows: %s", exc)


def _resume_batch(run: RunState) -> None:
    try:
        existing = existing_exports(run.shorts_dir, run.options.existing_exports_dir)
    except ValueError as exc:
        return run.abort(f"stage6: {exc}")
    if existing:
        run.result.exported = existing
        log_skipped(log, "Export", "export", run.run_id, "--skip-export; existing batch", existing=len(existing))
    else:
        log_skipped(log, "Export", "export", run.run_id, "--skip-export; no existing clips",
                    directory=run.shorts_dir)


def existing_exports(shorts_dir: str, chosen_dir: str | None = None) -> list[Path]:
    """Resume one batch, never recursively discover review renders or guess a batch."""
    root = Path(shorts_dir).resolve()
    if chosen_dir:
        chosen = Path(chosen_dir).resolve()
        if not chosen.is_relative_to(root) or chosen not in (root, root / chosen.name):
            raise ValueError("--export-dir must be the Shorts root or one direct batch directory")
        if not chosen.is_dir():
            raise ValueError("--export-dir does not exist")
        directories = [chosen]
    elif root.exists():
        directories = [root, *sorted(p for p in root.iterdir()
                                     if p.is_dir() and not p.is_symlink()
                                     and not getattr(p, "is_junction", lambda: False)())]
    else:
        return []
    batches = []
    for directory in directories:
        finalization = directory / "finalization.json"
        if finalization.exists():
            try:
                package = json.loads(finalization.read_text(encoding="utf-8"))
                if not isinstance(package, dict):
                    raise ValueError("expected an object")
            except (OSError, ValueError) as exc:
                raise ValueError(f"Final-layout manifest invalid; preserve and review {finalization}: {exc}") from exc
            if package.get("publication_authorized") is not True:
                if chosen_dir:
                    raise ValueError("Final-layout package is not a production/release-approved batch; use cleared exports")
                continue
        clips = sorted(p for p in directory.glob("*.mp4")
                       if p.is_file() and not p.is_symlink() and "test_output" not in p.name)
        if clips:
            batches.append(clips)
    if len(batches) > 1:
        raise ValueError("Multiple export batches found; choose --export-dir explicitly")
    return batches[0] if batches else []
