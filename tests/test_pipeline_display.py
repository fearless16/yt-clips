"""Presentation must never turn an empty/failed job into a green success."""

import io
import json
import logging

import pytest
from rich.console import Console


@pytest.fixture(autouse=True)
def fresh_screen(monkeypatch):
    from utils.pipeline_display import _Screen

    for name, value in (("step", 0), ("progress", 0), ("warning", None)):
        monkeypatch.setattr(_Screen, name, value)


def render_record(*, verbose=False, **extra):
    from utils.pipeline_display import PipelineConsoleHandler

    output = io.StringIO()
    console = Console(file=output, width=110, force_terminal=True, color_system="truecolor")
    handler = PipelineConsoleHandler(console=console, show_time=False, show_path=False, show_level=False, verbose=verbose)
    record = logging.LogRecord("orchestrator", logging.INFO, "", 0, "fallback message", (), None)
    for key, value in extra.items():
        setattr(record, key, value)
    handler.handle(record)
    return output.getvalue()


def test_stage_success_has_a_green_tick_and_useful_counts():
    output = render_record(stage="export", phase="Export", status="ok", duration_ms=1250,
                           metadata={"exported": 2, "seo_generated": 2})
    assert "✓" in output
    assert "COMPLETE" in output
    assert "1.2s" in output
    assert "2 Shorts made" in output and "2 titles written" in output
    assert "\x1b[" in output


@pytest.mark.parametrize("status,label", [
    ("failed", "FAILED"), ("partial", "PARTIAL"), ("review", "REVIEW"),
    ("skipped", "SKIPPED"), ("empty", "NO OUTPUT"),
])
def test_non_success_stages_never_get_a_tick(status, label):
    output = render_record(stage="export", phase="Export", status=status, duration_ms=1200)
    assert "✓" not in output
    assert label in output


def test_job_summary_includes_counts_paths_and_honest_release_notice():
    output = render_record(stage="pipeline", status="ok", run_id="abc12345", duration_ms=2500,
                           metadata={"exported": 2, "uploaded": 0, "selected": 2,
                                     "seo_generated": 2, "thumbnails_generated": 2,
                                     "thumbnails_preserved": 0, "transcript_source": "cached:api",
                                     "selection_status": "DRAFTS_SELECTED", "candidates": 27,
                                     "rejected": 3, "failures": [], "output_dirs": ["shorts/batch"],
                                     "log_file": "logs/pipeline.log", "review_required": True,
                                     "stages": []})
    assert "✓ JOB COMPLETE" in output
    assert "shorts/batch" in output
    assert "logs/pipeline.log" in output
    assert "review" in output.lower()
    assert "release approval" in output.lower()


def test_dynamic_text_is_not_interpreted_as_rich_markup():
    output = render_record(stage="pipeline", status="failed", run_id="abc12345", duration_ms=10,
                           metadata={"failures": ["[green]not approved[/green]"], "stages": []})
    assert "[green]not approved[/green]" in output
    assert "✓" not in output


def test_malformed_optional_display_data_cannot_crash_or_drop_the_message():
    output = render_record(stage="pipeline", status="partial", duration_ms=None, metadata="malformed")
    assert "fallback message" in output
    assert "✓" not in output


@pytest.mark.parametrize("status", ["partial", "review", "empty", "skipped"])
def test_phase_outcome_is_structured_without_raising(status):
    from utils.logger import JsonStreamHandler, run_phase

    buffer = io.StringIO()
    logger = logging.Logger("outcome-test", logging.DEBUG)
    logger.addHandler(JsonStreamHandler(buffer))
    with run_phase(logger, "Thumbnails", "thumbnails", run_id="test") as phase:
        phase.outcome(status, failures=2, reason="review needed")
    records = [json.loads(line) for line in buffer.getvalue().splitlines()]
    assert records[-1]["status"] == status
    assert records[-1]["metadata"]["failures"] == 2


def test_debug_details_stay_in_file_but_not_info_console(tmp_path, monkeypatch):
    import utils.logger as module

    output = io.StringIO()
    monkeypatch.setattr(module, "_CONSOLE", Console(file=output, width=100))
    logger = module.get_logger("test.console-noise-isolation", str(tmp_path / "run.jsonl"))
    try:
        logger.debug("Detailed encoder command")
        logger.info("Export completed")
        assert "Detailed encoder command" not in output.getvalue()
        assert "Export completed" in output.getvalue()
        assert "Detailed encoder command" in (tmp_path / "run.jsonl").read_text(encoding="utf-8")
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


def test_json_console_is_machine_readable_without_decorations():
    from utils.logger import JsonStreamHandler

    stream = io.StringIO()
    handler = JsonStreamHandler(stream)
    record = logging.LogRecord("orchestrator", logging.INFO, "", 0, "job finished", (), None)
    record.stage, record.status, record.run_id = "pipeline", "partial", "abc12345"
    record.metadata = {"failures": ["thumbnail missing"]}
    handler.handle(record)
    parsed = json.loads(stream.getvalue())
    assert parsed["status"] == "partial"
    assert parsed["metadata"]["failures"] == ["thumbnail missing"]
    assert "\x1b" not in stream.getvalue()


def test_console_override_preserves_file_handler_and_debug_diagnostics(tmp_path, monkeypatch):
    import utils.logger as module

    output = io.StringIO()
    logger = logging.Logger("override-test", logging.DEBUG)
    file_handler = module.JsonFileHandler(str(tmp_path / "records.jsonl"))
    logger.addHandler(file_handler)
    logger.addHandler(module._console_handler("text", "INFO"))
    monkeypatch.setattr(logging.Logger.manager, "loggerDict", {logger.name: logger})
    monkeypatch.setattr(module.sys, "stdout", output)
    monkeypatch.setenv("YT_CLIPS_CONSOLE_FORMAT", "text")
    monkeypatch.setenv("YT_CLIPS_LOG_LEVEL", "INFO")
    try:
        module.configure_console(verbose=True, json_logs=True)
        assert file_handler in logger.handlers
        logger.debug("detailed diagnostic")
        assert json.loads(output.getvalue())["msg"] == "detailed diagnostic"
        assert json.loads((tmp_path / "records.jsonl").read_text(encoding="utf-8"))["msg"] == "detailed diagnostic"
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


@pytest.mark.parametrize("failures,exports,selection,upload_requested,uploaded,expected", [
    ([], 1, "DRAFTS_SELECTED", False, 0, "ok"),
    ([], 0, "NO_PUBLISHABLE_CANDIDATES", False, 0, "empty"),
    (["review needed"], 0, "REVIEW_REQUIRED", False, 0, "review"),
    (["caption failure"], 0, "DRAFTS_SELECTED", False, 0, "failed"),
    (["thumbnail failure"], 1, "DRAFTS_SELECTED", False, 0, "partial"),
    ([], 1, "NOT_RUN", True, 0, "partial"),
])
def test_job_status_cannot_claim_work_that_was_not_completed(failures, exports, selection,
                                                           upload_requested, uploaded, expected):
    from pathlib import Path
    from automation.orchestrator import PipelineResult, _result_status

    result = PipelineResult(failures=failures, exported=[Path("clip.mp4")] * exports,
                            selection_status=selection, uploaded_count=uploaded)
    assert _result_status(result, upload_requested=upload_requested) == expected


def test_log_line_drops_emoji_and_names_its_module_only_with_verbose():
    assert "orchestrator" not in render_record(msg="✨ Export complete")
    output = render_record(msg="✨ Export complete", verbose=True)
    assert "orchestrator" in output
    assert "Export complete" in output
    assert "✨" not in output


def test_failed_stage_shows_the_real_error():
    error = ValueError("caption [bold] missing")
    output = render_record(stage="export", phase="stage 6 Export", status="failed", duration_ms=10,
                           exc_info=(ValueError, error, None))
    assert "ValueError: caption [bold] missing" in output


def test_project_logs_reach_the_run_logger_only_for_our_own_code(monkeypatch):
    import utils.logger as module

    seen = []
    target = logging.Logger("run-target", logging.DEBUG)
    target.addHandler(type("Keep", (logging.Handler,), {"emit": lambda self, record: seen.append(record.msg)})())
    monkeypatch.setattr(module, "get_logger", lambda name: target)
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    with module.project_logs():
        logging.getLogger("automation.display_probe").info("ours")
        library = logging.LogRecord("library", logging.ERROR, r"C:\py\site-packages\lib\x.py", 1, "theirs", (), None)
        root.handle(library)
    logging.getLogger("automation.display_probe").info("after the run")
    assert seen == ["ours"]
    assert root.handlers == handlers and root.level == level


NOISE = "[youtube] eYD5a9uV8jM: Downloading webpage"


def test_inner_talk_of_the_tools_is_hidden_but_never_a_warning():
    assert render_record(msg=NOISE) == ""
    assert "Downloading webpage" in render_record(msg=NOISE, verbose=True)
    assert "Downloading webpage" in render_record(msg=NOISE, levelno=logging.WARNING)


def test_a_message_without_a_rule_is_shown_as_it_is():
    assert "Nobody wrote a rule for 42 this" in render_record(msg="Nobody wrote a rule for 42 this")


def test_a_rule_that_fails_does_not_swallow_the_message(monkeypatch):
    from utils import plain_log

    monkeypatch.setattr(plain_log, "plain", lambda level, text: [][1])
    assert "still here" in render_record(msg="still here")


def test_download_progress_is_four_lines_for_each_file():
    line = "{}% of ~   1.83GiB at   17.00MiB/s ETA 01:20 (frag {}/1088)"
    first = render_record(msg="100.0% of ~   1.00KiB at    2.00KiB/s ETA Unknown (frag 0/1088)")
    shown = [percent for percent in (3, 29, 40, 51, 76, 99.9, 100, 100) if render_record(msg=line.format(percent, 9))]
    assert first == "" and shown == [29, 51, 76, 100]
    assert render_record(msg=line.format(1, 9)) == ""
    assert "1:20 left" in render_record(msg=line.format(30, 9))          # the sound, after the picture


def test_the_same_warning_twice_in_a_row_is_shown_once():
    messages = ("Thumbnail generation failed for clip2.mp4: no face", "[stage7b] clip2.mp4: no face")
    shown = [render_record(msg=text, levelno=logging.WARNING) for text in messages]
    assert "no cover. no face" in shown[0] and shown[1] == ""


@pytest.mark.parametrize("message,words", [
    ("clip2: 01:03:09 -> 01:03:20 (score=80.0) Virat", "clip2 picked: 1:03:09 to 1:03:20 (11 s), score 80"),
    ("YouTube delivery complete (thumbnail FAILED): https://youtu.be/x", "WITHOUT our cover"),
    ("SEO done (template): clip1", "Please check it"),
    ("Thumbnail generation failed for clip2.mp4: no frame has a clean host layout (16/16 frames show a face)",
     "clip2: no cover. In no frame the host stands clear of the chat and the graphics"),
])
def test_messages_in_plain_words(message, words):
    from utils.plain_log import plain

    assert words in plain(logging.INFO, message)


def test_summary_shows_every_short_and_the_one_without_a_cover():
    clips = [{"id": "clip1", "title": "Virat ka offer", "seconds": 24.0, "cover": True, "where": "live since Thu", "url": "https://youtu.be/a"},
             {"id": "clip2", "title": "", "seconds": None, "cover": False, "where": "only on this computer", "url": None}]
    output = render_record(stage="pipeline", status="partial", duration_ms=10, metadata={
        "clips": clips, "exported": 2, "failures": ["stage7b: clip2.mp4: no face", "stage7b: clip2.mp4: no face"], "stages": []})
    assert "Virat ka offer" in output and "https://youtu.be/a" in output
    assert "✗ no cover" in output and "(no title)" in output
    assert output.count("no cover could be drawn") == 1


def test_clip_rows_come_from_the_files_beside_the_clip(tmp_path):
    from automation.stages.finish import clip_rows

    for name in ("clip1", "clip2"):
        (tmp_path / f"{name}.mp4").write_bytes(b"x")
    (tmp_path / "clip1_thumb.jpg").write_bytes(b"x")
    (tmp_path / "clip1_metadata.json").write_text(json.dumps({"title": "Virat ka offer", "description": "x"}), encoding="utf-8")
    (tmp_path / "clip2_metadata.json").write_text("not json", encoding="utf-8")
    first, second = clip_rows([tmp_path / "clip1.mp4", tmp_path / "clip2.mp4"])
    assert (first["id"], first["title"], first["cover"]) == ("clip1", "Virat ka offer", True)
    assert second["cover"] is False and not second["title"] and not second.get("url")
