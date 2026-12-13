"""Tests for the orchestrator and CLI modules."""

from pathlib import Path



class TestSetupArgparse:
    def test_returns_argument_parser(self):
        from automation.cli import setup_argparse
        parser = setup_argparse()
        assert parser is not None
        assert hasattr(parser, "parse_args")


class TestMain:
    def test_version_returns_0(self, capsys):
        from automation.cli import main
        ret = main(["--version"])
        assert ret == 0
        captured = capsys.readouterr()
        from automation import VERSION
        assert VERSION in captured.out

    def test_valid_url_runs_pipeline(self, monkeypatch, capsys):
        from automation.orchestrator import PipelineResult
        called = {}

        def mock_run(url, **kwargs):
            called["url"] = url
            called["kwargs"] = kwargs
            r = PipelineResult()
            r.exported = []
            r.uploaded_count = 0
            r.failures = []
            r.total_seconds = 0.1
            return r

        monkeypatch.setattr("automation.orchestrator.run", mock_run)
        from automation.cli import main
        ret = main(["https://youtube.com/watch?v=test"])
        assert ret == 0
        assert called["url"] == "https://youtube.com/watch?v=test"

    def test_returns_1_on_error(self, capsys):
        from automation.cli import main
        ret = main(["--invalid-flag"])
        assert ret == 1

class TestUrlMatchKey:
    """Dedup-history namespace derived from the run URL must isolate matches
    even in flows that never write video_metadata.json (skip-download, drive
    sync) — the round-2 Critical fix."""

    def test_watch_url_extracts_video_id(self):
        from automation.stages.state import url_match_key
        assert url_match_key("https://youtube.com/watch?v=AbC123xyz98") == "AbC123xyz98"

    def test_short_url_extracts_video_id(self):
        from automation.stages.state import url_match_key
        assert url_match_key("https://youtu.be/AbC123xyz98") == "AbC123xyz98"

    def test_shorts_url_extracts_video_id(self):
        from automation.stages.state import url_match_key
        assert url_match_key("https://youtube.com/shorts/AbC123xyz98") == "AbC123xyz98"

    def test_no_id_falls_back_to_host_path_slug(self):
        from automation.stages.state import url_match_key
        assert url_match_key("https://example.com/match/42") == "example-com-match-42"

    def test_empty_url_returns_none(self):
        from automation.stages.state import url_match_key
        assert url_match_key(None) is None
        assert url_match_key("") is None

    def test_url_without_host_or_path_returns_none(self):
        from automation.stages.state import url_match_key
        assert url_match_key("https://") is None

    def test_trailing_params_do_not_bleed_into_key(self):
        from automation.stages.state import url_match_key
        assert url_match_key("https://youtu.be/AbC123xyz98?si=extra&t=30") == "AbC123xyz98"


class TestUploadGate:
    def test_auth_alone_never_enables_upload(self):
        from automation.stages.publish import should_upload

        assert should_upload(auto_upload=False, has_auth=True) is False

    def test_explicit_upload_requires_auth(self):
        from automation.stages.publish import should_upload

        assert should_upload(auto_upload=True, has_auth=False) is False
        assert should_upload(auto_upload=True, has_auth=True) is True


def test_one_click_windows_script_uses_canonical_safe_cli():
    """run_pipeline.bat is the single Windows entry: canonical automation.cli,
    never the legacy pipeline.py, and upload only behind explicit consent."""
    script = (Path(__file__).parents[2] / "run_pipeline.bat").read_text(
        encoding="utf-8"
    )

    assert "-m automation.cli" in script
    assert "pipeline.py" not in script
    # Upload is opt-in: consent prompt must exist and gate the flag.
    assert 'set /p "UPLOAD=' in script
    assert '/i "%UPLOAD%"=="y"' in script
    assert (
        '"%PY%" -m automation.cli "%URL%" --source-scoped --upload --schedule --skip-instagram'
        in script
    )
    assert (
        '"%PY%" -m automation.cli "%URL%" --source-scoped --skip-instagram\n'
        in script
    )
    assert (
        '"%PY%" -X utf8 -m automation.cli "%URL%" '
        '--skip-download --source-scoped --skip-instagram'
        in script
    )


def test_windows_launcher_collects_answers_before_work_starts():
    script = (Path(__file__).parents[2] / "run_pipeline.bat").read_text(
        encoding="utf-8"
    )

    last_question = max(script.index('set /p "MODE='), script.index('set /p "URL='),
                        script.index('set /p "UPLOAD='))
    first_work = min(script.index('"%PY%" -c '),
                     script.index('"%PY%" -m automation.cli'))
    assert last_question < first_work


def test_windows_launcher_checks_oauth_only_for_explicit_upload():
    script = (Path(__file__).parents[2] / "run_pipeline.bat").read_text(
        encoding="utf-8"
    )

    assert script.count("ensure_fresh_tokens") == 1
    assert "ensure_fresh_tokens(True)" in script
    assert "setup_auth.py" not in script
    assert script.index(":upload") < script.index("ensure_fresh_tokens(True)")
    assert script.index("ensure_fresh_tokens(True)") < script.index(
        '"%PY%" -m automation.cli "%URL%" --source-scoped --upload --schedule --skip-instagram'
    )


def test_windows_launcher_propagates_pipeline_failures():
    script = (Path(__file__).parents[2] / "run_pipeline.bat").read_text(
        encoding="utf-8"
    )
    commands = [
        '"%PY%" -m automation.cli "%URL%" --source-scoped --upload --schedule --skip-instagram',
        '"%PY%" -m automation.cli "%URL%" --source-scoped --skip-instagram',
        ('"%PY%" -X utf8 -m automation.cli "%URL%" '
         '--skip-download --source-scoped --skip-instagram'),
        ('"%PY%" dry_run.py "https://youtu.be/test" '
         '--skip-download --skip-transcribe'),
    ]

    for command in commands:
        assert f"{command}\nif errorlevel 1 goto failed" in script
    assert ":failed" in script
    assert "exit /b 1" in script[script.index(":failed"):]
    assert "exit /b 0" in script[script.index(":done"):script.index(":failed")]


def test_windows_launcher_has_no_mid_pipeline_questions():
    script = (Path(__file__).parents[2] / "run_pipeline.bat").read_text(
        encoding="utf-8"
    )

    first_pipeline_command = min(
        script.index('"%PY%" -m automation.cli'),
        script.index('"%PY%" dry_run.py'),
    )
    assert "set /p " not in script[first_pipeline_command:]


def test_downloader_overwrites_previous_source_video():
    from download import _base_yt_dlp_cmd

    command = _base_yt_dlp_cmd({"use_aria2c": False}, "input/video.%(ext)s")

    assert "--force-overwrites" in command


def test_downloader_removes_previous_source_before_a_fresh_attempt(tmp_path):
    from download import _cleanup_stale_downloads

    destination = tmp_path / "video.mp4"
    fragment = tmp_path / "video.webm.part"
    destination.write_bytes(b"old-video")
    fragment.write_bytes(b"partial")

    _cleanup_stale_downloads(destination)

    assert not destination.exists()
    assert not fragment.exists()


def test_required_download_failure_stops_all_downstream_stages(monkeypatch):
    from automation import orchestrator

    calls = []
    monkeypatch.setattr("automation.transcript.fetch", lambda *a, **k: {})

    def fail_download(*args, **kwargs):
        calls.append("download")
        raise RuntimeError("network unavailable")

    monkeypatch.setattr("download.download", fail_download)
    monkeypatch.setattr(
        "transcribe.transcribe", lambda *a, **k: calls.append("transcribe")
    )
    monkeypatch.setattr(
        "automation.clip_selection.pipeline.detect_highlights",
        lambda *a, **k: calls.append("highlight") or [],
    )
    monkeypatch.setattr(
        "export.export_all", lambda *a, **k: calls.append("export") or []
    )

    result = orchestrator.run("https://youtu.be/AbC123xyz98", composition="portrait-caption-v1")

    assert calls == ["download"]
    assert result.failures == ["stage1c: network unavailable"]
