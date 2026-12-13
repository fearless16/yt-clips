"""Runs a function in a throwaway folder with its own config, credentials and learner database."""

import copy
import json
import logging
import os
import shutil
import sys
import tempfile
from functools import wraps
from pathlib import Path

import yaml

from utils.config import fresh_config, load_config

ROOT = Path(__file__).resolve().parents[2]
_AI_SINGLETONS = ("_ai_instance", "_ai")


def project_module(module) -> bool:
    """Exclude installed dependencies and Face OS from process-global patches."""
    filename = getattr(module, "__file__", None)
    if not filename:
        return False
    try:
        relative = Path(filename).resolve().relative_to(ROOT)
    except ValueError:
        return False
    return not any(part.startswith(".") or part == "site-packages" for part in relative.parts)


def _loggers() -> list:
    return [logging.getLogger(), *[
        logger for logger in logging.Logger.manager.loggerDict.values()
        if isinstance(logger, logging.Logger)
    ]]


def _close_sandbox_logs(sandbox: Path, preserved: set) -> None:
    """Release only new owned file handles before Windows directory cleanup."""
    for logger in _loggers():
        for handler in list(logger.handlers):
            if handler in preserved:
                continue
            filename = getattr(handler, "baseFilename", None)
            if filename is None:
                filename = getattr(getattr(handler, "_file", None), "name", None)
            if not isinstance(filename, (str, os.PathLike)):
                continue
            path = Path(filename)
            path = path if path.is_absolute() else sandbox / path
            if path.resolve().is_relative_to(sandbox):
                logger.removeHandler(handler)
                handler.close()


def isolated_run(function):
    """Keep relative files, cached configuration and generated evidence off live paths.

    Like the existing API patches this harness is process-global, not thread-safe.
    Set YT_CLIPS_KEEP_DRY_RUN=1 to retain debugging artifacts explicitly.
    """
    @wraps(function)
    def isolated(*args, **kwargs):
        keep = os.environ.get("YT_CLIPS_KEEP_DRY_RUN") == "1"
        temp_base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp" / "opencode"
        temp_base.mkdir(parents=True, exist_ok=True)
        sandbox = Path(tempfile.mkdtemp(prefix="yt-clips-dry-run-", dir=temp_base))
        preserved_handlers = {handler for logger in _loggers() for handler in logger.handlers}
        try:
            return _run_in_sandbox(function, args, kwargs, sandbox, keep)
        finally:
            _close_sandbox_logs(sandbox, preserved_handlers)
            if not keep:
                shutil.rmtree(sandbox)
    return isolated


def _sandbox_config(sandbox: Path, composition: str | None) -> dict:
    """The real config, pointed at the sandbox. Production checks stay on."""
    config = copy.deepcopy(load_config())
    # This synthetic acceptance fixture intentionally tests three candidates
    # and reserve handling, independently of the production two-Short default.
    config.setdefault("clip_selection", {})["max_selected"] = 3
    config["paths"] = {name: str(sandbox / name) for name in
                       ("input", "temp", "transcripts", "highlights", "shorts", "logs")}
    # Exercise the real policy/selection integration against an isolated DB.
    config.setdefault("shorts_intelligence", {})["enabled"] = True
    config["shorts_intelligence"]["db_path"] = str(sandbox / "shorts_intelligence.db")
    # Stubbed media cannot receive a real owner approval. Release gating is
    # tested separately; this run exercises only the fake API happy path.
    config["release_review"] = {"required": False}
    config["delivery_qc"] = {"enabled": False}
    # Keep production word requirements ON. Stub ASR output, not validation.
    config.setdefault("export", {}).setdefault("captions", {})["require_word_timing"] = True
    if composition is not None:
        config["export"]["composition"] = composition
    from automation.compositions import GAMEPLAY_COMPOSITIONS
    if config["export"].get("composition") in GAMEPLAY_COMPOSITIONS:
        config["export"]["gameplay_manifest"] = str(_gameplay_library(sandbox))
    return config


def _gameplay_library(sandbox: Path) -> Path:
    """Exercise enabled stock with synthetic provenance, NEVER live permissions."""
    from automation.cricket_gameplay import sha256
    game_dir = sandbox / "input/gameplay"
    game_dir.mkdir(parents=True)
    game = game_dir / "fixture.mp4"
    game.write_bytes(b"SYNTHETIC DRY-RUN MEDIA; NOT A PRODUCTION RECORDING")
    grant = game_dir / "test-only-recording.json"
    grant.write_text(json.dumps({"id": "synthetic-stock", "uploader": "SYNTHETIC TEST ONLY",
        "license": "Creative Commons Attribution license (reuse allowed)"}), encoding="utf-8")
    manifest = game_dir / "library.json"
    manifest.write_text(json.dumps({"schema_version":1,"usage":"STOCK","assets":[{
        "id":"dry-run-test-only","game":"EA Cricket 07","publisher":"EA",
        "status":"AVAILABLE","rights_status":"UNRESOLVED",
        "reviewer":"SYNTHETIC FIXTURE ONLY","reviewed_at":"2026-11-08",
        "path":game.name,"sha256":sha256(game),
        "source_video_id":"synthetic-stock","owner":"SYNTHETIC TEST ONLY",
        "license_evidence":{"path":grant.name,"sha256":sha256(grant)},
        "attribution":"SYNTHETIC TEST ONLY; not licensed production gameplay",
        "approved_ranges":[[0,180]],"crop":[0,0,1920,1080]}]}),encoding="utf-8")
    return manifest


def _ai_singletons() -> dict:
    """Every project module's cached AI client, as {(module, name): client}."""
    return {(module, name): getattr(module, name)
            for module in list(sys.modules.values()) if module is not None and project_module(module)
            for name in _AI_SINGLETONS if hasattr(module, name)}


def _run_in_sandbox(function, args, kwargs, sandbox: Path, keep: bool):
    from utils.ai_client import AIClient

    config = _sandbox_config(sandbox, kwargs.get("composition"))
    (sandbox / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=False), encoding="utf-8")
    # Fake credentials only: never copy production tokens/cookies into a test.
    for token in ("yt_channel_token.json", "drive_token.json"):
        (sandbox / token).write_text('{"token": "fake"}', encoding="utf-8")

    original_cwd = Path.cwd()
    clients = _ai_singletons()
    # Provider token buckets/cooldowns are class-level: each sandboxed run starts fresh.
    provider_state = {name: getattr(AIClient, name) for name in
                      ("_provider_token_buckets", "_provider_cooldown_until")}
    try:
        for module, name in clients:
            setattr(module, name, None)
        for name in provider_state:
            setattr(AIClient, name, {})
        with fresh_config():
            os.chdir(sandbox)
            result = function(*args, **kwargs)
        result["sandbox"] = str(sandbox)
        result["sandbox_retained"] = keep
        return result
    finally:
        os.chdir(original_cwd)
        for module, name in _ai_singletons():      # modules first imported by the run included
            setattr(module, name, clients.get((module, name)))
        for name, value in provider_state.items():
            setattr(AIClient, name, value)
