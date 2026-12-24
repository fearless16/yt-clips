"""Regression tests for the Phase 1b bugs."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

import scheduler
from automation import post_edit as pe
from automation.effects_layer import TRUE_PEAK_LIMITER
from utils.config import load_config



# B1 — the effects mix must end in a true-peak (oversampled) limiter.
def test_effects_mix_limits_on_an_oversampled_signal():
    assert TRUE_PEAK_LIMITER.startswith("aresample=192000,alimiter")
    assert TRUE_PEAK_LIMITER.endswith("aresample=48000")


def _fake_finish_env(tmp_path, monkeypatch, *, effects_error):
    clip = tmp_path / "clip1.mp4"
    clip.write_bytes(b"plain render")
    (tmp_path / "clip1_captions.json").write_text(json.dumps({"words": [
        {"start": 100.5, "end": 101.0, "roman": "Bumrah"}, {"start": 104.0, "end": 104.5, "roman": "out"}]}),
        encoding="utf-8")

    def fake_run(cmd, **_kwargs):
        Path(cmd[-1]).write_bytes(b"trimmed " + Path(cmd[-1]).name.encode())

    def fake_effects(*_args, **_kwargs):
        raise ValueError(effects_error)

    monkeypatch.setattr(pe, "_duration", lambda path: 6.0)
    monkeypatch.setattr(pe, "silence_threshold", lambda path: -35)
    monkeypatch.setattr(pe, "detect_silences", lambda path, db: [(1.5, 3.5)])
    monkeypatch.setattr(pe.clean_cuts, "panel_frames", lambda *_a, **_k: np.zeros((180, 180, 320), np.uint8))
    monkeypatch.setattr(pe.clean_cuts, "check", lambda *_a, **_k: {"status": "PASS", "problems": []})
    monkeypatch.setattr(pe.subprocess, "run", fake_run)
    monkeypatch.setattr(pe, "_render_effects", fake_effects)
    monkeypatch.setattr("automation.delivery_qc.check_delivery", lambda *_a, **_k: {"status": "PASS"})
    return clip


# B1 — a failed effects render keeps the pause trim instead of discarding both.
def test_failed_effects_pass_still_ships_the_pause_trim(tmp_path, monkeypatch):
    clip = _fake_finish_env(tmp_path, monkeypatch, effects_error="effects render failed delivery QC")
    timeline = [{"source_start": 100.0, "source_end": 106.0, "speed": 1.0,
                 "output_start": 0.0, "output_end": 6.0}]
    out, evidence = pe.finish_clip(clip, timeline, {"export": {"finish": {"effects": True}}})

    assert evidence["status"] == "finished"
    assert "effects render failed delivery QC" in evidence["effects_error"]
    assert evidence["effects"] == []
    assert evidence["removed_seconds"] > 0
    assert len(out) == 2 and out[-1]["output_end"] < 6.0
    # The delivery-quality re-encode, not the near-lossless intermediate.
    assert clip.read_bytes() == b"trimmed trimmed_final.mp4"


# B8 — ffprobe failure names the file instead of KeyError: 'format'.
def test_duration_of_unreadable_file_names_the_file(tmp_path):
    missing = tmp_path / "missing.mp4"
    with pytest.raises(ValueError, match="missing.mp4"):
        pe._duration(missing)


# B7 — config.yaml with Devanagari must load on a cp1252 locale.
def test_config_loader_reads_utf8(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_bytes("# कुछ\nseo:\n  word: \"विकेट\"\n".encode("utf-8"))
    assert load_config(str(path))["seo"]["word"] == "विकेट"


# B3 — repeated runs never collide.
def test_repeated_runs_never_collide(monkeypatch):
    wednesday_night = scheduler._as_ist(datetime(2026, 12, 9, 22, 0))
    assert wednesday_night.strftime("%A") == "Wednesday"
    monkeypatch.setattr(scheduler, "_now_ist", lambda: wednesday_night)
    config = {}
    reserved = []
    for run in range(6):
        slots = [dt for _, dt in scheduler.assign_clips_to_slots(
            [f"r{run}c{i}" for i in range(2)], 1, schedule_config=config, occupied=reserved)]
        reserved += slots
    reserved.sort()
    assert all(later - earlier >= timedelta(hours=1) for earlier, later in zip(reserved, reserved[1:]))


# B2 — a source-scoped run still sees every stream's reserved slots.
def test_source_scoped_run_keeps_the_shared_shorts_root():
    from automation.source_runtime import source_runtime
    shared_shorts = str(load_config().get("paths", {}).get("shorts", "shorts"))
    with source_runtime("https://youtu.be/AbC123xyz98") as cfg:
        assert Path(cfg["paths"]["shorts"]).name == "AbC123xyz98"
        assert cfg["paths"]["shorts_root"] == shared_shorts
    assert "shorts_root" not in load_config().get("paths", {})


# Register B4 (2026-12-23) - the pause trim must know the 10 s floor of clip_selection.
def test_the_pause_trim_keeps_the_configured_floor(tmp_path, monkeypatch):
    clip = _fake_finish_env(tmp_path, monkeypatch, effects_error="not under test")
    timeline = [{"source_start": 100.0, "source_end": 106.0, "speed": 1.0,
                 "output_start": 0.0, "output_end": 6.0}]
    config = {"clip_selection": {"output_min_duration": 5.5}, "export": {"finish": {"effects": True}}}
    out, evidence = pe.finish_clip(clip, timeline, config)
    assert out[-1]["output_end"] >= 5.5 and evidence["removed_seconds"] == 0
    assert "5.5" in evidence["cut_plan"]["dropped"][0]["why"]
