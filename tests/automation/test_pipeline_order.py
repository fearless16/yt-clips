"""Determinism D1 (R12): export results follow selection order, never completion order."""
import threading
import time
from pathlib import Path

import pytest
from utils.config import load_config


def _setup(monkeypatch, tmp_path, workers):
    import export
    monkeypatch.setitem(load_config(), "paths", {**load_config()["paths"], "shorts": str(tmp_path / "shorts")})
    monkeypatch.setitem(load_config(), "export", {**load_config()["export"],
        "composition": "portrait-caption-v1",
        "captions": {"enabled": False, "require_word_timing": False}, "max_workers": workers})
    monkeypatch.setattr(export, "analyze_clip", lambda *a, **k: {"export_strategy": {}})
    monkeypatch.setattr(export, "get_best_encoder", lambda: "libx264")
    monkeypatch.setattr(export, "validate_av_sync", lambda *a: True)
    return export


def test_selection_rank_orders_naturally_and_reserves_last():
    import export
    ids = ["reserve1", "clip10", "clip2", "clip1", "reserve2"]
    info = {i: {"role": "reserve" if i.startswith("reserve") else "primary"} for i in ids}
    ordered = sorted(ids, key=lambda i: export.selection_rank(i, info[i]))
    assert ordered == ["clip1", "clip2", "clip10", "reserve1", "reserve2"]


def test_exported_follows_selection_order_when_completion_is_reversed(tmp_path, monkeypatch):
    export = _setup(monkeypatch, tmp_path, workers=3)
    done = {i: threading.Event() for i in (1, 2, 3)}
    finished = []

    def render(source, start, end, output, clip_id, **kwargs):
        n = int(clip_id[-1])
        # clip1 finishes last, clip3 first: the reverse of selection order.
        for later in range(n + 1, 4):
            assert done[later].wait(10), f"{clip_id} waited for clip{later}"
        Path(output).write_bytes(b"encoded " + clip_id.encode())
        finished.append(clip_id)
        done[n].set()
        return output

    monkeypatch.setattr(export, "export_clip", render)
    highlights = {f"clip{n}": {"start": 10 * n, "end": 10 * n + 8, "text": "India cricket"}
                  for n in (1, 2, 3)}
    outputs = export.export_all(highlights, "source.mp4", generate_seo=False)
    assert finished == ["clip3", "clip2", "clip1"]  # completion order really was reversed
    assert [p.stem for p in outputs] == ["clip1", "clip2", "clip3"]


def test_partial_failure_keeps_selection_order(tmp_path, monkeypatch):
    export = _setup(monkeypatch, tmp_path, workers=1)

    def render(source, start, end, output, clip_id, **kwargs):
        if clip_id == "clip2":
            raise ValueError("fixture failure")
        Path(output).write_bytes(b"encoded")
        return output

    monkeypatch.setattr(export, "export_clip", render)
    highlights = {f"clip{n}": {"start": 10 * n, "end": 10 * n + 8, "text": "India cricket"}
                  for n in (1, 2, 10)}
    with pytest.raises(export.ExportBatchError) as error:
        export.export_all(highlights, "source.mp4", generate_seo=False)
    # natural selection order (clip1, clip10), not the lexical path order
    assert [p.stem for p in error.value.exported] == ["clip1", "clip10"]


# ── Point 3: the pre-filter analysis pool ───────────────────────────────────────

def test_prefilter_analysis_runs_two_at_a_time_and_keeps_input_order(tmp_path, monkeypatch):
    export = _setup(monkeypatch, tmp_path, workers=1)
    state = {"now": 0, "max": 0}
    lock = threading.Lock()
    second_started = threading.Event()

    def analyse(video, start, end, transcript_segments=None, clip_id="clip"):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
        try:
            if clip_id == "clip1":  # the first clip finishes last: it waits for clip2 to be running
                assert second_started.wait(10), "analysis did not overlap"
            else:
                second_started.set()
                time.sleep(0.05)
            return {"export_strategy": {}, "marker": clip_id}
        finally:
            with lock:
                state["now"] -= 1

    rendered = []

    def render(source, start, end, output, clip_id, **kwargs):
        rendered.append((clip_id, kwargs["analysis"]["marker"]))
        Path(output).write_bytes(b"encoded")
        return output

    monkeypatch.setattr(export, "analyze_clip", analyse)
    monkeypatch.setattr(export, "export_clip", render)
    highlights = {f"clip{n}": {"start": 10 * n, "end": 10 * n + 8, "text": "India cricket"} for n in (1, 2, 3)}
    outputs = export.export_all(highlights, "source.mp4", generate_seo=False)
    assert 2 <= state["max"] <= export.ANALYSIS_WORKERS
    assert rendered == [("clip1", "clip1"), ("clip2", "clip2"), ("clip3", "clip3")]  # analysis matched to its clip
    assert [p.stem for p in outputs] == ["clip1", "clip2", "clip3"]


def test_analysis_failure_is_held_with_its_reason_and_siblings_continue(tmp_path, monkeypatch):
    export = _setup(monkeypatch, tmp_path, workers=1)

    def analyse(video, start, end, transcript_segments=None, clip_id="clip"):
        if clip_id == "clip2":
            raise RuntimeError("detector exploded")
        return {"export_strategy": {}}

    def render(source, start, end, output, clip_id, **kwargs):
        Path(output).write_bytes(b"encoded")
        return output

    monkeypatch.setattr(export, "analyze_clip", analyse)
    monkeypatch.setattr(export, "export_clip", render)
    highlights = {f"clip{n}": {"start": 10 * n, "end": 10 * n + 8, "text": "India cricket"} for n in (1, 2, 3)}
    with pytest.raises(export.ExportBatchError) as error:
        export.export_all(highlights, "source.mp4", generate_seo=False)
    assert [p.stem for p in error.value.exported] == ["clip1", "clip3"]
    assert any("clip2: analysis failed: RuntimeError: detector exploded" in f for f in error.value.failures)


def test_analysis_ffmpeg_commands_are_capped_at_two_threads(monkeypatch):
    import frame_analyzer
    seen = []

    def fake_run(cmd, timeout=15):
        seen.append(list(cmd))
        return None

    monkeypatch.setattr(frame_analyzer, "_run_cmd", fake_run)
    frame_analyzer._detect_face_at_timestamp("v.mp4", 1.0, 320, 180)
    frame_analyzer._sample_brightness_series("v.mp4", 0.0, 5.0)
    frame_analyzer.detect_layout("v.mp4", 0.0, 5.0)
    frame_analyzer.detect_dead_air("v.mp4", 0.0, 5.0)
    assert len(seen) >= 4
    for cmd in seen:
        assert cmd[0] == "ffmpeg" and "-threads" in cmd
        assert cmd[cmd.index("-threads") + 1] == "2"
        assert cmd.index("-threads") < cmd.index("-i")  # an input option: caps the decoder


# ── R14: every libx264 command in centre_export carries -threads ────────────────

@pytest.mark.parametrize("background", ["blur", "black"])
@pytest.mark.parametrize("with_cards", [True, False])
def test_every_centre_x264_command_has_explicit_threads(monkeypatch, tmp_path, background, with_cards):
    from automation import centre_export as ce
    from automation.caption_engine import CaptionCard
    monkeypatch.setattr("automation.gameplay_export._duration", lambda path: 120.0)
    monkeypatch.setattr("automation.gameplay_export.source_audio_filter",
                        lambda source, start, duration: ("anull", {"method": "stub"}))
    cards = [CaptionCard(str(tmp_path / "c0.png"), 0.0, 1.2, "KYA"),
             CaptionCard(str(tmp_path / "c1.png"), 1.2, 3.0, "BHAI")] if with_cards else []
    cmd, _ = ce.build_command("src.mp4", 10.0, 14.0, tmp_path / "out.mp4",
                              {"source_dimensions": {"width": 1920, "height": 1080}}, cards,
                              {"fps": 30, "centre": {"background": background}})
    x264 = [i for i, token in enumerate(cmd) if token == "libx264"]
    assert x264, "expected a libx264 encode"
    for i in x264:
        assert cmd[i - 1] == "-c:v" and cmd[i + 1] == "-threads"
        assert cmd[i + 2] == str(ce.X264_THREADS) == "4"
