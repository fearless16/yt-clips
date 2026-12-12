import json
import subprocess

import numpy as np

from automation import post_edit as pe


def test_remap_and_compose_timeline():
    keeps = [(0.0, 2.0), (3.0, 6.0)]
    assert pe.remap(1.0, keeps) == 1.0 and pe.remap(4.0, keeps) == 3.0 and pe.remap(2.5, keeps) == 2.0
    timeline = [{"source_start": 100.0, "source_end": 106.0, "speed": 1.0,
                 "output_start": 0.0, "output_end": 6.0}]
    assert pe.compose_timeline(timeline, keeps) == [
        {"source_start": 100.0, "source_end": 102.0, "speed": 1.0, "output_start": 0.0, "output_end": 2.0},
        {"source_start": 103.0, "source_end": 106.0, "speed": 1.0, "output_start": 2.0, "output_end": 5.0}]


def test_cut_command_joins_every_keep_with_audio_fades():
    cmd = pe.cut_command("in.mp4", "out.mp4", [(0.0, 2.0), (3.0, 6.0)])
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "concat=n=2:v=1:a=1" in graph and graph.count("afade=t=in") == 2
    assert "atrim=start=3.00000:end=6.00000" in graph


def test_every_kept_piece_has_exactly_the_planned_pictures(tmp_path):
    """Picture n is painted with level n, so the file itself says which pictures survived."""
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "color=black:s=64x64:r=30:d=3,format=gray,geq=lum='16+N*2'", "-f", "lavfi", "-i",
                    "sine=d=3:r=48000", "-c:v", "libx264", "-crf", "1", "-pix_fmt", "yuv420p", str(source)], check=True)
    pieces = [(0, 17), (25, 38), (43, 59), (64, 80)]
    keeps = [(round(a / 30, 4), round(b / 30, 4)) for a, b in pieces]
    subprocess.run(pe.cut_command(source, output, keeps, crf=1, preset="ultrafast"), check=True)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         check=True, capture_output=True).stdout
    levels = np.frombuffer(raw, np.uint8).reshape(-1, 64 * 64).mean(axis=1)
    source_raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-f", "rawvideo", "-pix_fmt", "gray",
                                 "-"], check=True, capture_output=True).stdout
    known = np.frombuffer(source_raw, np.uint8).reshape(-1, 64 * 64).mean(axis=1)
    shown = [int(np.abs(known - level).argmin()) for level in levels]
    assert shown == [n for a, b in pieces for n in range(a, b)]


def test_a_cut_check_that_cannot_run_still_has_every_field(monkeypatch):
    monkeypatch.setattr(pe.clean_cuts, "check", lambda *a, **k: 1 / 0)
    verdict = pe._cut_check("x.mp4", [], [], [], (0, 0, 1, 1), {})
    assert verdict["status"] == "REVIEW" and verdict["joins"] == []


def test_output_words_follow_the_timeline(tmp_path):
    captions = tmp_path / "c_captions.json"
    captions.write_text(json.dumps({"clip_source_start": 100.0, "words": [
        {"start": 100.5, "end": 100.9, "roman": "Bumrah"}, {"start": 104.0, "end": 104.3, "word": "out"}]}))
    timeline = [{"source_start": 100.0, "source_end": 102.0, "speed": 1.0, "output_start": 0.0, "output_end": 2.0},
                {"source_start": 103.0, "source_end": 106.0, "speed": 1.0, "output_start": 2.0, "output_end": 5.0}]
    assert pe.output_words(captions, timeline) == [{"start": 0.5, "end": 0.9, "text": "Bumrah"},
                                                   {"start": 3.0, "end": 3.3, "text": "out"}]


def test_failed_finish_keeps_the_original(tmp_path):
    clip = tmp_path / "clip1.mp4"
    clip.write_bytes(b"plain render")
    timeline = [{"source_start": 0.0, "source_end": 5.0, "speed": 1.0, "output_start": 0.0, "output_end": 5.0}]
    out, evidence = pe.finish_clip(clip, timeline, {})          # no captions file -> fails
    assert out == timeline and evidence["status"] == "failed" and clip.read_bytes() == b"plain render"
    assert pe.finish_clip(clip, timeline, {"export": {"finish": {"enabled": False}}})[1]["status"] == "disabled"
