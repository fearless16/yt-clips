import json

from automation import post_edit as pe


def test_long_silences_shrink_to_a_breath_on_whole_frames():
    keeps = pe.plan_keeps(None, [(2.0, 3.0), (5.0, 5.3)], 10.0)
    # 1.0 s pause -> keep 0.12 s each side; the 0.3 s pause stays
    assert keeps == [(0.0, round(64 / 30, 4)), (round(86 / 30, 4), 10.0)]
    assert all(abs(x * 30 - round(x * 30)) < 0.01 for keep in keeps for x in keep)


def test_head_and_tail_silence():
    keeps = pe.plan_keeps(None, [(0.0, 1.5), (8.0, float("inf"))], 10.0)
    assert keeps[0][0] == round(41 / 30, 4)              # head cut from 0, breath before speech
    assert keeps[-1][1] == 8.5                           # half a second kept after the last word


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
    assert "trim=start=3.000:end=6.000" in graph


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
