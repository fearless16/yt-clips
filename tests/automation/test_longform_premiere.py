import json
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import pytest

from automation.longform import premiere, render

CHAPTERS = [{"title": "Toss & drama", "start": 0.0, "end": 45.839},
            {"title": "हार्दिक  की बात", "start": 45.839, "end": 95.5},
            {"title": "End", "start": 95.5, "end": 120.02}]


def _edit(tmp_path, chapters=CHAPTERS):
    folder = tmp_path / "my edit"
    folder.mkdir()
    (folder / "longform.mp4").write_bytes(b"video")
    (folder / "render.json").write_text(json.dumps(
        {"title": "T <1>", "duration": 120.02, "chapters": chapters}), encoding="utf-8")
    return folder


def test_handoff_is_one_gapless_timeline_with_linked_sound_and_markers(tmp_path):
    folder = _edit(tmp_path)
    root = ET.parse(premiere.write_handoff(folder)).getroot()
    assert root.findtext("sequence/name") == "T <1>"
    tracks = root.findall("sequence/media/video/track") + root.findall("sequence/media/audio/track")
    assert len(tracks) == 3
    for track in tracks:
        spans = [(int(c.findtext("start")), int(c.findtext("end"))) for c in track]
        assert spans == [(0, 1375), (1375, 2865), (2865, 3600)]
        assert all(c.findtext("in") == c.findtext("start") and c.findtext("out") == c.findtext("end") for c in track)
    ids = {c.get("id") for c in root.iter("clipitem")}
    assert len(ids) == 9 and {link.text for link in root.iter("linkclipref")} == ids
    assert [m.findtext("name") for m in root.findall("sequence/marker")] == ["Toss & drama", "हार्दिक की बात", "End"]
    urls = [u.text for u in root.iter("pathurl")]
    assert len(urls) == 1 and " " not in urls[0]
    assert unquote(urls[0]).endswith("my edit/longform.mp4")


def test_handoff_refuses_chapters_that_do_not_move_forward(tmp_path):
    folder = _edit(tmp_path, [CHAPTERS[0], {"title": "B", "start": 50.0}, {"title": "C", "start": 50.0}])
    with pytest.raises(ValueError, match="forward timeline"):
        premiere.write_handoff(folder)


@pytest.mark.parametrize("broken", [False, True])
def test_a_failed_handoff_never_costs_the_finished_video(tmp_path, monkeypatch, broken):
    def fake_parts(source, segments, parts_dir, preset):
        return [{"chapter": s["chapter"], "file": f"part0{i}.mp4", "duration": 20.0, "removed_seconds": 0.0,
                 "abuse_cut": False}
                for i, s in enumerate(segments)], {"parts_taken_out": []}, "libx264"

    monkeypatch.setattr(render, "_make_parts", fake_parts)
    monkeypatch.setattr(render.audio_check, "find_abuse", lambda *a: {"spans": {}, "heard": [], "passes": 2})
    monkeypatch.setattr(render.subprocess, "run", lambda cmd, **kwargs: open(cmd[-1], "wb").close())
    monkeypatch.setattr(render.pe, "_duration", lambda path: 40.0)
    if broken:
        monkeypatch.setattr(render.premiere, "write_handoff", lambda folder: 1 / 0)
    made = render.render_plan("in.mp4", {"title": "T", "segments": [{"chapter": "A"}, {"chapter": "B"}]}, tmp_path)
    assert (tmp_path / "longform.mp4").is_file()
    assert (tmp_path / "premiere.xml").is_file() is not broken
    assert ("ZeroDivisionError" in made.get("premiere_handoff_error", "")) is broken
