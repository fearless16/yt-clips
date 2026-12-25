"""thumbs-v1 acceptance tests (spec section 3 (i)); Chromium renders are real, detectors are stubbed."""

import json
import threading
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image, ImageDraw

from automation import html_render
from automation.thumbs import cutout, engine, frames, render
from automation.thumbs.cutout import CutoutFailed
from automation.thumbs.frames import (CoverError, CoverTextInvalid, FrameCandidate, NoUsableFrame,
                                      choose_templates)

W, H = 1920, 1080
FACE = [800, 160, 320, 400]


def make_frame(path: Path, size=(W, H), hair_top=30):
    """A host on a blue wall: brown hair, skin, dark red jacket running off the frame. Person = red > blue."""
    image = Image.new("RGB", (W, H), (70, 110, 150))
    draw = ImageDraw.Draw(image)
    for y in range(0, H, 6):                            # texture so the wall is not a flat colour
        draw.line([(0, y), (W, y)], fill=(70 + y % 40, 110, 150 - y % 30))
    x, y, w, h = FACE
    draw.polygon([(x - 10, 560), (x + w + 10, 560), (W, 900), (W, H), (0, H), (0, 900)], fill=(62, 40, 34))
    draw.ellipse([x - 40, hair_top, x + w + 40, y + 260], fill=(70, 44, 22))
    draw.ellipse([x, y, x + w, y + h], fill=(224, 172, 140))
    image.resize(size).save(path, quality=95)
    return path


@pytest.fixture(autouse=True)
def fake_person_mask(request, monkeypatch):
    """The synthetic host is found by colour; `real_model` tests use the shipped segmenter."""
    if "real_model" not in request.keywords:
        monkeypatch.setattr(cutout, "person_probability",
                            lambda rgb: (rgb[..., 0].astype(int) > rgb[..., 2].astype(int) + 8).astype(np.float32))


def _open(size):
    return frames._Clean(np.zeros((size[1] // 8 + 1, size[0] // 8 + 1), bool))


def candidate(path: Path, *, t=1.0, score=3.0, host=None, face=None, size=(W, H)):
    face = face or FACE
    plan = frames.plan_layout(size, face, _open(size), frames.resolve())
    assert plan, "fixture must have a layout"
    return FrameCandidate(t=t, path=str(path), face=face, upscale=plan["upscale"], sharpness=.7, eyes_open=.9,
                          gaze_down=.0, yaw=.0, energy=.3, host_similarity=host, overlay_mask_coverage=0.0,
                          layout=plan["layout"], window=plan["window"],
                          face_frac=plan["face_frac"], score=score, source_size=size)


@pytest.fixture
def frame(tmp_path):
    return candidate(make_frame(tmp_path / "f.jpg"))


def test_template_choice_is_pure_complete_and_can_be_overridden():
    files = {p.stem for p in render.TEMPLATE_DIR.glob("*.html")}
    assert set(frames.TEMPLATES) == files == {"glow", "burst", "neon", "newspaper", "poster"}
    for order in frames.TEMPLATE_ORDER.values():
        assert sorted(order) == sorted(files)                     # a failing template always has a replacement
    assert [choose_templates(k)[0] for k in ("moment", "debate", "comedy", "news")] == [
        "burst", "newspaper", "poster", "newspaper"]
    assert files == {t for order in frames.TEMPLATE_ORDER.values() for t in order[:3]}      # each one gets used
    assert choose_templates("anything-else") == choose_templates("debate")
    assert choose_templates("moment", ["neon", "glow"]) == ["neon", "glow"]
    with pytest.raises(CoverError, match="shock"):
        choose_templates("moment", ["shock"])


def test_pick_frames_single_decode(tmp_path):
    scratch = tmp_path / "scratch"
    make_frame(tmp_path / "seed.jpg")

    def fake_run(cmd, **kwargs):
        assert cmd[0] == "ffmpeg"
        for i in range(1, 9):
            (scratch / f"f_{i:03d}.jpg").write_bytes((tmp_path / "seed.jpg").read_bytes())
        return mock.Mock(returncode=0)

    with mock.patch("automation.thumbs.frames.subprocess.run", side_effect=fake_run) as run:
        out = frames.pick_frames(tmp_path / "src.mp4", 10.0, 30.0, count=8, scratch=scratch, seed=1,
                                 face_fn=lambda a: ([int(v * a.shape[1] / W) for v in FACE],
                                                    {"smile": .5, "jaw_open": .2, "brow_up": .1, "eye_wide": 0,
                                                     "blink": .05, "look_down": 0, "yaw": .05}),
                                 text_fn=lambda a: [], host_fn=lambda img, face: .9)
    assert run.call_count == 1
    assert len(out) == 8 and all(c.layout for c in out)
    assert [c.t for c in out] == sorted(c.t for c in out) or out[0].score >= out[-1].score
    assert frames.time_grid(10.0, 30.0, 8) == frames.time_grid(10.0, 30.0, 8)


def test_window_shows_hair_and_jacket_and_is_wide_enough_for_the_canvas():
    s = frames.resolve()
    for size, face in (((W, H), FACE), ((3840, 2160), [1569, 501, 702, 852])):
        plan = frames.plan_layout(size, face, _open(size), s)
        x, y, w, h = plan["window"]
        assert plan["layout"] == "cutout" and plan["upscale"] <= s["max_upscale"]
        assert y <= max(0, face[1] - .5 * face[3]) and y + h > face[1] + 1.4 * face[3]        # hair above, jacket below
        assert w * plan["upscale"] >= 1079
    assert frames.plan_layout((W, H), [900, 300, 40, 50], _open((W, H)), s)["upscale"] <= s["max_upscale"]


def test_window_avoids_side_panels_and_a_bottom_callout():
    size = (3840, 2160)
    mask = np.zeros((270, 480), bool)
    mask[:, :120] = mask[:, 360:] = True
    mask[1560 // 8:, 130:] = True                                 # callout 40 px under the chin
    clean = frames._Clean(mask)
    plan = frames.plan_layout(size, [1509, 612, 756, 906], clean, frames.resolve())
    assert clean.covered(*plan["window"]) == 0 and plan["window"][1] + plan["window"][3] == 1560


def test_a_bar_above_the_head_costs_only_its_own_rows_of_hair():
    """Run 3 clip2 (2026-12-17): a stream bar over the head rows pushed the window top to the forehead (y=161)."""
    mask = np.zeros((136, 241), bool)
    mask[:12, 75:138] = True                                      # a bar 0-96 px tall over the head columns
    plan = frames.plan_layout((W, H), [670, 249, 360, 439], frames._Clean(mask), frames.resolve())
    assert plan and plan["window"][1] <= 104


def test_no_window_when_a_panel_would_cut_the_shoulder_inside_the_canvas():
    mask = np.zeros((270, 480), bool)
    mask[:, (1569 + 702 + 60) // 8:] = True                       # panel right beside the cheek
    assert frames.plan_layout((3840, 2160), [1569, 501, 702, 852], frames._Clean(mask), frames.resolve()) is None


def test_panel_margin_covers_chrome_wider_than_its_text():
    """2026-12-12 stream: last detected word of the score panel ends at x=975, the header bar at x=1142 of 3840."""
    from automation import cover_frames as cf
    mask = frames._widen(cf.overlay_mask((3840, 2160), [[[891, 219, 975, 261]]]),
                         frames.resolve()["overlay_side_margin"])
    assert mask[240 // 8, :1142 // 8 + 1][975 // 8:].all() and not mask[240 // 8, 1300 // 8]


def test_decoded_frame_is_the_one_at_its_grid_time(tmp_path):
    """round=near delivered every frame half a grid step late (up to 4.9 s)."""
    import subprocess
    video = tmp_path / "ramp.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=160x90:r=10:d=40,format=gray,geq=lum='20+5*T'", "-pix_fmt", "yuv420p",
                    "-color_range", "pc", "-crf", "4", str(video)], check=True)
    for start, end, count in ((2, 38, 8), (0, 40, 4)):
        got = frames._decode(video, start, end, count, tmp_path / f"d{count}")
        assert [t for t, _ in got] == frames.time_grid(start, end, count)
        for t, path in got:
            shown = (np.asarray(Image.open(path).convert("L")).mean() - 20) / 5
            assert abs(shown - t) < .4, (t, shown)


def test_overlay_mask_blocks_every_layout():
    mask = np.ones((H // 8 + 1, W // 8 + 1), bool)
    assert frames.plan_layout((W, H), FACE, frames._Clean(mask), frames.resolve()) is None


@pytest.mark.slow
def test_render_deterministic(tmp_path, frame):
    a = render.render_cover("burst", frame, "Sach Bol Diya", out_png=tmp_path / "a.png")
    b = render.render_cover("burst", frame, "Sach Bol Diya", out_png=tmp_path / "b.png")
    assert a["sha256"] == b["sha256"]
    assert Image.open(tmp_path / "a.png").size == (1080, 1920)
    assert a["title_bottom"] <= 1580 and a["chromium_version"]


@pytest.mark.parametrize("name", frames.TEMPLATES)
@pytest.mark.slow
def test_every_template_keeps_hair_face_and_title_in_frame(tmp_path, frame, name):
    for text, lines in (("Paise Mat Lagao", ["PAISE", "MAT LAGAO"]), ("Suryavanshi", ["SURYAVANSHI"])):
        d = render.render_cover(name, frame, text, out_png=tmp_path / "t.png")
        assert d["design"] == f"thumbs-v1/{name}" and d["title_lines"] == lines
        assert d["hair_y"] >= 24                                              # the full hair is on the canvas
        x, y, w, h = d["face_box"]
        assert x >= 40 and x + w <= 1040 and d["face_canvas_chin_y"] < 1300
        assert d["font_size"] >= frames.resolve()["title_font_min"] and d["title_bottom"] <= 1580
        for bx, by, bw, bh in d["title_boxes"]:
            assert bx >= 0 and bx + bw <= 1080
            assert by > y + h * .9 or by + bh < y                             # no line over the face
        assert engine._text_metrics(tmp_path / "t.png", d)["title_contrast"] >= 3


@pytest.mark.slow
def test_jacket_continues_to_the_canvas_edges_and_bottom(tmp_path, frame):
    """Owner 2026-12-12: the body must not end in a visible chest cut."""
    render.render_cover("burst", frame, "Sach Bol Diya", out_png=tmp_path / "b.png", work_dir=tmp_path / "work")
    host = np.asarray(Image.open(tmp_path / "work" / "host.png")).astype(float)
    alpha = host[..., 3]
    assert (alpha[1500:, [2, 540, 1077]] > 250).all()                         # both edges and the bottom are body
    body = host[1100:, 540, :3].mean(1)
    assert np.abs(np.diff(body)).max() < 6                                    # no seam where the source ends


@pytest.mark.slow
def test_cut_hair_is_never_shown_with_space_above(tmp_path):
    cropped = candidate(make_frame(tmp_path / "c.jpg", hair_top=-60))
    d = render.render_cover("glow", cropped, "Sach Bol Diya", out_png=tmp_path / "g.png")
    assert d["hair_cut_by_frame"] and d["hair_y"] <= 1
    with pytest.raises(CutoutFailed, match="cuts the hair"):
        render.render_cover("poster", cropped, "Sach Bol Diya", out_png=tmp_path / "p.png")


def test_whole_hair_setting_refuses_a_frame_that_cuts_it(tmp_path):
    cropped = candidate(make_frame(tmp_path / "c.jpg", hair_top=-60))
    with pytest.raises(CutoutFailed, match="cuts the hair"):
        render.render_cover("glow", cropped, "Sach Bol Diya", out_png=tmp_path / "g.png", settings={"free_hair": True})


def test_a_panel_beside_the_head_does_not_cost_the_hair():
    size, face = (3840, 2160), [1569, 501, 702, 852]
    mask = np.zeros((270, 480), bool)
    mask[:400 // 8, 2500 // 8:] = True                            # a bar at the top right, clear of the head
    clean = frames._Clean(mask)
    plan = frames.plan_layout(size, face, clean, frames.resolve())
    assert plan["window"][1] <= face[1] - .4 * face[3] and plan["head_span"][1] <= 2500
    assert frames.window_coverage(clean, plan["window"], plan["head_span"]) == 0


def test_the_host_under_a_panel_beside_the_head_is_refused(frame):
    x, y, w, h = frame.face
    with pytest.raises(CutoutFailed, match="beside the head"):
        cutout.cut_host(frame.path, frame.window, frame.face, head_span=[x + w // 4, x + 3 * w // 4, y + h // 2])


def test_cutout_without_a_person_fails_with_numbers(frame):
    with pytest.raises(CutoutFailed, match="0% of the face"):
        cutout.cut_host(frame.path, frame.window, frame.face, lambda rgb: np.zeros(rgb.shape[:2], np.float32))


@pytest.mark.real_model
def test_shipped_segmenter_loads(tmp_path):
    prob = cutout.person_probability(np.asarray(Image.open(make_frame(tmp_path / "m.jpg")).resize((480, 270))))
    assert prob.shape == (270, 480) and prob.min() >= -.01 and prob.max() <= 1.01


@pytest.mark.slow
def test_face_sharpness_metric_is_on_the_ranker_scale(tmp_path, frame):
    """The engine used to send a 0-1 value into a norm of 1.0-3.0, so sharpness never counted."""
    from automation.ranker import metrics_image
    d = render.render_cover("glow", frame, "Sach Bol Diya", out_png=tmp_path / "s.png")
    sharp = metrics_image.face_sharpness(tmp_path / "s.png", d["face_box"])
    full = metrics_image.image_metrics(tmp_path / "s.png", face_box=d["face_box"], title="Sach Bol Diya",
                                       safe_area=(0, 0, 1080, 1580), title_box=d["title_box"], upscale=1.0,
                                       ocr_fn=lambda rgb: "SACH BOL DIYA")
    assert sharp == full["face_sharpness"]
    Image.open(tmp_path / "s.png").resize((108, 192)).resize((1080, 1920)).save(tmp_path / "soft.png")
    assert metrics_image.face_sharpness(tmp_path / "soft.png", d["face_box"]) < sharp


@pytest.mark.slow
def test_poster_never_hides_a_long_first_line_behind_the_head(tmp_path, frame):
    design = render.render_cover("poster", frame, "Rahul Aaya Toh MI Support Band", out_png=tmp_path / "p.png")
    assert len(design["title_boxes"]) == 2
    assert min(box[1] for box in design["title_boxes"]) >= design["face_canvas_chin_y"]


@pytest.mark.parametrize("name", ["glow", "burst", "neon", "newspaper"])     # poster: line 1 runs behind the head by design
@pytest.mark.slow
def test_title_legible_at_feed_size(tmp_path, frame, name):
    d = render.render_cover(name, frame, "Sach Bol Diya", out_png=tmp_path / "t.png")
    assert engine._ocr_similarity(tmp_path / "t.png", "Sach Bol Diya", (270, 480), d["title_boxes"]) >= 0.8


@pytest.mark.slow
def test_text_overflow_raises_render_overflow(tmp_path, frame):
    with pytest.raises(html_render.RenderOverflow):
        render.render_cover("glow", frame, "Supercalifragilistic Extraordinarilyy Unbelievableness",
                            out_png=tmp_path / "o.png")
    mid = render.render_cover("glow", frame, "Chhakka Chhakka Chhakka", out_png=tmp_path / "m.png")
    assert mid["title_box"][0] >= 0 and mid["title_box"][0] + mid["title_box"][2] <= 1080     # shrinks, never clips
    for bad in ("", "one two three four five six seven", "x" * 30):
        with pytest.raises(CoverTextInvalid):
            render.cover_words(bad)


def test_render_html_shares_the_caption_lock():
    from automation import caption_engine
    assert html_render._PLAYWRIGHT_LOCK is caption_engine._PLAYWRIGHT_LOCK


def test_render_html_from_three_threads(tmp_path):
    results, errors = [], []

    def work(i):
        try:
            results.append(html_render.render_html("<body style='margin:0;background:#246'>x</body>", size=(64, 64),
                                                   out_png=tmp_path / f"{i}.png", transparent=False,
                                                   assets_dir=tmp_path / f"a{i}")["sha256"])
        except Exception as exc:  # pragma: no cover
            errors.append(repr(exc))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(3)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not errors and len(set(results)) == 1 and len(results) == 3


def seed_clip(directory: Path, stem: str, source: Path, *, text="Sach Bol Diya"):
    clip = directory / f"{stem}.mp4"
    clip.write_bytes(b"video")
    clip.with_name(f"{stem}_edit.json").write_text(json.dumps(
        {"source_path": str(source), "source_start": 0.0, "source_end": 20.0, "text": "what a six"}))
    clip.with_name(f"{stem}_metadata.json").write_text(json.dumps(
        {"title": "Six", "description": "d", "cover_text": text}))
    return clip


def stub_picker(path, host=None):
    def pick(source, start, end, *, count, scratch, seed, settings, host_fn):
        return [candidate(path, t=2.0, score=3.0, host=host), candidate(path, t=9.0, score=2.0),
                candidate(path, t=15.0, score=1.0)]
    return pick


@pytest.mark.slow
def test_build_covers_installs_rank_one_and_release_review_binds_it(tmp_path):
    from automation import release_review
    src = make_frame(tmp_path / "src.jpg")
    clip = seed_clip(tmp_path, "clip1", src)
    result = engine.build_covers(clip, picker=stub_picker(src), settings={"legibility_ocr": False})
    rank = json.loads(clip.with_name("clip1_cover_rank.json").read_text("utf-8"))
    assert rank["engine"] == "thumbs-v1" and rank["format"] == "9:16" and rank["review_status"] == "NOT CHECKED"
    assert len(rank["variants"]) == 3 and rank["installed"] == rank["ranking"]["order"][0] == result.installed
    # R15: the rank-1 variant is what was installed
    winner = next(v for v in rank["variants"] if v["variant_id"] == rank["installed"])
    installed = Image.open(clip.with_name("clip1_thumb.jpg"))
    reference = Image.open(winner["png"]).convert("RGB")
    assert installed.size == (1080, 1920)
    assert np.abs(np.asarray(installed, float) - np.asarray(reference, float)).mean() < 3
    assert clip.with_name("clip1_thumb.jpg").stat().st_size <= 2_000_000
    assert [v["template"] for v in rank["variants"]] == ["burst", "glow", "poster"]     # "what a six" -> moment
    paths = release_review._base_paths(clip, src)
    hashes = release_review._hashes(paths)
    assert {"cover", "cover_plan"} <= set(hashes)
    evidence = json.loads(clip.with_name("clip1_cover.json").read_text("utf-8"))
    assert evidence["design"]["design"].startswith("thumbs-v1/")
    assert evidence["cover_sha256"] == engine.sha256(clip.with_name("clip1_thumb.jpg"))     # seo tells our cover by it
    assert not list(tmp_path.glob(".clip1-*"))                    # scratch cleaned up


@pytest.mark.slow
def test_rank_fallback_records_reason_and_demotes_non_host(tmp_path):
    src = make_frame(tmp_path / "src.jpg")
    clip = seed_clip(tmp_path, "clip1", src)

    def pick(source, start, end, *, count, scratch, seed, settings, host_fn):
        # the best frame-score belongs to a face that does not match the host (R4)
        return [candidate(src, t=2.0, score=9.0, host=.05), candidate(src, t=9.0, score=2.0, host=.9),
                candidate(src, t=15.0, score=1.0, host=.9)]

    def no_ranker(variants, kind):
        raise ImportError("automation.ranker missing")

    result = engine.build_covers(clip, picker=pick, rank_fn=no_ranker, settings={"legibility_ocr": False})
    assert result.ranking["method"] == "frame-score-fallback: ImportError"
    rank = json.loads(clip.with_name("clip1_cover_rank.json").read_text("utf-8"))
    worst = next(v for v in rank["variants"] if v["hard"]["host_match"] is False)
    assert rank["installed"] != worst["variant_id"] and rank["ranking"]["order"][-1] == worst["variant_id"]


def test_near_tie_installs_the_better_face_but_a_clear_win_stands():
    rows = [{"variant_id": v, "frame_t": 1.0, "hard": {}, "metrics": {"frame_score": f}}
            for v, f in (("v01", 3.9), ("v02", 3.6), ("v03", 3.4))]
    near = lambda variants, kind: {"order": ["v03", "v01", "v02"], "scores": {"v03": .913, "v01": .909, "v02": .80}}
    clear = lambda variants, kind: {"order": ["v03", "v01", "v02"], "scores": {"v03": .95, "v01": .90, "v02": .80}}
    got = engine._rank(rows, near, .02)
    assert got["order"] == ["v01", "v03", "v02"] and got["method"].endswith("+frame-score-tiebreak")
    assert engine._rank(rows, clear, .02)["order"][0] == "v03"


@pytest.mark.slow
def test_ranker_error_is_visible_not_silent(tmp_path):
    src = make_frame(tmp_path / "src.jpg")
    clip = seed_clip(tmp_path, "clip1", src)

    def bad_ranker(variants, kind):
        raise ValueError("missing metric: ocr_similarity")

    result = engine.build_covers(clip, picker=stub_picker(src), rank_fn=bad_ranker, settings={"legibility_ocr": False})
    assert result.ranking["method"] == "frame-score-fallback: ValueError: missing metric: ocr_similarity"


@pytest.mark.slow
def test_failed_cutouts_move_to_the_next_frame_and_stay_visible(tmp_path):
    src, cropped = make_frame(tmp_path / "src.jpg"), make_frame(tmp_path / "crop.jpg", hair_top=-60)
    clip = seed_clip(tmp_path, "clip1", src)
    pick = lambda *a, **k: [candidate(cropped, t=2.0, score=3.0), candidate(src, t=9.0, score=2.0)]
    engine.build_covers(clip, picker=pick, settings={"legibility_ocr": False, "templates": ["poster", "neon"]})
    rank = json.loads(clip.with_name("clip1_cover_rank.json").read_text("utf-8"))
    assert [(v["template"], v["frame_t"]) for v in rank["variants"]] == [("poster", 9.0), ("neon", 9.0)]
    assert rank["skipped"] and rank["skipped"][0].startswith("poster t=2.0: CutoutFailed")


def test_no_cutout_at_all_is_a_named_failure(tmp_path, monkeypatch):
    src = make_frame(tmp_path / "src.jpg")
    clip = seed_clip(tmp_path, "clip1", src)
    monkeypatch.setattr(cutout, "person_probability", lambda rgb: np.zeros(rgb.shape[:2], np.float32))
    with pytest.raises(NoUsableFrame, match="CutoutFailed"):
        engine.build_covers(clip, picker=stub_picker(src))
    assert not clip.with_name("clip1_thumb.jpg").exists()
    monkeypatch.undo()


def test_no_usable_frame_when_nothing_is_feasible(tmp_path):
    src = make_frame(tmp_path / "src.jpg")
    clip = seed_clip(tmp_path, "clip1", src)
    dead = lambda *a, **k: [FrameCandidate(t=1.0, path=str(src), face=None, upscale=0.0, sharpness=0, eyes_open=0,
                                           gaze_down=0, yaw=0, energy=0, host_similarity=None,
                                           overlay_mask_coverage=0.0)]
    with pytest.raises(NoUsableFrame):
        engine.build_covers(clip, picker=dead)
    assert not clip.with_name("clip1_thumb.jpg").exists()


@pytest.mark.slow
def test_the_whole_stream_is_searched_first_and_the_clip_only_when_it_gives_nothing(tmp_path):
    src = make_frame(tmp_path / "src.jpg")
    clip = seed_clip(tmp_path, "clip1", src)
    seen, good = [], candidate(src, t=130.0, host=.9)
    limits = lambda s: (s["max_upscale"], s["max_shift"])

    def stream(source, *, scratch, seed, settings, host_fn, avoid):
        seen.append(("stream", *limits(settings)))
        return [frames.replace(good, layout=None)]

    def from_clip(source, start, end, *, count, scratch, seed, settings, host_fn):
        seen.append(("clip", *limits(settings)))
        return [good if settings["max_shift"] == 200 else frames.replace(good, layout=None)]

    def build(**kwargs):
        seen.clear()
        engine.build_covers(clip, variants=1, settings={"legibility_ocr": False}, **kwargs)
        cover = json.loads(clip.with_name("clip1_cover.json").read_text("utf-8"))
        return cover["frame_search"], cover["selected"]["t"]

    assert build(picker=from_clip, stream_picker=stream) == ("clip, looser layout", 130.0)
    assert seen == [("stream", 1.3, 120), ("stream", 1.5, 200), ("clip", 1.3, 120), ("clip", 1.5, 200)]
    somebody_else = candidate(src, t=140.0, score=9.0, host=.1)
    found = lambda *a, **k: seen.append("stream") or [somebody_else, good]
    assert build(picker=from_clip, stream_picker=found) == ("whole stream", 130.0) and seen == ["stream"]
    broken = mock.Mock(side_effect=frames.subprocess.CalledProcessError(1, "ffmpeg"))        # a damaged spot in the stream
    assert build(picker=stub_picker(src), stream_picker=broken) == ("clip", 2.0)
    assert build(picker=stub_picker(src)) == ("clip", 2.0)                    # a caller with its own picker: clip only


def scan(monkeypatch, tmp_path, faces, blocked=(), **settings):
    """scan_stream on fake frames: `faces` is a list of (face, expression) in time order, 20 s apart."""
    source = tmp_path / "stream.mp4"
    source.write_bytes(b"stream")
    paths = []
    for i in range(len(faces)):
        Image.new("RGB", (64, 36), (i, 0, 0)).save(tmp_path / f"{i}.png")
        paths.append((i * 20.0, tmp_path / f"{i}.png"))
    monkeypatch.setattr(frames, "_SCANS", {})
    monkeypatch.setattr(frames, "_duration", lambda s: 20.0 * len(faces))
    grabs = mock.Mock(return_value=paths)
    monkeypatch.setattr(frames, "_grab", grabs)
    monkeypatch.setattr(frames, "face_blocked", lambda rgb, face: .5 if rgb[0, 0, 0] in blocked else 0.0)
    monkeypatch.setattr("automation.cover_frames.score_frame", lambda f, rgb: f.expression["smile"])
    s = frames.resolve(settings)
    look = lambda rgb: faces[rgb[0, 0, 0]]
    rows = frames.scan_stream(source, tmp_path / "scan", s, face_fn=look)
    assert frames.scan_stream(source, tmp_path / "scan", s, face_fn=look) is rows and grabs.call_count == 1
    return rows, s


def test_scan_puts_eyes_to_the_lens_and_whole_hair_before_a_bigger_smile(monkeypatch, tmp_path):
    calm = {"smile": .5, "jaw_open": .05, "blink": .1, "look_down": .05, "yaw": .1, "pitch": 5, "lid": .28, "gaze_up": .09}
    low, high = [20, 12, 10, 12], [20, 4, 10, 12]
    faces = [(low, calm),                                             # 0 s: lens and room for the hair
             (high, {**calm, "smile": .9}),                           # 20 s: hair above the picture
             (low, {**calm, "smile": 1.0, "gaze_up": .03}),           # 40 s: eyes on the chat
             (low, {**calm, "pitch": 30}),                            # 60 s: head bent down
             (low, {**calm, "lid": .1}),                              # 80 s: eyes nearly shut
             (low, {**calm, "jaw_open": .5}),                         # 100 s: in the middle of a word
             (low, {**calm, "smile": .4}),                            # 120 s: a hand before the face
             (None, {}),                                              # 140 s: nobody
             (low, {**calm, "smile": .3})]                            # 160 s
    rows, s = scan(monkeypatch, tmp_path, faces, blocked=(6,))
    assert [r["t"] for r in rows if r["good"]] == [0.0, 160.0, 20.0] and len(rows) == 8
    assert frames.best_times(rows, s) == [0.0, 160.0, 20.0]
    assert frames.best_times(rows, s, avoid=[10.0]) == [160.0]        # another clip already shows that moment
    assert frames.best_times(rows, s, most=1) == [0.0]
    assert frames.best_times(rows, {**s, "stream_gap_s": 30}) == [0.0, 160.0]


def test_more_of_the_stream_is_read_until_enough_heads_are_free_of_panels(monkeypatch, tmp_path, frame):
    lens = frames.replace(frame, gaze_up=.1)
    cut = frames.replace(lens, window=[0, FACE[1], W, H - FACE[1]], score=9.0)              # a panel over the hair
    assert frames._free_head(lens) and not frames._free_head(cut) and not frames._free_head(frames.replace(lens, layout=None))
    monkeypatch.setattr(frames, "scan_stream", lambda *a, **k: [{"t": 20.0 * i, "good": True} for i in range(9)])
    waves = []

    def pick(source, start, end, *, times, **kwargs):
        waves.append(times)
        if len(waves) == 1:
            return [cut]
        return [frames.replace(lens, t=times[0], score=1.0), frames.replace(lens, t=times[1], score=5.0, gaze_up=.03)]

    monkeypatch.setattr(frames, "pick_frames", pick)
    s = frames.resolve({"stream_candidates": 2, "stream_free_heads": 2})
    found = frames.pick_stream_frames(tmp_path / "s.mp4", scratch=tmp_path, seed=1, settings=s)
    assert waves == [[0.0, 20.0], [40.0, 60.0]]
    assert [c.t for c in found] == [40.0, 60.0, 1.0]                  # free head, then eyes to the lens, then the score
    monkeypatch.setattr(frames, "scan_stream", lambda *a, **k: [{"t": 0.0, "good": False}])
    with pytest.raises(NoUsableFrame, match="no good face"):
        frames.pick_stream_frames(tmp_path / "s.mp4", scratch=tmp_path, seed=1, settings=s)


def test_frames_of_other_clips_of_the_same_stream_are_not_used_again(tmp_path):
    stream, other = tmp_path / "a.mp4", tmp_path / "b.mp4"
    for name, source, t in (("clip1", stream, 100.0), ("clip2", stream, 300.0), ("clip3", other, 500.0)):
        folder = tmp_path / "run" / name
        folder.mkdir(parents=True)
        (folder / f"{name}_cover.json").write_text(json.dumps({"source_path": str(source), "selected": {"t": t}}))
    (tmp_path / "run" / "clip3" / "old_cover.json").write_text("{")                         # half-written: ignored
    assert engine._used_times(tmp_path / "run" / "clip1" / "clip1.mp4", stream) == [300.0]


def test_a_dark_face_gets_the_light_of_the_owners_photos_and_black_stays_black():
    """Owner 2026-12-25: "the cover comes out blackish". Streams give skin L 38-54, his photos L 64."""
    import cv2
    face, s = [100, 120, 100, 120], frames.resolve()

    def host(skin):
        image = np.zeros((400, 300, 3), np.float32) + (12, 11, 12)                          # black hair and jacket
        image[120:240, 100:200] = skin
        return image

    def lab(image, y, x):
        return cv2.cvtColor((image / 255).astype(np.float32), cv2.COLOR_RGB2LAB)[y, x]

    dark, bright = host((125, 88, 70)), host((226, 178, 148))
    done = render.match_skin(dark, face, s)
    assert lab(dark, 180, 150)[0] < 45 and abs(lab(done, 180, 150)[0] - s["skin_light"]) < 1.5
    assert lab(done, 180, 150)[2] >= s["skin_warm"] - 1
    for y, x in ((40, 150), (350, 150)):                              # hair, jacket
        assert lab(done, y, x)[0] < 8
    assert abs(render.match_skin(bright, face, s) - bright).max() < 3                       # never past his photos


def test_only_the_bar_along_the_top_edge_gets_no_extra_room_below():
    mask = np.zeros((136, 241), bool)
    mask[:9, 80:120] = True                                           # stream bar
    mask[60:70, 10:30] = True                                         # panel lower down
    wide = frames._widen(mask, .034)
    assert wide[8, 100] and not wide[9:14, 100].any() and wide[4, 75]                       # sideways it still grows
    assert wide[58, 20] and wide[71, 20]


def test_invalid_cover_text_fails_before_decode(tmp_path):
    src = make_frame(tmp_path / "src.jpg")
    clip = seed_clip(tmp_path, "clip1", src, text="one two three four five six seven")
    boom = mock.Mock(side_effect=AssertionError("must not decode"))
    with pytest.raises(CoverTextInvalid):
        engine.build_covers(clip, picker=boom)
    assert issubclass(CoverTextInvalid, CoverError)


def test_thumbnail_py_delegates_when_flag_on(tmp_path, monkeypatch):
    import thumbnail
    src = make_frame(tmp_path / "src.jpg")
    clip = seed_clip(tmp_path, "clip1", src)
    calls = {}
    monkeypatch.setattr("automation.thumbs.engine.build_covers",
                        lambda c, **kw: calls.update(clip=c, **kw))
    generator = thumbnail.ThumbnailGenerator()
    generator.config = {"engine": "thumbs-v1", "variants": 3}
    generator._cover_evidence_path = tmp_path / "ev.json"
    assert generator._generate_source_cover(clip, {"cover_text": "x"}, tmp_path / "clip1_edit.json",
                                            tmp_path / "out.jpg") is True
    assert calls["clip"] == clip and calls["output_jpg"] == tmp_path / "out.jpg"


def test_cover_frame_prefers_a_closed_mouth_and_eyes_on_the_camera():
    """Owner 2026-12-17: a mid-word open mouth or eyes down at chat look ugly on a cover."""
    from automation import cover_frames as cf
    image = np.full((360, 640, 3), 128, np.uint8)
    image[100:250, 250:390] = np.random.default_rng(1).integers(0, 255, (150, 140, 3))
    calm = {"smile": .2, "jaw_open": .05, "brow_up": .1, "eye_wide": 0, "blink": .05, "look_down": 0, "yaw": .05}

    def score(**changes):
        frame = cf.FrameAnalysis(time=1.0, path="x", size=(640, 360), luma=128, face=[250, 100, 140, 150],
                                 expression={**calm, **changes})
        return cf.score_frame(frame, image)

    assert score(jaw_open=.6, smile=.35) < score()                   # talking, even with a little smile
    assert score(blink=.5, look_down=.6) < score()                   # eyes down at chat read as closed
    # Run 3 clip1: a laugh with teeth (jaw .18) beat a closed-mouth smile (jaw .08); a sharper laugh must still lose.
    assert score(jaw_open=.18, smile=.73) < score(jaw_open=.08, smile=.7) - .15
    # Owner 2026-12-25: eyes on the chat beside a smile. The iris height tells; an old analysis without it is neutral.
    assert score(gaze_up=.03) < score(gaze_up=.06) == score() < score(gaze_up=.1)
