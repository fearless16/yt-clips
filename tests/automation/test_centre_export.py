"""Centred 16:9 layout: the stream frame alone, no gameplay panel, kept behind a flag."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from automation import centre_export as ce
from automation import effects_layer as fx
from automation import pop_caption
from automation.caption_engine import CaptionCard, CaptionCue
from utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def media(monkeypatch):
    monkeypatch.setattr("automation.gameplay_export._duration", lambda path: 120.0)
    monkeypatch.setattr("automation.gameplay_export.source_audio_filter",
                        lambda source, start, duration: ("anull", {"method": "stub"}))


def _cards(tmp_path):
    return [CaptionCard(str(tmp_path / "c0.png"), 0.0, 1.2, "KYA SHOT"),
            CaptionCard(str(tmp_path / "c1.png"), 1.2, 3.0, "BHAI")]


def _build(tmp_path, options=None):
    analysis = {"source_dimensions": {"width": 1920, "height": 1080}}
    return ce.build_command("src.mp4", 10.0, 14.0, tmp_path / "out.mp4", analysis,
                            _cards(tmp_path), options or {"fps": 30})


def test_frame_is_a_centred_16x9_band():
    x, y, w, h = ce.FRAME
    assert (x, w) == (0, 1080) and abs(w / h - 16 / 9) < 0.01
    assert y + h / 2 == 1920 / 2
    # Captions sit under the frame and stay above the Shorts title/UI band.
    assert ce.CAPTION_TRANSPORT_Y + 48 >= y + h
    assert ce.CAPTION_TRANSPORT_Y + 48 + 224 <= 1536


def test_command_uses_only_the_stream_and_caption_inputs(tmp_path, media):
    cmd, evidence = _build(tmp_path)
    inputs = [cmd[i + 1] for i, v in enumerate(cmd) if v == "-i"]
    track = tmp_path / "captions.ffconcat"
    assert inputs == ["src.mp4", str(track)]                         # all cards are one timed track
    listing = track.read_text(encoding="utf-8")
    assert listing.index("c0.png") < listing.index("c1.png") and "duration 1.200000" in listing
    assert "duration 1.800000" in listing and listing.rstrip().endswith("caption_blank.png'")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "[1:v]trim" not in graph and "crop=" not in graph.split("[soft]")[0]
    assert "force_original_aspect_ratio=decrease" in graph          # whole frame, never cropped
    assert "overlay=(W-w)/2:656+(608-h)/2" in graph
    assert graph.count(f"overlay=0:{ce.CAPTION_TRANSPORT_Y}") == 1
    assert evidence["caption_style"] == "marker-royal-v1" and evidence["caption_cards"] == 2
    assert "gblur" in graph and evidence["background"] == "blur"
    assert "c=0x10234F@0.77" in graph                                # the canvas takes the caption palette's colour
    assert evidence["composition"] == "cricket-centre-16x9-v1" and evidence["frame"] == ce.FRAME
    assert "selection" not in evidence and "bottom" not in evidence  # nothing for gameplay QC to find
    assert "comment=" not in " ".join(cmd)                           # no gameplay credit


def test_black_background_option(tmp_path, media):
    cmd, evidence = _build(tmp_path, {"fps": 30, "centre": {"background": "black"}})
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.startswith("color=c=black") and "gblur" not in graph
    assert evidence["background"] == "black"


def test_unknown_background_is_refused(tmp_path, media):
    with pytest.raises(ValueError, match="background"):
        _build(tmp_path, {"centre": {"background": "gameplay"}})


def test_caption_outside_range_is_refused(tmp_path, media):
    analysis = {"source_dimensions": {"width": 1920, "height": 1080}}
    late = [CaptionCard("c.png", 3.5, 9.0, "LATE")]
    with pytest.raises(ValueError, match="Caption"):
        ce.build_command("src.mp4", 10.0, 14.0, "out.mp4", analysis, late, {})


def test_effects_follow_the_layout_panels(tmp_path):
    image = tmp_path / "s.jpg"
    from PIL import Image
    Image.new("RGB", (64, 36), "green").save(image)
    events = [fx.Event("stock", 4.0, 2.0, "world cup", tag="stadium", image=str(image))]
    centre = fx.build_command("in.mp4", tmp_path / "a.mp4", events, 8.0, tmp_path / "s1", panels=ce.PANELS)
    stadium = fx.build_command("in.mp4", tmp_path / "b.mp4", events, 8.0, tmp_path / "s2")
    centre_graph = centre[centre.index("-filter_complex") + 1]
    stadium_graph = stadium[stadium.index("-filter_complex") + 1]
    assert "[s0]overlay=0:656" in centre_graph and "s=1080x608" in centre_graph
    gx, gy = fx.GAMEPLAY[:2]
    assert f"[s0]overlay={gx + fx.PANEL_INSET}:{gy + fx.PANEL_INSET}" in stadium_graph


def test_render_writes_layout_evidence_and_no_gameplay(tmp_path, monkeypatch):
    output = tmp_path / "out" / "clip_01.mp4"
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"centred render")

    monkeypatch.setattr("automation.speech_alignment.alignment_issues", lambda *a: [])
    monkeypatch.setattr("automation.caption_engine.prepare_clip_captions",
                        lambda *a, **k: _cards(tmp_path) if k["caption_style"] == ce.CAPTION_STYLE else [])
    monkeypatch.setattr(ce, "build_command",
                        lambda *a: (["ffmpeg", str(a[3])], {"composition": ce.COMPOSITION, "frame": ce.FRAME}))
    monkeypatch.setattr(ce.subprocess, "run", fake_run)
    monkeypatch.setattr("automation.delivery_qc.check_delivery", lambda *a, **k: {"status": "PASS"})
    config = {"export": {"width": 1080, "height": 1920, "finish": {"enabled": False}},
              "paths": {"temp": str(tmp_path / "temp")}}
    analysis = {}
    path = ce.render_centre_clip("src.mp4", 10.0, 14.0, output, analysis, [{"words": []}], config)
    assert path == str(output) and calls
    layout = json.loads(output.with_name("clip_01_layout.json").read_text(encoding="utf-8"))
    assert layout["composition"] == ce.COMPOSITION and len(layout["media_sha256"]) == 64
    assert not output.with_name("clip_01_gameplay.json").exists()
    assert analysis["centre_layout"]["frame"] == ce.FRAME and "gameplay_layout" not in analysis
    assert analysis["edit_timeline"][0]["output_end"] == 4.0


def test_centre_clip_carries_no_gameplay_obligations(tmp_path):
    from automation.release_review import is_gameplay
    clip = tmp_path / "clip_01.mp4"
    clip.write_bytes(b"x")
    clip.with_name("clip_01_edit.json").write_text(json.dumps(
        {"composition": ce.COMPOSITION, "gameplay_layout": None, "centre_layout": {}}), encoding="utf-8")
    assert is_gameplay(clip) is False


def test_centre_captions_default_to_the_marker_and_can_go_back(monkeypatch):
    import export
    options, enabled, required = export.caption_options({"composition": ce.COMPOSITION})
    assert (options["style"], enabled, required) == ("marker-royal-v1", True, True)
    monkeypatch.setitem(load_config(), "export", {**load_config()["export"],
                        "centre": {"caption_style": "stadium-reference-v1"}})
    assert export.caption_options({"composition": ce.COMPOSITION})[0]["style"] == "stadium-reference-v1"
    with pytest.raises(ValueError, match="caption_style"):
        ce.caption_style({"centre": {"caption_style": "comic-sans"}})


def test_overlapping_caption_cards_are_refused(tmp_path, media):
    analysis = {"source_dimensions": {"width": 1920, "height": 1080}}
    cards = [CaptionCard("a.png", 0.0, 1.5, "A"), CaptionCard("b.png", 1.0, 2.0, "B")]
    with pytest.raises(ValueError, match="overlap"):
        ce.build_command("src.mp4", 10.0, 14.0, "out.mp4", analysis, cards, {})


def _cue():
    # "bhai" spoken 0.5-0.8, "kohli" 0.9-1.3, "six" 1.5-1.9; phrase shown 0.5-2.0.
    return CaptionCue(0.5, 2.0, "bhai kohli six", "", ["bhai", "kohli", "six"],
                      [(0.5, 0.8, "bhai"), (0.9, 1.3, "kohli"), (1.5, 1.9, "six")])


def test_pop_states_follow_the_spoken_words_back_to_back():
    states = pop_caption.card_states(_cue())
    labels = [label for *_t, label in states]
    assert labels == ["pop0.82", "pop1.08", "word0", "word1", "word2"]
    times = [(round(a, 3), round(b, 3)) for a, b, *_ in states]
    assert times[0][0] == 0.5 and times[-1][1] == 2.0
    assert all(prev[1] == nxt[0] for prev, nxt in zip(times, times[1:]))   # no gaps, no overlap
    assert times[3] == (0.9, 1.5) and times[4] == (1.5, 2.0)                # lit until the next word
    lit_kohli = states[3][2]
    assert '<span class="w on">KOHLI</span>' in lit_kohli
    assert '<span class="w key">SIX</span>' in lit_kohli                    # keyword stays green
    assert '<span class="w">BHAI</span>' in lit_kohli                       # filler stays white


def test_pop_without_word_timing_still_shows_the_whole_phrase():
    cue = CaptionCue(0.0, 0.15, "kya baat", "", ["kya", "baat"])
    states = pop_caption.card_states(cue)
    assert [(a, b, label) for a, b, _h, label in states] == [(0.0, 0.15, "phrase")]  # too short to pop
    assert "w on" not in states[0][2]


def test_pop_lines_break_only_when_needed():
    assert pop_caption.split_lines(["kya", "shot"]) == [[0, 1]]
    words = "sabse lambaaaaa chhakkaaaa maaraaaa yaaaaar".split()
    assert len(pop_caption.split_lines(words)) == 2
    assert not pop_caption.phrase_fits("W" * 29)


WIDE_PHRASES = ("championships", "extraordinary", "announcement", "wicketkeeping", "representatives",
                "unprofessional", "international cricket", "wicketkeeper batsman", "bowling bowling bowling",
                "pakistan ke against", "main kohli hoon")


def test_pop_long_words_lose_motion_not_the_clip():
    for text in WIDE_PHRASES:
        assert pop_caption.phrase_fits(text), text
    assert pop_caption.growth("kya shot") == 1.0                              # normal phrases keep the full pop
    assert pop_caption.growth("representatives") < pop_caption.growth("kya shot")
    assert not pop_caption.phrase_fits("W" * 20)                              # wider than the card: still refused


def test_pop_every_state_of_a_wide_phrase_passes_the_browser_bounds(tmp_path):
    """"championships" alone used to fail the browser check and take the whole clip with it."""
    from playwright.sync_api import sync_playwright
    page_path = tmp_path / "card.html"
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1080, "height": 320})
        for text in WIDE_PHRASES:
            words = text.split()
            times = [(0.5 * i, 0.5 * i + 0.4, w) for i, w in enumerate(words)]
            cue = CaptionCue(0.0, 0.5 * len(words), text, "", words, times)
            for *_t, body, label in pop_caption.card_states(cue):
                page_path.write_text(body, encoding="utf-8")
                page.goto(page_path.as_uri())
                page.evaluate("() => document.fonts.load('900 84px Pop').then(() => true)")
                assert page.evaluate(pop_caption.MEASURE_CAPTION_JS), (text, label)
        browser.close()


def test_pop_greens_cricket_words_and_numbers_but_not_fillers():
    html = pop_caption.caption_document("kohli bhai 120 yaar")
    assert '<span class="w key">KOHLI</span>' in html
    assert '<span class="w key">120</span>' in html
    assert '<span class="w">BHAI</span>' in html
    assert '<span class="w">YAAR</span>' in html


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_caption_track_shows_each_card_only_in_its_window(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr("automation.gameplay_export.source_audio_filter",
                        lambda source, start, duration: ("anull", {"method": "stub"}))
    source = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=30:d=3",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-c:v", "libx264", "-c:a", "aac",
                    "-shortest", str(source)], check=True, timeout=60)
    cards = []
    for name, colour, start, end in (("red", (255, 0, 0, 255), 0.5, 1.0), ("blue", (0, 0, 255, 255), 1.0, 1.5)):
        path = tmp_path / f"{name}.png"
        Image.new("RGBA", (1080, 320), colour).save(path)
        cards.append(CaptionCard(str(path), start, end, name))
    output = tmp_path / "out.mp4"
    cmd, _ = ce.build_command(str(source), 0.0, 2.5, str(output),
                              {"source_dimensions": {"width": 640, "height": 360}}, cards,
                              {"fps": 30, "encoder_preset": "ultrafast", "centre": {"background": "black"}})
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)

    def pixel(t):
        frame = tmp_path / f"f{t}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(output), "-frames:v", "1",
                        str(frame)], check=True, timeout=60)
        return Image.open(frame).convert("RGB").getpixel((540, ce.CAPTION_TRANSPORT_Y + 160))

    def near(rgb, want):
        return all(abs(a - b) < 40 for a, b in zip(rgb, want))
    assert near(pixel(0.25), (0, 0, 0))          # nothing before the first word
    assert near(pixel(0.75), (255, 0, 0))
    assert near(pixel(1.25), (0, 0, 255))
    assert near(pixel(2.0), (0, 0, 0))           # gone after the last word


def test_config_defaults_to_centre_and_keeps_gameplay_selectable():
    from automation.compositions import GAMEPLAY_COMPOSITIONS, KNOWN_COMPOSITIONS
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert config["export"]["composition"] == ce.COMPOSITION
    assert config["export"]["centre"]["background"] in ce.BACKGROUNDS
    assert set(GAMEPLAY_COMPOSITIONS) <= set(KNOWN_COMPOSITIONS) and ce.COMPOSITION in KNOWN_COMPOSITIONS


def test_pop_sub_frame_word_hands_its_time_to_neighbours_without_gaps():
    words = [(0.0, 0.4, "kya"), (0.4, 0.41, "shot"), (0.41, 1.0, "bhai")]
    cue = CaptionCue(0.0, 1.0, "kya shot bhai", "", ["kya", "shot", "bhai"], words)
    times = [(round(a, 3), round(b, 3)) for a, b, *_ in pop_caption.card_states(cue)]
    assert times[0][0] == 0.0 and times[-1][1] == 1.0
    assert all(prev[1] == nxt[0] for prev, nxt in zip(times, times[1:]))   # caption never blinks off


def test_pop_out_of_order_word_times_never_overlap():
    words = [(0.0, 0.5, "kya"), (0.6, 0.9, "shot"), (0.3, 1.0, "bhai")]  # ASR overlap
    cue = CaptionCue(0.0, 1.0, "kya shot bhai", "", ["kya", "shot", "bhai"], words)
    times = [(a, b) for a, b, *_ in pop_caption.card_states(cue)]
    assert all(a < b for a, b in times)
    assert all(prev[1] <= nxt[0] + 1e-9 for prev, nxt in zip(times, times[1:]))
