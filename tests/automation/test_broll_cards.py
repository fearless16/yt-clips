"""End-of-clip B-roll cards: grounding (no invented numbers), placement, timing, ffmpeg graph, isolation."""

import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from automation import effects_layer as fx
from automation.broll import cards
from automation.broll.grounding import GroundingError, extract_facts, verify_grounding
from automation.centre_export import FRAME, PANELS

CAPTION_BAND = (1232, 1504)
FFMPEG = shutil.which("ffmpeg")


def W(text, step=0.4):
    return [{"start": round(i * step, 3), "end": round(i * step + 0.3, 3), "text": w}
            for i, w in enumerate(text.split())]


def test_no_number_no_stat_card():
    words = W("bhai kal Bumrah ne chaar over mein teen wicket liye phir bhi India jeet gayi yaar")
    spec = cards.plan_card(words, 6.0, seed=1)
    assert spec is None or spec.kind != "stat"
    assert cards.plan_card(words, 6.0, seed=1, allowed=("stat",)) is None
    assert extract_facts(words) == []          # number words are never converted


def test_stat_uses_the_last_number_in_the_closing_part():
    words = W("pehle 12 phir dusra over mein ne 64 runs diye bhai")
    spec = cards.plan_card(words, 4.4, seed=2)
    assert spec.kind == "stat" and spec.numbers == ("64",) and spec.lines[0] == "64"
    verify_grounding(spec, words)


def test_number_in_first_part_is_not_a_stat():
    words = W("sirf 64 runs diye phir bhi hum jeet gaye bhai log sunlo yaar")
    spec = cards.plan_card(words, 6.0, seed=2, allowed=("stat",))
    assert spec is None


def test_verify_grounding_rejects_invented_number():
    words = W("us din Bumrah ne 64 runs diye bhai")
    good = cards.CardSpec("stat", ("64", "runs diye"), ("64",), (4, 5, 6), 4.0, 2.0)
    verify_grounding(good, words)
    with pytest.raises(GroundingError):                       # shown number differs from the words
        verify_grounding(cards.CardSpec("stat", ("65", "runs diye"), ("65",), (4, 5, 6), 4.0, 2.0), words)
    with pytest.raises(GroundingError):                       # numbers claims 64 but ids do not hold it
        verify_grounding(cards.CardSpec("stat", ("64", "runs"), ("64",), (5, 6), 4.0, 2.0), words)
    with pytest.raises(GroundingError):                       # digits on the card outside numbers
        verify_grounding(cards.CardSpec("stat", ("64", "runs 65"), ("64",), (4, 5, 6), 4.0, 2.0), words)
    with pytest.raises(GroundingError):                       # an invented word
        verify_grounding(cards.CardSpec("stat", ("64", "wickets diye"), ("64",), (4, 5, 6), 4.0, 2.0), words)


def test_numbers_verbatim_property():
    rng = random.Random(20261212)
    vocab = ["bhai", "kal", "India", "runs", "over", "yaar", "match", "Bumrah", "ne", "diye", "hai", "kya",
             "64", "7", "1.2", "260", "12%", "T20", "-9", "50,000", "sixty", "paanch"]
    planned = 0
    for _ in range(200):
        words = W(" ".join(rng.choice(vocab) for _ in range(rng.randint(5, 30))))
        duration = words[-1]["end"] + 0.2
        spec = cards.plan_card(words, duration, seed=rng.randint(0, 10 ** 6))
        if spec is None:
            continue
        planned += 1
        verify_grounding(spec, words)
        text_runs = re.findall(r"\d+", " ".join(w["text"] for w in words))
        for run in re.findall(r"\d+", " ".join(spec.lines)):
            assert run in text_runs
        source = [w["text"].strip(".,;:!?") for w in (words[i] for i in spec.source_word_ids)]
        assert all(n in source for n in spec.numbers)
    assert planned > 100


def test_card_box_avoids_frame_and_captions():
    x, y, w, h = cards.BOX
    fx0, fy0, fw, fh = FRAME
    assert y + h <= fy0 and 96 <= y and y + h <= 600 + 1 and x == 0 and w == 1080 and h <= 504
    assert y + h <= CAPTION_BAND[0] or y >= CAPTION_BAND[1]


def test_card_inside_last_two_seconds():
    for duration in (4.0, 7.3, 33.0):
        spec = cards.plan_card(W("is baar kuch alag hi level ka khel dikhaya hai bhai", 0.3), duration, seed=3)
        assert spec is not None
        assert spec.start >= duration - 2.0 - 1e-6 and spec.start + spec.duration <= duration + 1e-6
        assert spec.duration <= 2.0


def test_plan_card_deterministic():
    words = W("ek ladka tha jisne 1.2 laakh ki salary chhod di")
    assert cards.plan_card(words, 4.0, seed=9) == cards.plan_card(words, 4.0, seed=9)
    q = W("is baar kuch alag hi level ka khel dikhaya hai")
    assert cards.plan_card(q, 5.0, seed=9) == cards.plan_card(q, 5.0, seed=9)


def test_short_clip_or_devanagari_gets_no_card():
    assert cards.plan_card(W("ek do teen char paanch"), 2.5, seed=1) is None
    hindi = W("यह बहुत ही शानदार खेल था यार आज")
    assert cards.plan_card(hindi, 5.0, seed=1) is None


def test_quote_excerpt_is_marked_and_grounded():
    words = W("pehle toh ye socho ki aakhir kyun hum is baar itna acha khel paaye aur yeh kamaal ho gaya")
    spec = cards.plan_card(words, 8.0, seed=1, allowed=("quote",))
    assert spec.kind == "quote" and spec.lines[0].startswith("…")
    verify_grounding(spec, words)
    assert " ".join(spec.lines).replace("… ", "").split() == [w["text"] for w in words][-8:]


def _events_command(tmp_path, events, duration=6.0):
    return fx.build_command("src.mp4", tmp_path / "out.mp4", events, duration, tmp_path / "s",
                            panels={"host": FRAME, "cutaway": FRAME, "inset": 0})


def test_effects_command_with_card_keeps_duration(tmp_path):
    from PIL import Image
    png = tmp_path / "card.png"
    Image.new("RGBA", (1080, 440), (255, 0, 0, 160)).save(png)
    spec = cards.CardSpec("quote", ("a b c d",), (), (0, 1, 2, 3), 4.0, 2.0)
    event = cards.card_event(spec, png, cards.BOX)
    assert event.kind == "card" and event.extra["box"] == cards.BOX and event.image == str(png)
    base, with_card = _events_command(tmp_path, []), _events_command(tmp_path, [event])
    assert with_card.count("-i") == base.count("-i") + 1
    out_t = lambda cmd: cmd[len(cmd) - 1 - cmd[::-1].index("-t") + 1]  # noqa: E731  last "-t" value = output duration
    assert out_t(with_card) == out_t(base) == "6.000"       # the output duration is untouched
    at = with_card.index(str(png))                           # the looped still must be bounded by -t <duration>
    assert with_card[at - 1] == "-i"
    assert with_card[at - 7:at - 1] == ["-loop", "1", "-framerate", "30", "-t", "2.000"]
    graph = with_card[with_card.index("-filter_complex") + 1]
    assert "amix=inputs=1" in graph                         # a card adds no audio input


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
def test_card_overlay_really_renders_with_same_duration(tmp_path):
    from PIL import Image
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=0x202020:s=360x640:r=30:d=2", "-f", "lavfi", "-i",
                    "sine=frequency=300:duration=2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(src)], check=True, timeout=60)
    png = tmp_path / "card.png"
    Image.new("RGBA", (1080, 440), (255, 0, 0, 255)).save(png)
    spec = cards.CardSpec("quote", ("a b c d",), (), (0, 1, 2, 3), 0.5, 1.5)
    out = tmp_path / "out.mp4"
    fx.render(src, out, [cards.card_event(spec, png, cards.BOX)], 2.0, tmp_path / "s",
              panels={"host": FRAME, "cutaway": FRAME, "inset": 0}, progress_bar=False, preset="ultrafast")

    def frame(t):
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(t), "-i", str(out), "-frames:v", "1",
                              "-vf", "crop=4:4:100:300", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True, timeout=60).stdout
        return tuple(raw[:3])
    assert frame(0.2)[0] < 80 and frame(1.5)[0] > 150            # the card is only there at the end
    length = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                   str(out)], capture_output=True, text=True, timeout=60).stdout)
    assert abs(length - 2.0) < 0.1


def _finish_fixture(tmp_path):
    clip = tmp_path / "clip1.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=0x303030:s=360x640:r=30:d=6", "-f", "lavfi", "-i", "sine=frequency=300:duration=6",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(clip)], check=True, timeout=60)
    words = W("ek ladka tha jisne salary chhodi aur ghar aaya phir 1.2 laakh ki baat suni", 0.4)
    (tmp_path / "clip1_captions.json").write_text(json.dumps({"clip_source_start": 0.0, "words": [
        {"word": w["text"], "roman": w["text"], "start": w["start"], "end": w["end"]} for w in words]}))
    timeline = [{"source_start": 0.0, "source_end": 6.0, "speed": 1.0, "output_start": 0.0, "output_end": 6.0}]
    config = {"export": {"finish": {"trim_pauses": False, "planner": "rules", "preset": "ultrafast",
                                    "broll": {"enabled": True, "kinds": ["stat", "quote"]}}}}
    return clip, timeline, config


@pytest.fixture
def qc_pass(monkeypatch):
    monkeypatch.setattr("automation.delivery_qc.check_delivery", lambda path, target: {"status": "PASS"})


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
def test_card_failure_keeps_finish(tmp_path, monkeypatch, qc_pass):
    from automation.post_edit import finish_clip
    clip, timeline, config = _finish_fixture(tmp_path)

    def boom(spec, out_png):
        raise cards.CardUnavailable("RenderUnavailable: no chromium")
    monkeypatch.setattr(cards, "render_card", boom)
    _, evidence = finish_clip(clip, timeline, config, panels=PANELS)
    assert evidence["status"] == "finished"
    assert evidence["broll"]["status"] == "dropped"
    assert "CardUnavailable" in evidence["broll"]["reason"] and evidence["broll"]["kind"] == "stat"


def test_corrupt_card_png_is_dropped_before_ffmpeg(tmp_path, monkeypatch):
    def bad_render(spec, out_png):
        Path(out_png).write_bytes(b"not a png")
        return {"sha256": "x", "size": [1080, 440], "box": list(cards.BOX)}
    monkeypatch.setattr(cards, "render_card", bad_render)
    event, evidence = cards.attach_card(W("ek ladka tha jisne 1.2 laakh ki salary chhod di"), 4.0, {}, PANELS,
                                        tmp_path, seed="c")
    assert event is None and evidence["status"] == "dropped" and "UnidentifiedImageError" in evidence["reason"]


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
def test_encode_failure_with_card_drops_only_the_card(tmp_path, monkeypatch, qc_pass):
    from automation import post_edit
    clip, timeline, config = _finish_fixture(tmp_path)
    real = fx.render
    calls = []

    def flaky(source, output, events, *args, **kwargs):
        calls.append([e.kind for e in events])
        if any(e.kind == "card" for e in events):
            raise subprocess.CalledProcessError(1, "ffmpeg")
        return real(source, output, events, *args, **kwargs)
    monkeypatch.setattr(fx, "render", flaky)
    monkeypatch.setattr(cards, "render_card", lambda spec, out_png: (
        __import__("PIL.Image", fromlist=["Image"]).new("RGBA", cards.CANVAS).save(out_png),
        {"sha256": "x", "size": list(cards.CANVAS), "box": list(cards.BOX)})[1])
    _, evidence = post_edit.finish_clip(clip, timeline, config, panels=PANELS)
    assert evidence["status"] == "finished" and "effects_error" not in evidence
    assert evidence["broll"]["status"] == "dropped" and "CalledProcessError" in evidence["broll"]["reason"]
    assert any("card" in c for c in calls) and calls[-1] == [k for k in calls[-1] if k != "card"]


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
def test_qc_failure_with_card_keeps_the_other_effects(tmp_path, monkeypatch):
    """A card render that failed delivery QC used to drop every effect and still say the card was rendered."""
    from automation import post_edit
    clip, timeline, config = _finish_fixture(tmp_path)
    calls, real = [], fx.render

    def render(source, output, events, *args, **kwargs):
        calls.append([e.kind for e in events])
        return real(source, output, [e for e in events if e.kind != "card"], *args, **kwargs)
    monkeypatch.setattr(fx, "render", render)
    monkeypatch.setattr("automation.delivery_qc.check_delivery", lambda path, target: (
        {"status": "FAIL", "errors": ["video shorter than audio"]} if "card" in calls[-1] else {"status": "PASS"}))
    monkeypatch.setattr(cards, "render_card", lambda spec, out_png: (
        __import__("PIL.Image", fromlist=["Image"]).new("RGBA", cards.CANVAS).save(out_png),
        {"sha256": "x", "size": list(cards.CANVAS), "box": list(cards.BOX)})[1])
    _, evidence = post_edit.finish_clip(clip, timeline, config, panels=PANELS)
    assert evidence["status"] == "finished" and "effects_error" not in evidence
    assert evidence["broll"]["status"] == "dropped" and "video shorter than audio" in evidence["broll"]["reason"]
    assert len(calls) == 2 and "card" in calls[0] and "card" not in calls[1]


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
def test_finish_is_unchanged_when_broll_is_off_or_gameplay(tmp_path, qc_pass):
    from automation.post_edit import finish_clip
    clip, timeline, config = _finish_fixture(tmp_path)
    off = json.loads(json.dumps(config))
    off["export"]["finish"]["broll"]["enabled"] = False
    _, evidence = finish_clip(clip, timeline, off, panels=PANELS)
    assert "broll" not in evidence
    clip2, timeline2, config2 = _finish_fixture(tmp_path / "..")  # same files: gameplay layout has no panels
    _, evidence = finish_clip(clip2, timeline2, config2)
    assert evidence["broll"]["status"] == "none" and evidence["broll"]["reason"]


@pytest.mark.slow
def test_render_card_png_and_evidence_shape(tmp_path):
    words = W("ek ladka tha jisne 1.2 laakh ki salary chhod di")
    event, evidence = cards.attach_card(words, 4.0, {"kinds": ["stat", "quote"]}, PANELS, tmp_path, seed="clip1")
    if evidence["status"] == "dropped" and "RenderUnavailable" in evidence["reason"]:
        pytest.skip("Chromium unavailable: " + evidence["reason"])
    assert evidence["status"] == "rendered" and evidence["kind"] == "stat" and evidence["numbers"] == ["1.2"]
    assert set(evidence) == {"status", "kind", "lines", "numbers", "source_word_ids", "png_sha256", "reason"}
    from PIL import Image
    image = Image.open(tmp_path / "card.png")
    assert image.size == (1080, 440) and image.mode == "RGBA" and image.getchannel("A").getextrema()[0] == 0
    again = cards.render_card(cards.plan_card(words, 4.0, seed=0), tmp_path / "card2.png")
    assert again["sha256"] == cards.render_card(cards.plan_card(words, 4.0, seed=0), tmp_path / "card3.png")["sha256"]
    assert event.start == 2.0 and event.duration == 2.0
