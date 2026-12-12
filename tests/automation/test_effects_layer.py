import json
import shutil
import subprocess
import wave

import pytest

from automation import effects_layer as fx


def _words(text, start=0.0, step=0.4):
    return [{"start": start + i * step, "end": start + i * step + 0.3, "text": w}
            for i, w in enumerate(text.split())]


STOCK = {"stadium": ["a.jpg", "b.jpg"], "bowling": ["c.jpg"], "big_shot": ["d.jpg"]}


def test_meme_and_stock_come_from_spoken_cues():
    words = _words("Bumrah ne to bahut baar maar khayi hai yaar phir World Cup se pehle "
                   "dekho sab theek tha aur phir aage bhi chalta raha bhai log sun lo")
    events = fx.plan_events(words, 12.0, STOCK, seed="t")
    kinds = [(e.kind, e.tag or e.emoji) for e in events]
    assert kinds[0] == ("meme", "\U0001F480")
    assert ("stock", "stadium") in kinds
    assert all(b.start - a.start >= 2.5 for a, b in zip(events, events[1:]))


def test_no_effect_without_a_cue_or_in_the_tail():
    assert fx.plan_events(_words("bas aise hi baat kar rahe the hum log"), 4.0, STOCK) == []
    late = _words("abhi stadium", start=9.0)
    assert fx.plan_events(late, 10.0, STOCK) == []


def test_stock_tag_without_images_is_skipped():
    events = fx.plan_events(_words("ek bowler aaya aur phir kuch nahi hua yaar sach mein"),
                            10.0, {"stadium": ["a.jpg"]})
    assert events == []


def test_load_index_keeps_only_enabled_existing_files(tmp_path):
    (tmp_path / "ok.jpg").write_bytes(b"x")
    (tmp_path / "off.jpg").write_bytes(b"x")
    index = tmp_path / "index.json"
    index.write_text(json.dumps({
        "ok.jpg": {"enabled": True, "tags": ["stadium"]},
        "off.jpg": {"enabled": False, "tags": ["stadium"]},
        "missing.jpg": {"enabled": True, "tags": ["stadium"]},
    }), encoding="utf-8")
    assert fx.load_stock_index(index, tmp_path) == {"stadium": [str(tmp_path / "ok.jpg")]}


def test_repo_index_excludes_off_topic_and_pro_players():
    index = json.loads(fx.STOCK_INDEX.read_text(encoding="utf-8"))
    for entry in index.values():
        if "pro_player" in entry["tags"] or entry["source"] == "wikimedia":
            assert not entry["enabled"]
    assert sum(e["enabled"] for e in index.values()) > 100


def test_words_from_captions_are_clip_relative(tmp_path):
    path = tmp_path / "clip1_captions.json"
    path.write_text(json.dumps({"clip_source_start": 100.0, "words": [
        {"start": 100.5, "end": 100.9, "word": "x", "roman": "Bumrah"},
        {"start": 101.0, "end": 101.2, "word": "", "roman": ""}]}), encoding="utf-8")
    assert fx.words_from_captions(path) == [{"start": 0.5, "end": 0.9, "text": "Bumrah"}]


def test_sfx_are_valid_wavs(tmp_path):
    for path in fx.synth_sfx(tmp_path).values():
        with wave.open(path) as handle:
            assert handle.getframerate() == fx.SAMPLE_RATE and handle.getnframes() > 1000


def test_command_wires_every_event(tmp_path):
    image = tmp_path / "s.jpg"
    from PIL import Image
    Image.new("RGB", (64, 36), "green").save(image)
    events = [fx.Event("meme", 1.0, 1.0, "maar khayi", emoji="\U0001F480", text="COOKED"),
              fx.Event("stock", 4.0, 2.0, "world cup", tag="stadium", image=str(image))]
    cmd = fx.build_command("in.mp4", tmp_path / "out.mp4", events, 8.0, tmp_path / "scratch")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert str(image) in cmd
    assert "amix=inputs=3" in graph                         # source + pop + whoosh
    assert graph.count("zoompan") == 1                      # only the photo moves: a reaction never shakes the host
    assert "[bar]overlay" in graph
    assert (tmp_path / "scratch/sticker0/000.png").exists()
    assert cmd[cmd.index("-t", cmd.index("[aout]")) + 1] == "8.000"


def test_mix_keeps_the_source_channel_layout(tmp_path):
    # amix left to negotiate folded a stereo voice to mono (~1 LU quieter): the
    # VG3Egu-Ip5Y clip2 effects pass then measured -17.35 LUFS and failed delivery QC.
    events = [fx.Event("meme", 1.0, 1.0, "maar khayi", emoji="\U0001F480", text="COOKED")]
    cmd = fx.build_command("in.mp4", tmp_path / "out.mp4", events, 8.0, tmp_path / "scratch")
    graph = cmd[cmd.index("-filter_complex") + 1]
    mix = graph[graph.index("[0:a]"):]
    assert mix.count("aformat=channel_layouts=stereo") == 3  # voice, pop, final mix
    assert mix.endswith("aformat=channel_layouts=stereo[aout]")
    mono = fx.build_command("in.mp4", tmp_path / "m.mp4", events, 8.0, tmp_path / "s2", channel_layout="mono")
    assert "channel_layouts=stereo" not in mono[mono.index("-filter_complex") + 1]


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="needs FFmpeg")
def test_source_channel_layout_is_probed(tmp_path):
    for layout in ("stereo", "mono"):
        path = tmp_path / f"{layout}.m4a"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        f"sine=frequency=440:duration=0.5", "-ac", "2" if layout == "stereo" else "1",
                        str(path)], check=True, timeout=60)
        assert fx.source_channel_layout(path) == layout
    assert fx.source_channel_layout(tmp_path / "missing.mp4") == "stereo"


def test_reaction_is_one_small_whole_emoji(tmp_path):
    from PIL import Image
    event = fx.Event("meme", 1.0, 1.4, "haha", emoji="\U0001F602", text="LMAO")
    _, size = fx.render_sticker(event, tmp_path)
    frames = sorted(tmp_path.glob("*.png"))
    assert len(frames) == 42
    for path in frames:                               # the owner's complaint: the emoji was cut off on top
        image = Image.open(path)
        assert image.size == size == (fx.STICKER_CANVAS,) * 2
        edge = image.getchannel("A").point(lambda v: 255 if v > 40 else 0).getbbox()
        assert edge is None or (edge[0] > 0 and edge[1] > 0 and edge[2] < size[0] and edge[3] < size[1]), path.name
    box = Image.open(frames[20]).getchannel("A").point(lambda v: 255 if v > 200 else 0).getbbox()
    assert 110 <= box[2] - box[0] <= 135              # about a tenth of the canvas, not a third


def test_reaction_sits_where_the_layout_says_and_the_bar_can_be_off(tmp_path):
    from automation.centre_export import PANELS
    events = [fx.Event("meme", 1.0, 1.4, "haha", emoji="\U0001F602", text="LMAO")]
    cmd = fx.build_command("in.mp4", tmp_path / "o.mp4", events, 8.0, tmp_path / "s", panels=PANELS)
    graph = cmd[cmd.index("-filter_complex") + 1]
    half = fx.STICKER_CANVAS // 2
    assert f"overlay={540 - half}:{1228 - half}" in graph and "[bar]" not in graph


def _photo(start, seconds=2.2):
    return fx.Event("stock", start, seconds, "world cup", tag="stadium", image="s.jpg")


def test_photo_waits_after_a_shot_change_and_covers_one_at_its_end():
    events, moves = fx.clear_of_cuts([_photo(5.0)], [4.7], 20.0)
    assert (events[0].start, events[0].duration) == (5.5, 2.2) and moves[0]["to"] == [5.5, 7.7]
    events, _ = fx.clear_of_cuts([_photo(5.0)], [7.4], 20.0)      # 0.2 s after the photo ends
    assert events[0].start == 5.0 and events[0].start + events[0].duration == pytest.approx(7.7)
    events, moves = fx.clear_of_cuts([_photo(5.0)], [2.0, 6.0, 9.0], 20.0)
    assert events == [_photo(5.0)] and moves == []                # far away, or hidden behind the photo
    events, _ = fx.clear_of_cuts([_photo(5.0)], [5.1], 20.0)      # shows through the half-faded photo
    assert events[0].start == pytest.approx(5.9)


def test_moved_photo_never_touches_the_next_effect_or_the_close():
    meme = fx.Event("meme", 7.6, 1.4, "haha", emoji="x", text="LMAO")
    events, _ = fx.clear_of_cuts([_photo(5.0), meme], [4.9], 20.0)
    assert events[0].start == 5.7 and events[0].start + events[0].duration <= 7.3 + 1e-6 and events[1] is meme
    events, moves = fx.clear_of_cuts([_photo(5.0, 1.2)], [4.9], 7.0)  # the close starts at 5.5
    assert events == [] and "under 1 s" in moves[0]["reason"]
