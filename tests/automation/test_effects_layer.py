import json
import wave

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
    assert "zoompan" in graph and "amix=inputs=4" in graph  # source + pop + boom + whoosh
    assert "[bar]overlay" in graph
    assert (tmp_path / "scratch/sticker0/000.png").exists()
    assert cmd[cmd.index("-t", cmd.index("[aout]")) + 1] == "8.000"
