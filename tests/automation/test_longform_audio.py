"""The long-form edit is listened to, abuse is cut, and the parallel render keeps its order."""

import json
import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from automation import clean_cuts
from automation.longform import audio_check, render


def _words(*items):
    return [{"start": a, "end": b, "word": w} for a, b, w in items]


def _still(seconds):
    return np.zeros((int(seconds * 30), 180, 320), np.uint8)


# ---- the cut itself -------------------------------------------------------------------------

@pytest.mark.parametrize("gone,silences", [
    ((8.0, 11.0), [(7.6, 8.0), (11.0, 11.5)]),     # between two pauses
    ((8.0, 11.0), []),                             # no pause at all: the sound's own edges
    ((0.2, 3.0), [(0.0, 0.2), (3.0, 3.4)]),        # the part opens with it
    ((17.0, 19.9), [(16.5, 17.0)]),                # the part ends with it
])
def test_a_removed_sentence_never_stays(gone, silences):
    frames = np.random.default_rng(1).integers(0, 255, (600, 180, 320), np.uint8)   # every join is visible
    keeps, joins, _ = clean_cuts.plan(silences, 20.0, frames, max_pause=0.5, pad=0.15, remove=[gone])
    assert all(b <= gone[0] + 1e-6 or a >= gone[1] - 1e-6 for a, b in keeps)
    assert sum(b - a for a, b in keeps) > 20 - (gone[1] - gone[0]) - 1.0
    assert len(joins) == len(keeps) - 1


def test_without_removals_the_plan_is_unchanged():
    silences = [(3.0, 4.5), (9.0, 9.2)]
    assert clean_cuts.plan(silences, 12.0, _still(12)) == clean_cuts.plan(silences, 12.0, _still(12), remove=())


# ---- listening ------------------------------------------------------------------------------

def test_banned_words_are_found_alone_and_as_a_pair():
    found = audio_check.banned_in_words(_words((1, 2, "ye"), (2, 3, " चूतियों"), (4, 5, "बहन"), (5, 6, "चोद"), (7, 8, "bat")))
    assert [(a, b) for a, b, _ in found] == [(2, 3), (4, 6)]


def test_the_whole_sentence_goes_and_stays_inside_its_part():
    runs = [(4.0, 4.3), (7.0, 7.1), (12.0, 12.4)]
    assert audio_check.sentence_around(8.0, 8.5, runs, 0.0, 30.0) == (4.3, 12.0)
    assert audio_check.sentence_around(2.0, 2.5, [], 0.0, 5.0) == (0.0, 5.0)


def _hearing(monkeypatch, answers):
    """find_abuse without ffmpeg and Whisper: `answers` are the words of each pass."""
    answers = iter(answers)
    monkeypatch.setattr(audio_check, "join_sound", lambda pieces, output: [0.0, 21.0])
    monkeypatch.setattr(audio_check, "loudness", lambda path: np.full(4200, -20.0))
    monkeypatch.setattr(audio_check, "quiet_runs", lambda levels: [(23.0, 23.5), (27.0, 27.5)])
    monkeypatch.setattr(audio_check, "SPLIT", 1)
    monkeypatch.setattr(audio_check, "unheard_stretches", lambda words, levels: [])
    monkeypatch.setattr(audio_check, "_listen", lambda sound, jobs, scratch: [next(answers) for _ in jobs])
    return [("s.mp4", 100.0, 120.0), ("s.mp4", 500.0, 520.0)]


def test_one_hit_in_any_pass_is_enough(tmp_path, monkeypatch):
    """Real case: the pass that started elsewhere skipped the sentence."""
    clean = _words((1, 2, "Rohit"))
    early = audio_check.WINDOW - audio_check.PASSES[1]      # silence put before the moved pass
    moved = _words((25.0 + early, 25.4 + early, "चूतियों"))
    pieces = _hearing(monkeypatch, [clean, moved, *[clean] * len(audio_check.PASSES)])
    heard = audio_check.find_abuse(pieces, tmp_path)
    assert heard["spans"] == {1: [(2.5, 6.0)]}      # second part begins at 21.0 in the joined sound


def test_every_second_is_listened_to_in_every_pass(tmp_path, monkeypatch):
    """Two stretches: the moved pass of the second one starts early, so nothing at the border is skipped."""
    asked = []
    monkeypatch.setattr(audio_check, "join_sound", lambda pieces, output: [0.0, 101.0, 202.0, 303.0])
    monkeypatch.setattr(audio_check, "loudness", lambda path: np.full(40400, -20.0))
    monkeypatch.setattr(audio_check, "unheard_stretches", lambda words, levels: [])
    monkeypatch.setattr(audio_check, "quiet_runs", lambda levels: [(250.0, 251.0), (255.0, 256.0)])

    def listen(sound, jobs, scratch):
        asked.extend(jobs)
        return [_words((1, 2, "Rohit"))] * 3 + [_words((252.0 - jobs[3][0], 252.4 - jobs[3][0], "चूतियों"))]

    monkeypatch.setattr(audio_check, "_listen", listen)
    heard = audio_check.find_abuse([("s.mp4", 0.0, 100.0)] * 4, tmp_path)
    assert asked == [(0.0, 202.0), (202.0, 404.0), (-17.0, 202.0), (185.0, 404.0)]
    assert heard["spans"] == {2: [(49.0, 53.0)]}


def test_speech_without_words_is_heard_again_alone(tmp_path, monkeypatch):
    """Real case: every pass skipped the same 10 seconds, and the second abuse was in them."""
    levels = np.full(4200, -60.0)
    levels[500:1500] = levels[3000:3400] = -20.0                # speech at 5-15 s and 30-34 s
    said = _words(*[(5 + i, 6 + i, "Rohit") for i in range(10)])   # nothing for 30-34 s
    monkeypatch.setattr(audio_check, "SPLIT", 1)
    monkeypatch.setattr(audio_check, "loudness", lambda path: levels)
    monkeypatch.setattr(audio_check, "quiet_runs", lambda _: [(29.0, 30.0), (34.0, 35.0)])
    joined = []

    def join(pieces, output):
        joined.append(pieces)
        return [0.0, 21.0][:len(pieces)]

    monkeypatch.setattr(audio_check, "join_sound", join)

    def listen(sound, jobs, scratch):
        if len(joined) == 1:
            return [[{**w, "start": w["start"] - at, "end": w["end"] - at} for w in said] for at, _ in jobs]
        at = 30.0 - joined[1][0][1]                             # the abuse is at 30 s of the joined sound
        return [_words((at, at + 0.5, "चूतिया"), *[(at + 0.5 + i, at + 1.5 + i, "x") for i in range(40)])]

    monkeypatch.setattr(audio_check, "_listen", listen)
    heard = audio_check.find_abuse([("s.mp4", 0.0, 20.0), ("s.mp4", 50.0, 70.0)], tmp_path)
    (_, start, end), = joined[1]
    assert start <= 30.0 and end >= 34.0 and end - start < 30
    assert list(heard["spans"]) == [1] and heard["unheard_seconds"] == 0.0


@pytest.mark.parametrize("free, together", [(True, 4), (False, 1)])
def test_whisper_runs_alone_beside_a_busy_llm(tmp_path, monkeypatch, free, together):
    running, most = set(), []

    def whisper(audio, **_kwargs):
        running.add(audio)
        most.append(len(running))
        time.sleep(0.05)
        running.discard(audio)
        return {"segments": []}
    monkeypatch.setattr(audio_check.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(audio_check.whisper_cpp, "run_whisper_cli", whisper)
    monkeypatch.setattr(audio_check.local_llm, "free_gpu", lambda: free)
    audio_check._listen("sound.wav", [(0.0, 1.0)] * 4, tmp_path)
    assert max(most) == together


def test_silence_from_whisper_is_not_a_pass(tmp_path, monkeypatch):
    pieces = _hearing(monkeypatch, [[], []])
    with pytest.raises(RuntimeError, match="no words"):
        audio_check.find_abuse(pieces, tmp_path)


def test_one_empty_stretch_does_not_stop_the_edit(tmp_path, monkeypatch):
    pieces = _hearing(monkeypatch, [[], _words((20.0, 21.0, "Rohit"))])
    assert audio_check.find_abuse(pieces, tmp_path)["spans"] == {}


# ---- the render -----------------------------------------------------------------------------

@pytest.fixture
def studio(monkeypatch):
    """render_plan with fake media steps. `made` collects what was encoded, by which encoder."""
    log = SimpleNamespace(made=[], joined=[], heard=[{}, {}], broken=set(), kept=20.0, asked=[], cut={}, lock=threading.Lock())

    def prepare(source, segment, raw):
        time.sleep(0.05 if segment["chapter"] == "A" else 0)     # the first part is the slowest
        raw.write_bytes(b"raw")
        return {"verified_lufs": -16.0}

    def encode(raw, output, cuts, encoder, **kwargs):
        if encoder in log.broken:
            raise subprocess.CalledProcessError(1, "ffmpeg")
        with log.lock:
            log.made.append((output.name, encoder))
            log.cut[output.name] = cuts["removed"]
        output.write_bytes(b"part")

    def find(pieces, scratch):
        log.asked.append(len(pieces))
        found = log.heard.pop(0)
        if isinstance(found, Exception):
            raise found
        return {"spans": found, "heard": [{"piece": i, "word": "x"} for i in found], "passes": 2,
                "unheard_seconds": 0.0}

    def run(cmd, **kwargs):
        log.joined.append((open(cmd[cmd.index("-i") + 1], encoding="utf-8").read().count("file ")))
        open(cmd[-1], "wb").close()

    monkeypatch.setattr(render, "prepare_segment", prepare)
    monkeypatch.setattr(render, "plan_cuts", lambda raw, remove=(): {
        "length": 20.0, "keeps": [(0.0, 20.0)], "joins": [], "cut_plan": {}, "look": {},
        "kept": log.kept if remove else 20.0, "removed": remove})
    monkeypatch.setattr(render, "encode_part", encode)
    monkeypatch.setattr(render.audio_check, "find_abuse", find)
    monkeypatch.setattr(render, "get_best_encoder", lambda: "h264_amf")
    monkeypatch.setattr(render.subprocess, "run", run)
    monkeypatch.setattr(render.pe, "_duration", lambda path: 20.0)
    monkeypatch.setattr(render.premiere, "write_handoff", lambda folder: "x")
    return log


PLAN = {"title": "T", "segments": [{"chapter": c, "start": 0.0, "end": 20.0} for c in "ABCD"]}


def _chapters(made):
    return "".join(c["title"] for c in made["chapters"])


def test_parts_keep_the_order_of_the_plan(tmp_path, studio):
    made = render.render_plan("s.mp4", PLAN, tmp_path)
    assert _chapters(made) == "ABCD" and [p["chapter"] for p in made["parts"]] == list("ABCD")
    assert made["encoder"] == "h264_amf" and made["audio_check"]["status"] == "PASS"
    assert (tmp_path / "longform.mp4").is_file() and not list((tmp_path / "parts").glob("*.mp4"))


def test_a_part_that_is_mostly_abuse_is_left_out(tmp_path, studio):
    studio.heard, studio.kept = [{1: [(1.0, 15.0)]}, {}], 5.0
    made = render.render_plan("s.mp4", PLAN, tmp_path)
    assert _chapters(made) == "ACD"
    assert made["audio_check"]["parts_taken_out"][0]["chapter"] == "B"


def test_abuse_that_is_still_heard_takes_the_part_out(tmp_path, studio):
    studio.heard = [{0: [(1.0, 2.0)], 2: [(1.0, 2.0)]}, {1: [(1.0, 2.0)]}]   # second listen: only A and C
    made = render.render_plan("s.mp4", PLAN, tmp_path)
    assert _chapters(made) == "ABD" and studio.joined == [4, 3]
    assert json.loads((tmp_path / "render.json").read_text(encoding="utf-8"))["audio_check"]["parts_taken_out"]


def test_only_a_part_with_abuse_is_encoded_and_heard_twice(tmp_path, studio):
    studio.heard = [{2: [(1.0, 2.0)]}, {}]
    made = render.render_plan("s.mp4", PLAN, tmp_path)
    assert _chapters(made) == "ABCD" and studio.asked == [4, 1]
    assert sorted(name for name, _ in studio.made) == ["part00.mp4", "part01.mp4", "part02.mp4", "part02.mp4", "part03.mp4"]
    assert studio.cut["part02.mp4"] == [(1.0, 2.0)]      # the version without the abuse is the one that stays


def test_a_clean_edit_is_listened_to_once(tmp_path, studio):
    render.render_plan("s.mp4", PLAN, tmp_path)
    assert studio.asked == [4]


def test_encoding_does_not_wait_for_the_listening(tmp_path, studio, monkeypatch):
    def slow(pieces, scratch):
        for _ in range(200):
            if len(studio.made) == 4:
                return {"spans": {}, "heard": [], "passes": 2, "unheard_seconds": 0.0}
            time.sleep(0.01)
        raise AssertionError("the encodes waited for Whisper")

    monkeypatch.setattr(render.audio_check, "find_abuse", slow)
    assert _chapters(render.render_plan("s.mp4", PLAN, tmp_path)) == "ABCD"


def test_one_gpu_failure_makes_every_part_on_the_cpu(tmp_path, studio):
    """Parts are joined without another encode: two encoders in one file would not play."""
    studio.broken = {"h264_amf"}
    made = render.render_plan("s.mp4", PLAN, tmp_path)
    assert made["encoder"] == "libx264" and sorted(studio.made) == [(f"part0{i}.mp4", "libx264") for i in range(4)]


@pytest.mark.parametrize("heard", [[RuntimeError("whisper")], [{1: [(1.0, 2.0)]}, RuntimeError("whisper")]])
def test_an_edit_nobody_could_hear_is_not_delivered(tmp_path, studio, heard):
    studio.heard = heard
    with pytest.raises(RuntimeError, match="whisper"):
        render.render_plan("s.mp4", PLAN, tmp_path)
    assert not (tmp_path / "longform.mp4").exists() and not list((tmp_path / "parts").glob("*_raw.mp4"))


def test_much_unheard_speech_is_not_called_a_pass(tmp_path, studio, monkeypatch):
    monkeypatch.setattr(audio_check, "UNHEARD_LIMIT", -1.0)
    assert render.render_plan("s.mp4", PLAN, tmp_path)["audio_check"]["status"] == "LISTEN_YOURSELF"


def test_an_old_edit_that_was_never_listened_to_is_not_done(tmp_path):
    """Real case: longform/OKbKAHzigC4-6023082b38/20261213_152139 has an audible abuse its transcript lacks."""
    from automation.stages.finish import _was_listened_to
    video = tmp_path / "longform.mp4"
    assert not _was_listened_to(video)
    (tmp_path / "render.json").write_text('{"parts": []}', encoding="utf-8")
    assert not _was_listened_to(video)
    (tmp_path / "render.json").write_text('{"audio_check": {"status": "PASS"}}', encoding="utf-8")
    assert _was_listened_to(video)
