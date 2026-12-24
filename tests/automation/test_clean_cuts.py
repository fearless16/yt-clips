import numpy as np
import pytest

from automation import clean_cuts as cc


def still(count, level=100):
    return np.full((count, 180, 320), level, np.uint8)


def test_the_cut_lands_on_the_matching_pictures_and_keeps_a_breath():
    frames = still(300)
    frames[62:86] = 140                      # the head moves during the pause (2.0-3.0 s)
    keeps, joins, _ = cc.plan([(2.0, 3.0)], 10.0, frames)
    (join,) = joins
    assert join["clean"] and join["jump"] == 0
    cut_from, cut_to = round(keeps[0][1] * 30), round(keeps[1][0] * 30)
    assert frames[cut_from - 1].mean() == frames[cut_to].mean()
    assert keeps[0][1] >= 2.0 and keeps[1][0] <= 3.0     # never into the words
    assert cc.MIN_BREATH - 1e-6 <= 1.0 - join["removed"] <= 0.45 + 1e-6
    assert all(abs(t * 30 - round(t * 30)) < 0.01 for keep in keeps for t in keep)


def test_a_short_pause_stays_and_the_ends_are_trimmed():
    keeps, joins, _ = cc.plan([(0.0, 1.5), (4.0, 4.3), (8.0, float("inf"))], 10.0, still(300))
    assert joins == [] and keeps == [(pytest.approx(41 / 30, abs=1e-3), 8.5)]


def test_a_cut_that_would_show_is_worth_it_or_is_not_made():
    frames = still(300)
    frames[75:] = 160                        # nothing on the far side of the pause matches
    _, joins, _ = cc.plan([(2.0, 3.0)], 10.0, frames)
    assert [j["clean"] for j in joins] == [False]
    assert cc.punches(joins) == [1.0, cc.PUNCH]
    # Out and in pictures differ everywhere; the best pair (61 -> 71) still shows and saves 0.3 s.
    frames = still(300)
    for first, level in ((62, 200), (68, 160), (71, 110), (72, 60)):
        frames[first:] = level
    keeps, joins, evidence = cc.plan([(2.0, 2.55)], 10.0, frames)
    assert joins == [] and keeps == [(0.0, 10.0)]
    assert "saves too little" in evidence["dropped"][0]["why"]


def test_two_visible_cuts_never_leave_a_flash_between_them():
    frames = still(300)
    frames[75:105] = 150
    frames[105:] = 210
    _, joins, evidence = cc.plan([(2.0, 3.0), (3.1, 4.3)], 10.0, frames)
    assert len(joins) == 1 and joins[0]["removed"] > 0.7   # the longer pause is the one cut
    assert "under" in evidence["dropped"][0]["why"]


def test_shot_size_changes_only_at_a_visible_cut():
    assert cc.punches([{"clean": True}, {"clean": False}, {"clean": True}, {"clean": False}]) == [
        1.0, 1.0, cc.PUNCH, cc.PUNCH, 1.0]


def checked(monkeypatch, frames, levels, joins=(), **options):
    monkeypatch.setattr(cc, "panel_frames", lambda *a, **k: frames)
    monkeypatch.setattr(cc, "sound_levels", lambda path: np.array(levels, float))
    return cc.check("x.mp4", list(joins), **options)


QUIET = [-60.0] * 20 + [-20.0] * 200 + [-60.0] * 20


def test_the_check_names_an_unplanned_jump_and_knows_the_planned_ones(monkeypatch):
    frames = still(90)
    frames[45:] = 160
    assert checked(monkeypatch, still(90), QUIET)["status"] == "PASS"
    verdict = checked(monkeypatch, frames, QUIET)
    assert verdict["status"] == "REVIEW" and verdict["problems"] == ["unplanned jump at 1.5s"]
    assert checked(monkeypatch, frames, QUIET, effects=[(1.4, 2.5)])["status"] == "PASS"
    assert checked(monkeypatch, frames, QUIET, source_cuts=[1.5])["status"] == "PASS"
    join = {"at": 1.5, "removed": 0.6, "jump": 1.0, "clean": True}
    assert checked(monkeypatch, frames, QUIET, [join])["problems"] == ["jump cut visible at 1.5s"]
    shot = checked(monkeypatch, frames, QUIET, [{**join, "clean": False}])
    assert shot["status"] == "PASS" and shot["joins"][0]["hidden_by"] == "shot change"
    # An emoji, or a photo that is still melting in, does not hide a join behind it.
    beside = checked(monkeypatch, frames, QUIET, [join], effects=[(1.4, 2.5)], covers=[(1.6, 2.3)])
    assert beside["problems"] == ["jump cut visible at 1.5s"]
    behind = checked(monkeypatch, frames, QUIET, [join], effects=[(1.0, 2.5)], covers=[(1.2, 2.3)])
    assert behind["status"] == "PASS" and behind["joins"][0]["hidden_by"] == "effect on top"


def test_the_check_hears_a_clip_that_starts_or_ends_inside_a_sound(monkeypatch):
    verdict = checked(monkeypatch, still(90), [-20.0] * 240)
    assert verdict["problems"] == ["clip starts in the middle of a sound", "clip ends in the middle of a sound"]


def test_a_clip_never_opens_with_more_than_the_allowed_silence():
    for silence, start in ((0.28, 0.0), (0.40, round(0.28 * 30) / 30)):
        keeps, _, _ = cc.plan([(0.0, silence)], 10.0, still(300))
        assert keeps[0][0] == pytest.approx(start, abs=1e-3) and silence - keeps[0][0] <= cc.LEAD


def test_one_shot_has_one_centre_and_an_outlier_face_does_not_move_it(monkeypatch):
    asked = []
    faces = iter([(0.30, 0.4), (0.90, 0.9), (0.32, 0.4), None, None, None])
    monkeypatch.setattr(cc, "_face_at", lambda path, rect, at: asked.append(at) or next(faces))
    keeps = [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0), (9.0, 10.0), (11.0, 12.0)]
    joins = [{"clean": c} for c in (False, True, False, False)]
    look = cc.shots("x.mp4", (0, 0, 100, 100), keeps, joins)
    assert look["sizes"] == [1.0, cc.PUNCH, cc.PUNCH, 1.0, cc.PUNCH]
    assert look["centres"] == [None, (0.32, 0.4), (0.32, 0.4), None, (0.5, 0.45)]
    assert asked[:3] == pytest.approx([3.6, 5.0, 7.4])           # spread over the shot, never in a removed pause
    assert joins[0] == {"clean": False, "centre": (0.32, 0.4), "grew": True} and joins[1] == {"clean": True}
    assert joins[2]["grew"] is False and joins[2]["centre"] == (0.32, 0.4)


def test_the_check_wants_a_real_shot_change_at_a_visible_cut(monkeypatch):
    import cv2
    rng = np.random.default_rng(1)
    wide = cv2.resize(rng.integers(60, 180, (12, 20), np.uint8), (320, 180), interpolation=cv2.INTER_CUBIC)
    zw, zh = int(320 / cc.PUNCH), int(180 / cc.PUNCH)
    x, y = int(0.4 * 320 - zw / 2), int(0.5 * 180 - zh / 2)
    x, y = max(0, x), max(0, y)
    tight = cv2.resize(wide[y:y + zh, x:x + zw], (320, 180))
    leaned = np.roll(wide, 6, axis=1)                             # the same shot, the head moved: a jump cut
    monkeypatch.setattr(cc, "SPIKE", 60.0)
    join = {"at": 1.5, "removed": 0.6, "jump": 9.0, "clean": False, "centre": (0.4, 0.5), "grew": True}
    film = lambda a, b: np.stack([a] * 45 + [b] * 45)             # noqa: E731
    assert checked(monkeypatch, film(wide, tight), QUIET, [join])["status"] == "PASS"
    assert checked(monkeypatch, film(tight, wide), QUIET, [{**join, "grew": False}])["status"] == "PASS"
    for bad in (join, {k: v for k, v in join.items() if k not in ("centre", "grew")}):
        assert checked(monkeypatch, film(wide, leaned), QUIET, [bad])["problems"] == [
            "jump cut without a new shot size at 1.5s"]


def _length(keeps):
    return sum(b - a for a, b in keeps)


def test_the_floor_keeps_the_pause_that_costs_least():
    """2026-12-23 clip2: 11.3 s became 9.87 s, under the 10 s floor (register B4)."""
    silences = [(2.0, 2.93), (5.0, 6.2)]
    free, _, _ = cc.plan(silences, 11.3, still(339))
    assert _length(free) < 10
    keeps, joins, evidence = cc.plan(silences, 11.3, still(339), min_duration=10)
    assert _length(keeps) >= 10 and len(joins) == 1
    assert joins[0]["removed"] > 0.8                       # the longer pause is still cut
    assert "10" in evidence["dropped"][0]["why"] and evidence["dropped"][0]["pause"][0] < 3


def test_the_floor_gives_back_one_pause_instead_of_many_when_one_is_enough():
    silences = [(2.0, 2.7), (4.0, 4.8), (7.0, 8.6)]        # together about 2.6 s, floor needs about 1.2 s back
    keeps, joins, _ = cc.plan(silences, 11.5, still(345), min_duration=10.1)
    assert _length(keeps) >= 10.1 and len(joins) == 2


def test_the_floor_uses_the_quiet_end_first_and_the_quiet_start_last():
    silences = [(4.0, 5.2), (9.0, float("inf"))]
    keeps, joins, evidence = cc.plan(silences, 11.5, still(345), min_duration=10)
    assert len(joins) == 1 and keeps[0][0] == 0.0          # a little more of the end, the pause stays cut
    assert 10 <= _length(keeps) < 10.05 and evidence["given_back"]["end"] > 0
    # The whole end is 0.04 s too little here: the pause comes back, and then only what is missing of the end.
    keeps, joins, _ = cc.plan(silences, 11.0, still(330), min_duration=10)
    assert joins == [] and 10 <= _length(keeps) < 10.05
    keeps, _, evidence = cc.plan([(0.0, 1.5)], 11.0, still(330), min_duration=10)
    assert 10 <= _length(keeps) < 10.05 and evidence["given_back"]["start"] > 0


def test_a_clip_already_under_the_floor_is_not_made_shorter():
    keeps, joins, _ = cc.plan([(0.0, 1.0), (4.0, 5.2)], 9.0, still(270), min_duration=10)
    assert keeps == [(0.0, 9.0)] and joins == []


def test_a_long_clip_is_trimmed_the_same_with_and_without_the_floor():
    silences = [(0.0, 1.5), (4.0, 5.2), (18.0, float("inf"))]
    plain = cc.plan(silences, 20.0, still(600))
    assert plain[:2] == cc.plan(silences, 20.0, still(600), min_duration=10)[:2]
