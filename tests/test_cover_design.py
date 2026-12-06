import numpy as np
import pytest
from PIL import Image

from automation.cover_design import CANVAS, MAX_UPSCALE, TEXT_BOTTOM, compose_cover
from automation.cover_frames import overlay_mask, solve_window

SOURCE = (2560, 1440)
FACE = [1000, 420, 560, 640]          # landmark hull: forehead to chin
CHAT = [1900, 120, 2540, 1300]        # right-hand chat column
CALLOUT = [80, 1120, 880, 1420]       # lower-left chat callout


def source():
    image = Image.new("RGB", SOURCE, (70, 90, 110))
    image.paste((190, 140, 110), tuple(FACE[:2] + [FACE[0] + FACE[2], FACE[1] + FACE[3]]))
    return image


def window_dict(window):
    return dict(zip(("x", "y", "width", "height"), window))


def test_cover_is_portrait_with_hook_clear_of_feed_band_and_mouth():
    window = [820, 0, 920, 1110]
    image, evidence = compose_cover(source(), window_dict(window), "ITNI JALDI?", FACE)
    assert image.size == CANVAS
    assert evidence["design"] == "spotlight-v2"
    assert evidence["text"] == "ITNI JALDI?"
    left, top, right, bottom = evidence["text_bounds"]
    assert left >= 40 and right <= CANVAS[0] - 40
    assert bottom <= TEXT_BOTTOM               # stroke and tilt are measured
    assert top >= evidence["mouth_y"]          # hook never sits over the mouth
    assert 1 <= evidence["upscale"] <= MAX_UPSCALE
    assert evidence["review_status"] == "NOT CHECKED"


def test_cover_without_face_or_text_still_composes():
    image, evidence = compose_cover(Image.new("RGB", (1080, 1920)), None, "")
    assert image.size == CANVAS and evidence["text_bounds"] is None


@pytest.mark.parametrize("text", ["one two three four", "x" * 60])
def test_cover_rejects_long_copy_instead_of_truncating(text):
    with pytest.raises(ValueError):
        compose_cover(source(), None, text)


@pytest.mark.parametrize("crop", [
    {"x": -1, "y": 0, "width": 830, "height": 1040},
    {"x": 580, "y": 0, "width": 2000, "height": 1040},
    {"x": 580, "y": 0, "width": 0, "height": 1040},
])
def test_cover_rejects_out_of_source_crop(crop):
    with pytest.raises(ValueError):
        compose_cover(source(), crop, "ITNI JALDI?")


def _overlaps(window, box):
    x, y, w, h = window
    return not (x + w <= box[0] or box[2] <= x or y + h <= box[1] or box[3] <= y)


def test_window_keeps_face_and_avoids_chat_column_and_callout():
    mask = overlay_mask(SOURCE, [[CHAT, CALLOUT]])
    window = solve_window(SOURCE, mask, FACE)
    assert window is not None
    x, y, w, h = window
    assert x <= FACE[0] and x + w >= FACE[0] + FACE[2]
    assert y <= FACE[1] and y + h >= FACE[1] + FACE[3]
    assert not _overlaps(window, CHAT) and not _overlaps(window, CALLOUT)
    assert w >= CANVAS[0] / MAX_UPSCALE


def test_no_window_when_overlay_covers_the_face():
    covering = [FACE[0], FACE[1] + 200, FACE[0] + FACE[2], FACE[1] + 400]
    assert solve_window(SOURCE, overlay_mask(SOURCE, [[covering]]), FACE) is None


def test_overlay_mask_merges_chat_lines_into_one_panel():
    lines = [[1900, y, 2400, y + 24] for y in range(200, 800, 40)]
    mask = overlay_mask(SOURCE, [lines])
    # The gaps between chat lines are masked too, not just the glyph rows.
    assert mask[(200 + 36) // 8, 2100 // 8] and mask[(600 + 30) // 8, 2100 // 8]
    assert not mask[700 // 8, 1200 // 8]


@pytest.mark.parametrize("text", ["WOW", "PEHLE OVER MEIN?", "ECONOMY EIGHT NINE"])
def test_hook_never_enters_feed_band_even_when_pushed_to_its_limit(text):
    # Mouth near the window bottom forces the hook to TEXT_BOTTOM; the stroke
    # and tilt must be measured, not clipped, so the bottom stays clear.
    image = Image.new("RGB", (1200, 1500), (120, 100, 90))
    cover, evidence = compose_cover(image, None, text, [400, 700, 400, 700])
    assert evidence["text_bounds"][3] <= TEXT_BOTTOM


def test_head_is_not_feathered_when_window_starts_at_the_hair():
    image = Image.new("RGB", (1200, 1500), (200, 60, 40))
    cover, evidence = compose_cover(image, None, "WOW", [400, 180, 400, 500])
    assert evidence["subject_box"][1] > 0
    hair_y = 40  # HEAD_TOP
    assert cover.getpixel((540, hair_y + 4))[0] > 150


def test_punctuation_only_tokens_are_dropped_from_hook():
    _, evidence = compose_cover(Image.new("RGB", (1080, 1920)), None, "Economy 8-9 =")
    assert evidence["text"] == "ECONOMY 8-9"
