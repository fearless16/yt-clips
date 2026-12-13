"""One entry adds a Shorts layout or an effect; a missing font is named before the long stages start."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from automation import edit_plan
from automation import effects_layer as fx
from automation.compositions import COMPOSITIONS
from automation.stages import preflight
from utils import fonts


def test_a_new_effect_kind_is_checked_scheduled_and_drawn(monkeypatch, tmp_path):
    monkeypatch.setitem(edit_plan.CHOICES, "flash", lambda item, words, index, stock: (item["tag"], None))
    monkeypatch.setitem(fx.EFFECTS, "flash", fx.Effect(
        draw=lambda graph, i, event: graph.overlay("flash", 0, 0, f"e{i}"),
        place=lambda plan, start, cue, value: (fx.Event("flash", start, 1.0, cue, tag=value), 1.0)))
    words = [{"start": float(i), "end": i + 0.5, "text": "shot"} for i in range(12)]

    events, rejected = edit_plan.check_plan(
        {"events": [{"word": 3, "kind": "flash", "tag": "white"}]}, words, 12.0, {})
    command = fx.build_command("in.mp4", "out.mp4", events, 12.0, tmp_path)

    assert [(e.kind, e.start, e.tag) for e in events] == [("flash", 3.0, "white")]
    assert rejected == []
    assert "[v0][flash]overlay=0:0" in command[command.index("-filter_complex") + 1]


@pytest.mark.parametrize("name", COMPOSITIONS)
def test_every_layout_names_a_renderer_that_exists(name):
    layout = COMPOSITIONS[name]
    assert callable(layout.load_renderer()) or layout.kind == "portrait"


def test_bundled_fonts_are_in_the_repository():
    assert fonts.missing(fonts.BUNDLED) == []


def _check_fonts():
    reasons = []
    preflight._check_fonts(SimpleNamespace(abort=reasons.append))
    return reasons


def test_preflight_names_a_missing_bundled_font(monkeypatch):
    monkeypatch.setattr(fonts, "BUNDLED", (Path("gone/Anton.ttf"),))
    assert len(reasons := _check_fonts()) == 1 and "Anton.ttf" in reasons[0]


def test_a_missing_effects_font_does_not_stop_the_run(monkeypatch):
    monkeypatch.setattr(fonts, "EFFECTS", (Path("gone/emoji.ttf"),))
    assert _check_fonts() == []
