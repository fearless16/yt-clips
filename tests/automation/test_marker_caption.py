"""The marker caption line: phrases, states, and the real browser fit."""

import pytest

from automation import marker_caption as m
from automation.caption_engine import CaptionCue, render_transparent_cards_batch, word_timed_cues


def _words(text, start=0.0, step=0.3, length=0.28):
    return [(start + i * step, start + i * step + length, w) for i, w in enumerate(text.split())]


def _cue():
    # "bhai" spoken 0.5-0.8, "kohli" 0.9-1.3, "six" 1.5-1.9; phrase shown 0.5-2.0.
    return CaptionCue(0.5, 2.0, "bhai kohli six", "", ["bhai", "kohli", "six"],
                      [(0.5, 0.8, "bhai"), (0.9, 1.3, "kohli"), (1.5, 1.9, "six")])


def test_phrases_keep_every_word_in_order_and_stay_short():
    words = _words("maine socha tha ki Delhi Capitals isse zyada paisa nahi laga paate the bhai log")
    groups = m.group_words(words)
    assert [w for g in groups for w in g] == words
    assert all(len(" ".join(w[2] for w in g)) <= m.MAX_CHARS and len(g) <= m.MAX_WORDS for g in groups)


def test_a_pause_starts_a_new_phrase_and_a_leaning_word_does_not():
    groups = m.group_words(_words("kya shot hai") + _words("bumrah ka yorker", start=2.0))
    assert [" ".join(w[2] for w in g) for g in groups] == ["kya shot hai", "bumrah ka yorker"]
    groups = m.group_words(_words("international cricketers hai aur badhiya"))
    assert all(g[0][2] not in m.TAIL for g in groups)


def test_hold_bridges_short_gaps_and_lets_long_ones_go():
    cues = [CaptionCue(0.0, 1.0, "a", "", ["a"]), CaptionCue(1.8, 2.5, "b", "", ["b"]),
            CaptionCue(5.0, 5.9, "c", "", ["c"])]
    m.hold(cues, 6.0)
    assert [c.end for c in cues] == [1.8, 2.85, 6.0]


def test_states_are_back_to_back_and_the_marker_arrives_on_the_word():
    states = m.card_states(_cue(), "marker-royal-v1")
    assert states[0][0] == 0.5 and states[-1][1] == 2.0
    assert all(a < b for a, b, *_ in states)
    assert all(prev[1] == nxt[0] for prev, nxt in zip(states, states[1:]))
    first = {}
    for start, _, _, label in states:
        first.setdefault(label.split()[0], start)
    assert first["word1"] == pytest.approx(0.9, abs=1 / 30) and first["word2"] == pytest.approx(1.5, abs=1 / 30)


def test_overlapping_asr_times_never_move_the_marker_back():
    cue = CaptionCue(0.0, 1.0, "kya shot bhai", "", ["kya", "shot", "bhai"],
                     [(0.0, 0.5, "kya"), (0.6, 0.9, "shot"), (0.3, 1.0, "bhai")])
    order = [int(label.split()[0][4:]) for *_, label in m.card_states(cue, "marker-royal-v1")]
    assert order == sorted(order)


def test_text_is_escaped():
    assert "<b>" not in m.caption_document(["<b>six</b>"], "marker-royal-v1", 0)


@pytest.mark.parametrize("style", m.STYLES)
@pytest.mark.slow
def test_browser_fits_long_words_and_every_palette(tmp_path, style):
    pytest.importorskip("playwright.sync_api")
    words = [{"word": w, "roman": w, "start": a, "end": b} for a, b, w in
             _words("international representatives championships") + _words("six", start=3.0)]
    cues = word_timed_cues([{"start": 0, "end": 4, "words": words}], 0, 4, grouping=m.group_words,
                           phrase_fits=m.phrase_fits)
    cards = render_transparent_cards_batch(m.hold(cues, 4.0), tmp_path, style=style)
    from PIL import Image
    for card in cards:                                # nothing touches the side of the canvas
        box = Image.open(card.path).getchannel("A").point(lambda v: 255 if v > 60 else 0).getbbox()
        assert box and box[0] >= 60 and box[2] <= 1020, card.text
