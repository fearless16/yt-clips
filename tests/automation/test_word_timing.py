import numpy as np

from automation import word_timing as wt
from automation.speech_alignment import finish_breath


def spoken(text, start=0.0, step=0.3):
    return [{"word": w, "start": start + i * step, "end": start + (i + 1) * step} for i, w in enumerate(text.split())]


def levels(seconds, *loud):
    out = np.full(int(seconds * 100), -70.0)
    for a, b in loud:
        out[int(a * 100):int(b * 100)] = -20.0
    return out


def test_a_word_starts_with_its_sound_and_ends_at_the_pause():
    words = [{"word": "kya", "start": 0.0, "end": 1.1, "dtw": 1.15}, {"word": "shot", "start": 1.1, "end": 3.0, "dtw": 2.2}]
    first, second = wt.refine(words, levels(4, (1.0, 1.4), (2.0, 2.6)))
    assert (first["start"], first["end"]) == (1.0, 1.4) and (second["start"], second["end"]) == (2.0, 2.6)
    assert (first["asr_start"], first["asr_end"]) == (0.0, 1.1)      # the engine's own time is kept


def test_words_without_attention_times_are_left_alone():
    words = [{"word": "a", "start": 0.0, "end": 1.0, "dtw": 0.5}, {"word": "b", "start": 1.0, "end": 2.0}]
    assert wt.refine(words, levels(2, (0, 2))) == words


def test_speech_the_decoder_skipped_is_measured():
    words = spoken("ek do teen chaar paanch chhe saat aath", 0.0)      # 0.0-2.4 s
    assert wt.unheard(words, levels(6, (0, 2.4), (3.0, 6.0)), 0.0, 6.0) >= 2.9
    assert wt.unheard(words, levels(6, (0, 2.4)), 0.0, 6.0) == 0.0


def test_a_sentence_written_twice_loses_the_copy_without_sound():
    said = spoken("aap pata hi kaun se nashe mein kal wala match", 2.0)
    copy = spoken("aap pata hi kon sa nashe me kal wala match", 1.5, 0.05)
    words = spoken("run ho gaya", 0.0) + copy + said
    assert [words[i] for i in wt.drop_echo(words)] == spoken("run ho gaya", 0.0) + said
    chant = spoken("ho gaya ho gaya ho gaya ho gaya ho gaya", 0.0, 0.12)      # really said again and again
    assert wt.drop_echo(chant) == list(range(len(chant)))
    quick = spoken("ek do teen chaar paanch", 0.0, 0.05) + spoken("alag baat hai yeh poori", 1.0)
    assert len(wt.drop_echo(quick)) == len(quick)                           # fast, but not a copy


def test_the_end_takes_the_rest_of_a_short_breath_and_nothing_more():
    def end_of(*after):
        words = [{"word": "x", "start": a, "end": b} for a, b in ((9.0, 10.0), *after)]
        return finish_breath([{"words": words}], 10.0, max_end=60.0)
    assert end_of((10.0, 10.3), (10.3, 10.5), (11.5, 12.0)) == 10.5      # "... done bhai."
    assert end_of((10.0, 10.35), (10.35, 11.3), (12.0, 12.5)) == 10.0    # the next sentence stays out
    assert end_of((10.4, 10.8)) == 10.0                                  # the speaker had stopped


def test_the_last_words_keep_their_sound_when_silence_follows():
    sound = levels(4, (1.0, 1.4), (2.0, 2.6))
    words = [{"word": "kya", "start": 0.0, "end": 1.1, "dtw": 1.1}, {"word": "shot", "start": 1.1, "end": 3.0, "dtw": 2.1},
             {"word": "hai", "start": 3.0, "end": 4.0, "dtw": 3.4}]      # heard 0.8 s into the closing silence
    last = wt.refine(words, sound)[-1]
    assert 2.1 < last["start"] < 2.6 and last["end"] == 2.6
    # Several words on the very last instant, with and without silence there.
    for tail in (sound, levels(4, (1.0, 4.0))):
        piled = [words[0]] + [{"word": w, "start": 3.9, "end": 4.0, "dtw": 4.0} for w in ("a", "b", "c")]
        refined = wt.refine(piled, tail)
        assert all(w["end"] - w["start"] >= 0.03 for w in refined)
        assert all(x["end"] <= y["start"] + 1e-6 for x, y in zip(refined, refined[1:]))
