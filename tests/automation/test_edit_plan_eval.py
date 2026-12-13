import pytest

from automation import edit_plan_eval as ev
from automation.effects_layer import Event


def _case(**labels):
    text = ("Bumrah ne to bahut baar maar khayi hai yaar phir World Cup se pehle "
            "dekho sab theek tha aur phir aage bhi chalta raha bhai log sun lo ab")
    words = [{"start": i * 0.5, "end": i * 0.5 + 0.4, "text": w} for i, w in enumerate(text.split())]
    return {"id": "t", "duration": 15.0, "words": words, **labels}


STOCK = {"stadium": ["a.jpg"]}
MOMENTS = [{"words": [5, 6], "meme": ["cooked"], "note": "roast"},
           {"words": [10, 12], "stock": ["stadium", "wicket"], "note": "place"}]


def meme(start, caption):
    return Event("meme", start, 1.4, "cue", text=caption)


def stock(start, tag):
    return Event("stock", start, 2.2, "cue", tag=tag)


def test_verdicts_good_wrong_bad_extra():
    case = _case(moments=MOMENTS, avoid=[{"words": [0, 0], "kind": "stock", "note": "name"}],
                 max_effects=3)
    events = [stock(0.0, "stadium"), meme(2.5, "BRO GOT COOKED"), meme(5.0, "LMAO"),
              stock(9.0, "stadium")]
    result = ev.score_case(case, events, STOCK)
    assert [r["verdict"] for r in result["rows"]] == ["bad", "good", "wrong", "extra"]
    assert result["rows"][2]["note"] == "allowed here: stock stadium"  # wicket has no images
    assert (result["moments"], result["hit"], result["over_cap"]) == (2, 1, 1)


def test_late_word_still_matches_when_schedule_delays_it():
    result = ev.score_case(_case(moments=MOMENTS), [meme(3.5, "BRO GOT COOKED")], STOCK)
    assert result["rows"][0]["verdict"] == "good"


def test_unreachable_moments_do_not_count():
    case = _case(moments=[{"words": [0, 0], "meme": ["lmao"]},          # first second
                          {"words": [27, 28], "meme": ["lmao"]},        # closing seconds
                          {"words": [25, 26], "stock": ["stadium"]},    # < 1 s of stock fits
                          {"words": [14, 15], "stock": ["wicket"]}])    # no images
    assert ev.score_case(case, [], STOCK)["moments"] == 0


def test_summary_scores_runs():
    good = ev.score_case(_case(moments=MOMENTS), [meme(2.5, "BRO GOT COOKED"), stock(5.0, "stadium")], STOCK)
    bad = ev.score_case(_case(moments=MOMENTS, avoid=[{"words": [0, 28]}]), [meme(2.5, "LMAO")], STOCK)
    total = ev.summarize([good, bad])
    assert (total["recall"], total["precision"], total["bad"]) == (0.5, 0.667, 1)
    assert total["score"] == round(0.5 + 0.667 - 1.0, 3)


def test_moment_refused_by_code_rules_is_counted_and_stays_in_recall():
    case = _case(moments=[{"words": [0, 1], "stock": ["wicket"]},    # an action photo on Bumrah's name
                          {"words": [10, 12], "stock": ["stadium"]}])
    case["words"] = [{**w, "start": w["start"] + 1, "end": w["end"] + 1} for w in case["words"]]
    result = ev.score_case(case, [], {"stadium": ["a.jpg"], "wicket": ["w.jpg"]})
    assert (result["moments"], result["blocked"]) == (2, 1)


def test_old_report_rows_score_the_same_again():
    case = _case(moments=MOMENTS)
    first = ev.score_case(case, [meme(2.5, "BRO GOT COOKED"), stock(5.0, "stadium")], STOCK)
    again = ev.score_case(case, [ev.event_from_row(row) for row in first["rows"]], STOCK)
    assert again == first


def test_model_failure_is_counted():
    result = ev.score_case(_case(moments=MOMENTS), [], STOCK)
    assert ev.summarize([{**result, "error": "APIConnectionError"}, result])["fell_back"] == 1


def _tool():
    from tools import eval_edit_plan
    return eval_edit_plan


class _FakeAI:
    _provider, _model = "fake", "fake"

    def generate_json(self, *args, **kwargs):
        return '{"events": [{"word": 5, "kind": "meme", "style": "cooked"}]}'


def test_replay_repeats_a_recorded_run_and_refuses_a_changed_prompt(monkeypatch):
    tool, cases = _tool(), [_case(moments=MOMENTS)]
    monkeypatch.setattr(tool.fx, "load_stock_index", lambda: STOCK)
    live = tool.run(cases, "llm", ai=tool.Recorder(_FakeAI()))
    replay = tool.Replay({"label": "fake", "cases": live})
    again = tool.run(cases, "llm", ai=replay)
    assert again[0]["rows"] == live[0]["rows"] and live[0]["hit"] == 1
    monkeypatch.setattr(tool.ep, "SYSTEM", "another prompt")
    with pytest.raises(SystemExit, match="prompt changed"):
        tool.run(cases, "llm", ai=replay)
