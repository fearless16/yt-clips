import json

from automation import edit_plan as ep


def _words(text, step=0.5):
    return [{"start": i * step, "end": i * step + 0.4, "text": w} for i, w in enumerate(text.split())]


WORDS = _words("Bumrah ne to bahut baar maar khayi hai yaar phir World Cup se pehle "
               "dekho sab theek tha aur phir aage bhi chalta raha bhai log sun lo ab")
STOCK = {"stadium": ["a.jpg"], "batting": ["b.jpg"]}


class FakeAI:
    _provider, _model = "local", "fake"

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def generate_json(self, prompt, **kwargs):
        self.prompts.append(prompt)
        answer = self.answer.pop(0) if isinstance(self.answer, list) else self.answer
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_prompt_lists_word_ids_and_only_tags_with_images():
    prompt = ep.build_prompt(WORDS, 15.0, STOCK)
    assert "w5@2.5 maar" in prompt and "- stadium:" in prompt
    assert "- wicket:" not in prompt and "cooked" in prompt


def test_valid_plan_becomes_events_and_bad_items_get_reasons():
    plan = {"events": [
        {"word": 5, "kind": "meme", "style": "cooked", "why": "maar khayi"},
        {"word": "w10", "kind": "stock", "tag": "stadium", "why": "World Cup"},
        {"word": 99, "kind": "meme", "style": "fire"},
        {"word": 12, "kind": "stock", "tag": "wicket"},
        {"word": 13, "kind": "meme", "style": "made_up"},
    ]}
    events, rejected = ep.check_plan(plan, WORDS, 15.0, STOCK)
    assert [(e.kind, e.text or e.tag, e.start) for e in events] == [
        ("meme", "BRO GOT COOKED", 2.5), ("stock", "stadium", 5.0)]
    assert [r["reason"] for r in rejected] == [
        "word id not in the clip", "no enabled images tagged wicket", "kind/style/tag not on the menu"]


def test_timing_rules_hold_for_llm_picks():
    plan = {"events": [{"word": 0, "kind": "meme", "style": "lmao"},       # inside the first second
                       {"word": 6, "kind": "meme", "style": "cooked"},
                       {"word": 7, "kind": "meme", "style": "fire"},       # too close
                       {"word": 28, "kind": "stock", "tag": "batting"}]}   # in the closing seconds
    events, rejected = ep.check_plan(plan, WORDS, 15.0, STOCK)
    assert [e.start for e in events] == [3.0]
    assert {r["reason"] for r in rejected} >= {"too close to the previous effect",
                                               "inside the closing seconds"}


def test_plan_with_llm_records_evidence():
    ai = FakeAI(json.dumps({"events": [{"word": 5, "kind": "meme", "style": "cooked", "why": "roast"}]}))
    events, evidence = ep.plan_with_llm(WORDS, 15.0, STOCK, ai=ai)
    assert len(events) == 1 and evidence["planner"] == "local LLM edit plan"
    assert evidence["why"] == ["roast"] and evidence["model"] == "local/fake"


def test_failed_llm_plan_falls_back_to_cue_rules_with_the_error():
    events, evidence = ep.plan_with_llm(WORDS, 15.0, STOCK, ai=FakeAI("not json"))
    assert evidence["planner"].startswith("cue rules") and "JSONDecodeError" in evidence["error"]
    assert events and events[0].kind == "meme"


def test_action_photo_on_a_line_about_a_named_player_is_rejected():
    words = _words("Rohit Sharma ne bahut hi gadar tareeke se ball ko maar diya stadium mein "
                   "sab log dekh rahe the aur phir baad mein sab shant ho gaye the yaar bhai")
    plan = {"events": [{"word": 10, "kind": "stock", "tag": "big_shot"},     # 5 s after "Rohit"
                       {"word": 12, "kind": "stock", "tag": "stadium"}]}     # place photo: fine
    events, rejected = ep.check_plan(plan, words, 15.0, {"big_shot": ["x.jpg"], "stadium": ["a.jpg"]})
    assert [e.tag for e in events] == ["stadium"]
    assert rejected[0]["reason"] == "action photo on a line about Rohit"
    assert ep.named_player_near(_words("aaj koli ne shot maara"), 3) == "koli"


def test_no_photo_lands_on_the_name_itself():
    words = _words("aaj ke is bade match mein sab log Rohit Sharma ke saath the stadium mein yaar bhai sun lo ab")
    plan = {"events": [{"word": 8, "kind": "stock", "tag": "stadium"}, {"word": 13, "kind": "stock", "tag": "stadium"}]}
    events, rejected = ep.check_plan(plan, words, 15.0, {"stadium": ["a.jpg"]})
    assert [e.start for e in events] == [6.5] and rejected[0]["reason"] == "photo on the name Rohit"


def test_a_list_where_a_name_belongs_drops_only_that_item():
    words = [{"start": i * 1.0, "end": i + 0.5, "text": "haha"} for i in range(20)]
    style = next(iter(ep.MEME_STYLES))
    plan = {"events": [{"word": 3, "kind": "stock", "tag": ["wicket"]}, {"word": 5, "kind": "meme", "style": {}},
                       {"word": 9, "kind": "meme", "style": style}]}
    events, rejected = ep.check_plan(plan, words, 20.0, {})
    assert [e.start for e in events] == [9.0] and len(rejected) == 2


def test_an_unreadable_answer_is_asked_once_more():
    good = json.dumps({"events": [{"word": 5, "kind": "meme", "style": "cooked", "why": "roast"}]})
    ai = FakeAI([ValueError("cut in the middle"), good])
    events, evidence = ep.plan_with_llm(WORDS, 15.0, STOCK, ai=ai)
    assert len(events) == 1 and len(ai.prompts) == 2 and "cut" in evidence["retry"]


def test_a_dead_server_is_not_asked_twice():
    ai = FakeAI(RuntimeError("Connection error."))
    _, evidence = ep.plan_with_llm(WORDS, 15.0, STOCK, ai=ai)
    assert len(ai.prompts) == 1 and evidence["planner"].startswith("cue rules")


def test_a_country_in_one_caption_word_is_not_a_player():
    words = _words("yeh match versus X ke stadium mein hai")
    words[3]["text"] = "New Zealand"
    assert ep.named_player_near(words, 5) is None
    words[3]["text"] = "Virat Kohli"
    assert ep.named_player_near(words, 5) == "Virat Kohli"
