"""Contract for per-clip packaging (automation/seo/seo.py, cancer register C4)."""
import json
import os

import pytest

from automation.artifacts import COVER_MAX_CHARS, atomic_json
from automation.seo import seo

TRANSCRIPT = "Arre Kohli ne kya six maara yaar, seedha stadium ke bahar! India ab jeet jayega."
TITLE = "India vs New Zealand live commentary"


class FakeAI:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []
        self.calls = []

    def generate_json(self, prompt, system, **kwargs):
        self.calls.append(kwargs)
        self.prompts.append(json.loads(prompt))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps(answer)


def good(**overrides):
    return {"title": "Kohli ka six seedha stadium ke bahar 🏏", "cover_text": "Kohli Six Gone Big",
            "description": "Kohli smashes a huge six and the commentary loses it. #INDvsNZ",
            "tags": ["Kohli six", "India vs New Zealand", "Kohli six", "cricket reaction"],
            "hashtags": ["#INDvsNZ", "Kohli"], **overrides}


@pytest.fixture
def ai(monkeypatch):
    def install(*answers):
        fake = FakeAI(*answers)
        monkeypatch.setattr(seo, "_get_ai", lambda: fake)
        return fake
    return install


def test_valid_answer_is_repaired_not_blocked(ai):
    fake = ai(good())
    meta = seo.build_metadata("clip1", TRANSCRIPT, TITLE)
    assert meta["seo_method"] == "llm" and len(fake.prompts) == 1
    assert "🏏" not in meta["title"] and len(meta["title"]) <= 60
    assert meta["cover_text"] == "Kohli Six Gone Big"        # a whole phrase is kept
    assert meta["hashtags"][0] == "#Shorts" and len(meta["hashtags"]) <= 3
    assert meta["tags"].count("Kohli six") == 1                # deduped
    body, _, tail = meta["description"].rpartition("\n\n")
    assert "#" not in body and tail.startswith("#Shorts")
    assert meta["seo_inputs"]["transcript"] == TRANSCRIPT       # retry can rebuild


def test_ungrounded_name_gets_one_corrective_retry(ai):
    fake = ai(good(title="Rohit Sharma ka six"), good())
    meta = seo.build_metadata("clip1", TRANSCRIPT, TITLE)
    assert meta["seo_method"] == "llm"
    assert "rohit" in json.dumps(fake.prompts[1]["fix_these_problems_from_your_last_answer"]).lower()


def test_repeated_fact_problem_routes_to_template_for_owner(ai):
    ai(good(title="Rohit Sharma ka six"), good(title="Rohit Sharma again"))
    meta = seo.build_metadata("clip1", TRANSCRIPT, TITLE)
    assert meta["seo_method"] == "template" and "rohit" in meta["seo_error"].lower()
    assert "rohit" not in json.dumps(meta).lower().replace(meta["seo_error"].lower(), "")
    assert meta["title"] and 1 <= len(meta["cover_text"].split()) <= 5


def test_provider_failure_is_one_call_with_the_real_reason(ai):
    fake = ai(TimeoutError("read timed out"))
    meta = seo.build_metadata("clip1", TRANSCRIPT, TITLE)
    assert len(fake.prompts) == 1
    assert meta["seo_method"] == "template" and meta["seo_error"].startswith("TimeoutError")
    assert meta["metadata_valid"] is True and "India" in meta["title"]


def test_legacy_marker_always_resolves_and_receipts_are_never_repackaged(ai, tmp_path):
    ai(RuntimeError("provider down"))
    atomic_json(tmp_path / "clip1_seo_failed.json", {"transcript": TRANSCRIPT, "video_title": TITLE})
    atomic_json(tmp_path / "clip2_seo_failed.json", {"transcript": TRANSCRIPT})
    atomic_json(tmp_path / "clip2_delivery.json", {"status": "COMPLETE"})
    assert seo.retry_failed_seo(str(tmp_path)) == {"recovered": 0, "total": 1}
    assert not (tmp_path / "clip1_seo_failed.json").exists()       # A4: scripted exit
    assert json.loads((tmp_path / "clip1_metadata.json").read_text())["seo_method"] == "template"
    assert (tmp_path / "clip2_seo_failed.json").exists()             # uploaded clip untouched


def test_template_upgrades_when_the_provider_returns(ai, tmp_path):
    ai(RuntimeError("down"))
    seo.write_metadata(str(tmp_path), "clip1", seo.build_metadata("clip1", TRANSCRIPT, TITLE))
    ai(RuntimeError("still down"))
    assert seo.retry_failed_seo(str(tmp_path)) == {"recovered": 0, "total": 1}
    ai(good())
    assert seo.retry_failed_seo(str(tmp_path), include_templates=False) == {"recovered": 0, "total": 0}
    assert seo.retry_failed_seo(str(tmp_path)) == {"recovered": 1, "total": 1}
    assert json.loads((tmp_path / "clip1_metadata.json").read_text())["seo_method"] == "llm"


def test_template_metadata_needs_the_owner_in_release_review(ai, tmp_path):
    from automation.release_review import prepare_review, release_status, sha256
    clip, source = tmp_path / "clip1.mp4", tmp_path / "source.mp4"
    clip.write_bytes(b"clip")
    source.write_bytes(b"source")
    clip.with_name("clip1_thumb.jpg").write_bytes(b"cover")
    atomic_json(clip.with_name("clip1_qc.json"), {"status": "PASS", "media_sha256": sha256(clip)})
    atomic_json(clip.with_name("clip1_edit.json"), {
        "schema_version": 1, "source_path": str(source), "source_start": 1.0, "source_end": 20.0,
        "completeness": {"status": "PASS", "method": "text_only", "reason": "ok", "source_range": [1.0, 20.0]}})
    ai(RuntimeError("down"))
    seo.write_metadata(str(tmp_path), "clip1", seo.build_metadata("clip1", TRANSCRIPT, TITLE))
    payload = prepare_review(clip, source, mode="auto")
    assert payload["checks"]["metadata_valid"]["status"] == "NEEDS_OWNER"
    assert payload["approval"] is None and release_status(clip)[0] == "REVIEW"


def test_player_named_in_devanagari_speech_is_grounded(ai):
    fake = ai(good(title="Dhoni ka six seedha bahar", cover_text="Dhoni Six",
                   description="Dhoni ka bada six, commentary reaction.", tags=["Dhoni six"],
                   hashtags=["#Dhoni"]))
    meta = seo.build_metadata("clip1", "धोनी ने छक्का मारा यार, बुमराह भी हैरान", TITLE)
    assert meta["seo_method"] == "llm" and len(fake.prompts) == 1


def test_model_reads_the_words_as_spoken_not_a_phonetic_copy(ai):
    """Real run 2026-12-12: "sundara deedee" went in, "Sundar Dee Dee" came out on the cover."""
    fake = ai(good(title="Pan card banane gaya tha", cover_text="Sundar Didi",
                   description="Pan card banane gaya tha, wahan ek didi mili.", hashtags=[]))
    speech = "मैं पैन कार्ड बनाने गया था वहां एक बहुत सुंदर दीदी थी"
    meta = seo.build_metadata("clip1", speech, "धोनी LIVE")
    assert fake.prompts[0]["clip_transcript"] == speech
    assert "deedee" not in json.dumps(fake.prompts[0])
    assert meta["cover_text"] == "Sundar Didi" and meta["seo_method"] == "llm"


def test_team_named_in_devanagari_speech_is_not_called_invented(ai):
    """Real run 2026-12-12: the clip said गुजरात टाइटंस, the check rejected "Gujarat Titans"."""
    fake = ai(good(title="Gurnoor Brar Gujarat Titans se trade", cover_text="Trade Ho Gaya",
                   description="Gurnoor Brar ka trade Gujarat Titans se ho gaya hai.", hashtags=[]))
    meta = seo.build_metadata("clip1", "गुरनूर ब्रार बैक टू पंजाब किंग्स फ्रॉम गुजरात टाइटंस", "")
    assert meta["seo_method"] == "llm" and len(fake.prompts) == 1


def test_sound_match_does_not_ground_a_name_nobody_said(ai):
    wrong = good(title="Kohli ka six", cover_text="Kohli Six", description="Kohli ka bada six, commentary reaction.",
                 hashtags=[])
    ai(wrong, wrong)
    meta = seo.build_metadata("clip1", "क्या खेल खेला भाई, खाली मैदान में रन बनाए", "")
    assert meta["seo_method"] == "template" and "kohli" in meta["seo_error"].lower()


FAN = "यार ये पंखा इतना आवाज करता है कि हेलीकॉप्टर लगता है"
FAN_ABOUT = "He jokes that the ceiling fan is as loud as a helicopter, live on stream."


def options(*pairs):
    return {**good(description=FAN_ABOUT, hashtags=[]), "title": None, "cover_text": None, "point": "Pankha bahut awaaz karta hai.",
            "options": [{"title": title, "cover_text": cover} for title, cover in pairs]}


def votes(best, *clear):
    return {"best_title": best, "best_cover": best, "options": [{"n": n, "cover_says": "x", "cover_ok": ok, "title_ok": ok}
                                      for n, ok in enumerate(clear, 1)]}


def test_title_in_the_speakers_words_beats_a_report_about_him(ai):
    ai(options(("Pankhe ki awaaz wali baat", "Pankha Awaaz Karta Hai"),
               ("Yaar ye pankha itna awaaz karta hai ki helicopter lagta hai mujhe yaar", "Pankha Hai Ya Helicopter"),
               ("Ye pankha hai ya helicopter?", "Pankha Hai Ya Helicopter")), RuntimeError("no check"))
    meta = seo.build_metadata("clip1", FAN, "Live")
    assert meta["title"] == "Ye pankha hai ya helicopter?" and meta["cover_text"] == "Pankha Hai Ya Helicopter"
    assert len(meta["title_options"]) == 2 and all(o["title_fault"] for o in meta["title_options"])


def test_option_a_stranger_understands_wins_with_its_own_cover(ai):
    ai(options(("Pankha awaaz karta hai", "Pankha Awaaz Nahi"), ("Ye pankha awaaz karta hai yaar", "Pankha Lagta Hai"),
               ("Ye pankha hai ya helicopter?", "Pankha Hai Ya Helicopter")), votes(3, False, True, True))
    meta = seo.build_metadata("clip1", FAN, "Live")
    assert (meta["title"], meta["cover_text"]) == ("Ye pankha hai ya helicopter?", "Pankha Hai Ya Helicopter")
    assert "not clear" in next(o["cover_fault"] for o in meta["title_options"] if o["cover_text"] == "Pankha Awaaz Nahi")


def test_unclear_options_get_one_retry_and_never_cost_the_clip_its_title(ai):
    bad = options(("Pankha awaaz karta hai", "Pankha Awaaz Nahi"), ("Pankha helicopter lagta hai", "Pankha Helicopter"))
    fake = ai(bad, votes(0, False, False), TimeoutError("slow"))
    meta = seo.build_metadata("clip1", FAN, "Live")
    assert meta["seo_method"] == "llm" and meta["title"] == "Pankha awaaz karta hai"
    assert "Pankha Awaaz Nahi" in json.dumps(fake.prompts[2]["fix_these_problems_from_your_last_answer"])


def test_a_title_with_an_invented_name_gives_way_to_the_next_option(ai):
    ai(options(("Rohit ne kya six maara", "Kya Six Maara"), ("Kohli ne kya six maara", "Kohli Ka Six Dekho")),
       votes(1, True, True))
    meta = seo.build_metadata("clip1", TRANSCRIPT, TITLE)
    assert (meta["title"], meta["cover_text"]) == ("Kohli ne kya six maara", "Kohli Ka Six Dekho")


def test_cover_is_never_wider_than_the_cover_allows():
    words = seo.normalise({"title": "Ye pankha hai ya helicopter?", "cover_text": "Yaar Ye Pankha Hai Ya Helicopter Hai"})["cover_text"]
    assert len(words) <= COVER_MAX_CHARS and words == "Yaar Ye Pankha Hai Ya"


def test_a_clear_title_takes_the_clear_cover_of_another_option(ai):
    """Real run 2026-12-12: five good titles, and the one clear cover sat on a worse title."""
    half = votes(0, False, False)
    half["options"][0]["title_ok"] = half["options"][1]["cover_ok"] = True
    fake = ai(options(("Ye pankha hai ya helicopter?", "Pankha Awaaz Nahi"),
                      ("Pankha helicopter lagta hai", "Pankha Hai Ya Helicopter")), half)
    meta = seo.build_metadata("clip1", FAN, "Live")
    assert (meta["title"], meta["cover_text"]) == ("Ye pankha hai ya helicopter?", "Pankha Hai Ya Helicopter")
    assert len(fake.prompts) == 2 and not meta["title_fault"] and not meta["cover_fault"]


def test_a_title_cut_in_the_middle_never_passes_as_a_whole_one():
    long = "Yaar ye pankha itna awaaz karta hai ki mujhe helicopter lagta hai aur main so nahi pata hu kabhi"
    found = seo._options({"options": [{"title": long, "cover_text": "Pankha Hai Ya Helicopter"}]}, FAN, seo._settings())
    assert len(found[0]["title"]) <= seo._settings()["title_max"] and "longer" in found[0]["title_fault"]


def test_an_unreadable_answer_gets_one_more_try(ai):
    fake = ai(ValueError("cut in the middle"), options(("Ye pankha hai ya helicopter?", "Pankha Hai Ya Helicopter"),
                                                        ("Pankha helicopter lagta hai", "Pankha Awaaz")), votes(1, True, False))
    meta = seo.build_metadata("clip1", FAN, "Live")
    assert meta["seo_method"] == "llm" and meta["title"] == "Ye pankha hai ya helicopter?" and len(fake.prompts) == 3
    # The same seeded request would be cut again, so the second one goes without thinking.
    assert [call.get("thinking") for call in fake.calls[:2]] == [None, False]


def test_a_correction_retry_keeps_thinking(ai):
    fake = ai(good(title="Dhoni ka six dekho bhai"), good())
    assert seo.build_metadata("clip1", TRANSCRIPT, TITLE)["seo_method"] == "llm"
    assert [call.get("thinking") for call in fake.calls] == [None, None]


# --- H4: the cover asks the craving the cue opened ---

def test_craving_reaches_the_prompt_and_the_retry_inputs(ai):
    fake = ai(good())
    meta = seo.build_metadata("clip1", TRANSCRIPT, TITLE, craving="Will Kohli hit another six?")
    assert fake.prompts[0]["craving"] == "Will Kohli hit another six?"
    assert meta["seo_inputs"]["craving"] == "Will Kohli hit another six?"
    assert "craving" in seo.SYSTEM and "cover_text" in seo.SYSTEM


def test_no_craving_leaves_the_old_prompt_unchanged(ai):
    fake = ai(good())
    meta = seo.build_metadata("clip1", TRANSCRIPT, TITLE)
    assert "craving" not in fake.prompts[0] and "craving" not in meta["seo_inputs"]


def test_only_a_complete_loop_lends_its_craving_to_the_cover():
    from automation.beats import cover_craving
    done = {"craving": "Kya Bumrah khelega?", "flags": [], "complete": True}
    assert cover_craving({"beats": done}) == "Kya Bumrah khelega?"
    assert cover_craving({"beats": {**done, "flags": ["reward_early"], "complete": False}}) == ""
    assert cover_craving({"beats": None}) == cover_craving({}) == ""


def test_every_packaging_path_carries_the_craving_of_a_complete_loop(monkeypatch):
    from automation.render import packaging
    seen = []
    monkeypatch.setattr("automation.seo.seo.build_metadata", lambda *a, **k: seen.append(k) or {})
    done = {"craving": "Kya Bumrah khelega?", "flags": [], "complete": True}
    packaging.seo_worker("clip1", {"text": "t", "beats": done}, {})
    packaging.seo_worker("clip2", {"text": "t"}, {})
    assert seen == [{"craving": "Kya Bumrah khelega?"}, {}]
    # SEO timed out to the template: retry_failed_seo rebuilds from seo_inputs, so the craving must be there too
    assert packaging._template({"text": "t", "beats": done}, {}, "timeout")["seo_inputs"]["craving"] == "Kya Bumrah khelega?"
    assert "craving" not in packaging._template({"text": "t"}, {}, "timeout")["seo_inputs"]


# Register B1 (2026-12-23): a re-run with --skip-export must not change what a person decided on.
@pytest.fixture
def template_clip(ai, tmp_path):
    """A rendered clip with template packaging, its machine-drawn cover and a review waiting for the owner."""
    from automation.release_review import prepare_review, sha256
    clip, source = tmp_path / "clip1.mp4", tmp_path / "source.mp4"
    clip.write_bytes(b"encoded clip")
    source.write_bytes(b"source")
    ai(RuntimeError("down"))
    meta = seo.write_metadata(str(tmp_path), "clip1", seo.build_metadata("clip1", TRANSCRIPT, TITLE))
    cover = tmp_path / "clip1_thumb.jpg"
    cover.write_bytes(b"cover with the template words")
    atomic_json(tmp_path / "clip1_cover.json", {"text": meta["cover_text"], "cover_sha256": sha256(cover)})
    atomic_json(tmp_path / "clip1_qc.json", {"status": "PASS", "media_sha256": sha256(clip)})
    atomic_json(tmp_path / "clip1_edit.json", {
        "source_path": str(source), "source_start": 10.0, "source_end": 30.0,
        "completeness": {"status": "PASS", "method": "text_only", "reason": "whole thought"}})
    prepare_review(clip, source, mode="auto")
    return clip


def test_packaging_the_owner_approved_is_never_rewritten(ai, template_clip):
    from automation.release_review import approve, prepare_review, release_status
    clip, folder = template_clip, template_clip.parent
    approve(clip, "Owner")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    fake = ai(good())
    assert seo.retry_failed_seo(str(folder)) == {"recovered": 0, "total": 0}
    prepare_review(clip, mode="auto")
    assert fake.prompts == [] and before == {p.name: p.read_bytes() for p in folder.iterdir()}
    assert release_status(clip) == ("READY", [])


def test_an_approval_that_lands_during_the_llm_call_wins(ai, template_clip, monkeypatch):
    from automation.release_review import approve, release_status
    build = seo.build_metadata
    ai(good())
    monkeypatch.setattr(seo, "build_metadata", lambda *a: (approve(template_clip, "Owner"), build(*a))[1])
    assert seo.retry_failed_seo(str(template_clip.parent))["recovered"] == 0
    assert release_status(template_clip) == ("READY", [])


def test_a_rejected_clip_costs_no_llm_call(ai, template_clip):
    from automation.release_review import reject
    reject(template_clip, "Owner", "boring")
    fake = ai(good())
    assert seo.retry_failed_seo(str(template_clip.parent)) == {"recovered": 0, "total": 0}
    assert fake.prompts == []


def test_new_cover_words_retire_the_old_picture(ai, template_clip):
    folder = template_clip.parent
    ai(good())
    assert seo.retry_failed_seo(str(folder)) == {"recovered": 1, "total": 1}
    assert not (folder / "clip1_thumb.jpg").exists() and not (folder / "clip1_cover.json").exists()
    kept = {p.suffix: p.read_bytes() for p in (folder / ".review-archive").iterdir() if "review" not in p.name}
    assert kept[".jpg"] == b"cover with the template words" and ".json" in kept      # archived, not deleted
    assert not (folder / "clip1_delivery.lock").exists()


def test_a_cover_with_the_same_words_stays(ai, template_clip):
    folder = template_clip.parent
    words = json.loads((folder / "clip1_cover.json").read_text(encoding="utf-8"))["text"]
    ai(good(cover_text=words))
    assert seo.retry_failed_seo(str(folder))["recovered"] == 1
    assert (folder / "clip1_thumb.jpg").exists()


@pytest.mark.parametrize("evidence", ["missing", "of another picture"])
def test_a_cover_a_person_put_there_keeps_its_packaging(ai, template_clip, evidence):
    folder = template_clip.parent
    if evidence == "missing":
        (folder / "clip1_cover.json").unlink()
    else:
        (folder / "clip1_thumb.jpg").write_bytes(b"artwork of the owner")
    fake = ai(good())
    assert seo.retry_failed_seo(str(folder)) == {"recovered": 0, "total": 0}
    assert fake.prompts == [] and (folder / "clip1_thumb.jpg").exists()


def test_a_locked_clip_is_left_whole_and_does_not_stop_the_others(ai, template_clip):
    folder = template_clip.parent
    before = (folder / "clip1_metadata.json").read_bytes()
    (folder / "clip2_metadata.json").write_bytes(before)
    (folder / "clip1_delivery.lock").write_text(str(os.getpid()))
    ai(good(), good())
    assert seo.retry_failed_seo(str(folder)) == {"recovered": 1, "total": 2}
    assert (folder / "clip1_metadata.json").read_bytes() == before and (folder / "clip1_thumb.jpg").exists()
