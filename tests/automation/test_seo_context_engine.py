"""TDD for the cricket-only SEO evidence and research pipeline."""



def _approved_queries():
    return [
        "yuvraj singh coach",
        "yuvraj singh india coach",
        "yuvi coach india",
        "yuvraj singh coaching debate",
        "team india coach discussion",
        "yuvraj singh cricket brain",
        "yuvraj singh mentor india",
        "should yuvraj singh coach india",
    ]


def _long_description(queries=None):
    queries = queries or _approved_queries()
    opening = (
        "Yuvraj Singh aur Team India coaching debate par yeh complete Hinglish "
        "cricket discussion hai. "
    )
    embedded = ". ".join(
        f"Fans searching for {query} will find the exact opinion explained here"
        for query in queries
    )
    return (opening + embedded + ". " + opening * 45).strip()


def test_download_metadata_keeps_source_description_and_context():
    from download import _video_metadata_payload

    payload = _video_metadata_payload({
        "title": "India vs Sri Lanka Test Watch Along",
        "description": "Full Hindi watch-along and post-match discussion.",
        "channel": "Cricket With Prajjwal",
        "upload_date": "20260820",
        "duration": 14400,
        "tags": ["india vs sri lanka", "test cricket"],
    }, "https://youtu.be/example")

    assert payload["title"] == "India vs Sri Lanka Test Watch Along"
    assert payload["description"].startswith("Full Hindi watch-along")
    assert payload["channel"] == "Cricket With Prajjwal"
    assert payload["source_tags"] == ["india vs sri lanka", "test cricket"]


def test_match_research_query_prioritizes_clip_entities_over_live_title():
    from automation.seo.trends import _research_query

    query = _research_query(
        "England vs Pakistan live score and commentary",
        "ENG vs PAK Test watch along",
        "न्यूजीलैंड श्रीलंका सीरीज में कप्तानी पर सवाल",
    )

    assert query.startswith("New Zealand Sri Lanka")
    assert "live score" not in query.casefold()


    # assert "verified" in seo._SYSTEM.lower()
