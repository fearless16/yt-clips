import pytest

from shorts_intelligence.study import beats_study


def _rows(complete, rest, gap=0.0, duration=30, rest_duration=30):
    """`complete` clips with all four beats vs `rest`; the first group retains `gap` points more."""
    def row(i, done, avp, dur):
        return {"video_id": f"{done}{i}", "duration_seconds": dur, "average_view_percentage": avp,
                "features": {"beats_complete": done}}
    return ([row(i, "true", 80.0 + gap, duration) for i in range(complete)]
            + [row(i, "false", 80.0, rest_duration) for i in range(rest)])


def test_clips_without_beats_are_not_part_of_the_study():
    old = {"video_id": "old", "duration_seconds": 30, "average_view_percentage": 99.0, "features": {}}
    study = beats_study([old] + _rows(3, 4))
    assert (study["complete"]["n"], study["rest"]["n"]) == (3, 4) and study["verdict"] == "not_enough_data"


@pytest.mark.parametrize("rows, verdict", [
    (_rows(19, 25, gap=9), "not_enough_data"),                                     # a group under 20
    (_rows(20, 20, gap=5), "go_h2"),                                               # exactly the 5-point line
    (_rows(20, 20, gap=4.9), "stay_advisory"),
    (_rows(25, 25, gap=-8), "stay_advisory"),                                      # beats made it worse
    (_rows(20, 20, gap=9, duration=20, rest_duration=40), "check_duration"),       # longer clips explain the gap
])
def test_h0_verdict(rows, verdict):
    assert beats_study(rows)["verdict"] == verdict


def test_the_study_reports_medians_and_the_gap():
    study = beats_study(_rows(21, 22, gap=6))
    assert study["complete"]["median_view_percentage"] == 86.0 and study["rest"]["median_view_percentage"] == 80.0
    assert study["gap_points"] == 6.0


def test_the_cli_prints_the_study_from_the_store(tmp_path, capsys):
    import json
    from shorts_intelligence.cli import main
    config = tmp_path / "config.yaml"
    config.write_text(f"channel:\n  id: UCtest\nshorts_intelligence:\n  enabled: true\n"
                      f"  db_path: {(tmp_path / 'si.db').as_posix()}\n", encoding="utf-8")
    assert main(["beats-study", "--config", str(config)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "not_enough_data"
