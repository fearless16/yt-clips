"""H0 study (docs/PLAN-2026-12-17.md): do Shorts with all four habit-loop beats keep more viewers?

Read-only. It decides nothing by itself: the owner reads the verdict before any gate (H2) is built.
"""

from __future__ import annotations

from statistics import median
from typing import Any

MIN_PER_GROUP = 20        # plan H0: 20 or more Shorts in each group
GAP_POINTS = 5.0          # plan H0: median average_view_percentage 5 points or more above the rest
DURATION_SPREAD = 0.20    # medians of the two groups differ by more than this: length may explain the gap


def _group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"n": len(rows),
            "median_view_percentage": median(r["average_view_percentage"] for r in rows) if rows else None,
            "median_duration_seconds": median(r["duration_seconds"] for r in rows) if rows else None}


def beats_study(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """`rows` come from `ShortsStore.training_rows()`; a row without `beats_complete` predates the beats."""
    known = [r for r in rows if r.get("features", {}).get("beats_complete") in ("true", "false")]
    done = [r for r in known if r["features"]["beats_complete"] == "true"]
    rest = [r for r in known if r["features"]["beats_complete"] == "false"]
    study = {"complete": _group(done), "rest": _group(rest), "gap_points": None,
             "needed_per_group": MIN_PER_GROUP, "verdict": "not_enough_data"}
    if min(len(done), len(rest)) < MIN_PER_GROUP:
        return study
    study["gap_points"] = round(study["complete"]["median_view_percentage"]
                                - study["rest"]["median_view_percentage"], 2)
    if study["gap_points"] < GAP_POINTS:
        study["verdict"] = "stay_advisory"
        return study
    a, b = study["complete"]["median_duration_seconds"], study["rest"]["median_duration_seconds"]
    study["verdict"] = "check_duration" if abs(a - b) > DURATION_SPREAD * max(a, b, 1) else "go_h2"
    return study
