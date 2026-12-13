"""Variant ranker contract (docs/research/2026-12-12-architecture-spec.md, section iii).

The first 8 tests are the spec's acceptance tests; the rest guard inputs and the import cost.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from automation.ranker import RankerInputError, canonical_json, rank_variants
from automation.ranker.fixtures import synth_cover
from automation.ranker.metrics_text import hook_metrics

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "tools" / "rank_variants.py"
PY = sys.executable

COVER = {"face_sharpness": 2.2, "upscale": 1.0, "title_contrast": 6.0, "ocr_similarity": 0.9,
         "safe_area_violation_px": 0, "text_area_ratio": 0.10, "word_count": 2}
HOOK = {"first_word_latency_s": 0.3, "words_in_first_2s": 4, "hook_token_hits": 1,
        "ends_on_word_edge": True, "duration_fit": 1.0}


def cover(vid, hard=None, **over):
    return {"variant_id": vid, "metrics": {**COVER, **over}, "hard": hard or {}}


def run_cli(*args, cwd=None):
    return subprocess.run([PY, str(CLI), *map(str, args)], capture_output=True, text=True,
                          cwd=cwd, timeout=300)


# ── 1-4: ranking contract ────────────────────────────────────────────────────

def test_rank_is_deterministic():
    variants = [cover("v02", face_sharpness=2.5), cover("v01"), cover("v03", face_sharpness=2.5)]
    first = canonical_json(rank_variants(copy.deepcopy(variants), kind="cover"))
    second = canonical_json(rank_variants(copy.deepcopy(variants), kind="cover"))
    assert first == second
    assert json.loads(first)["order"] == ["v02", "v03", "v01"]  # tie v02/v03 broken by id
    assert "1e-" not in first and first.endswith("\n")


def test_tie_break_by_variant_id():
    result = rank_variants([cover("v03"), cover("v01"), cover("v02")], kind="cover")
    assert result["order"] == ["v01", "v02", "v03"]
    assert len(set(result["scores"].values())) == 1
    hooks = rank_variants([{"variant_id": i, "metrics": dict(HOOK)} for i in ("b", "a")], kind="hook")
    assert hooks["order"] == ["a", "b"]


def test_hard_flag_demotes_not_deletes():
    best_but_flagged = cover("v01", {"chat_free": False, "host_match": True},
                             face_sharpness=3.0, ocr_similarity=1.0, title_contrast=20.0)
    worst_but_clean = cover("v02", {"chat_free": True}, face_sharpness=1.0, upscale=1.6,
                            title_contrast=1.0, ocr_similarity=0.0, text_area_ratio=0.001, word_count=9,
                            safe_area_violation_px=200)
    result = rank_variants([best_but_flagged, worst_but_clean], kind="cover")
    assert result["order"] == ["v02", "v01"]            # demoted, not removed
    assert set(result["scores"]) == {"v01", "v02"}
    assert result["demoted"] == {"v01": ["chat_free"]}
    assert result["raw_scores"]["v01"] > result["raw_scores"]["v02"]
    # null = unknown: no penalty
    unknown = rank_variants([cover("v01", {"host_match": None}), cover("v02", {"host_match": False})], kind="cover")
    assert unknown["order"] == ["v01", "v02"]


def test_missing_metric_raises():
    bad = cover("v01")
    del bad["metrics"]["ocr_similarity"]
    with pytest.raises(RankerInputError) as err:
        rank_variants([bad, cover("v02")], kind="cover")
    assert err.value.field == "variants[v01].metrics.ocr_similarity"
    assert "ocr_similarity" in str(err.value)
    none_metric = cover("v01", face_sharpness=None)
    with pytest.raises(RankerInputError, match="face_sharpness"):
        rank_variants([none_metric], kind="cover")
    nan_metric = cover("v01", upscale=float("nan"))
    with pytest.raises(RankerInputError, match="upscale"):
        rank_variants([nan_metric], kind="cover")


# ── 5-6: image metrics ───────────────────────────────────────────────────────

SPEC = {"title": "WICKET", "face": {"box": [240, 300, 600, 700]}, "title_box": [140, 1250, 800, 220],
        "safe_area": [40, 0, 1040, 1580], "fg": [255, 255, 255], "title_bg": [30, 20, 20]}


def test_image_metrics_stable(tmp_path):
    from automation.ranker.metrics_image import image_metrics
    kwargs = synth_cover(SPEC, tmp_path / "a.png")
    first = image_metrics(**kwargs, ocr_fn=lambda rgb: "WICKET")
    second = image_metrics(**synth_cover(SPEC, tmp_path / "b.png"), ocr_fn=lambda rgb: "WICKET")
    assert first == second
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
    assert first["ocr_similarity"] == 1.0 and first["safe_area_violation_px"] == 0
    assert first["word_count"] == 1 and first["sharpness_region"] == "face"
    assert first["title_contrast"] > 10


@pytest.mark.slow
def test_ocr_similarity_detects_illegible_title(tmp_path):
    pytest.importorskip("easyocr")
    from automation.ranker.metrics_image import image_metrics
    legible = image_metrics(**synth_cover(SPEC, tmp_path / "legible.png"))
    faint = {**SPEC, "fg": [108, 108, 108], "title_bg": [105, 105, 105], "title_noise": 12}
    illegible = image_metrics(**synth_cover(faint, tmp_path / "faint.png"))
    assert legible["ocr_similarity"] >= 0.8
    assert illegible["ocr_similarity"] < legible["ocr_similarity"] - 0.3
    assert illegible["title_contrast"] < 2.0 < legible["title_contrast"]


def test_image_metrics_input_errors(tmp_path):
    from automation.ranker.metrics_image import image_metrics
    kwargs = synth_cover(SPEC, tmp_path / "a.png")
    with pytest.raises(RankerInputError, match="title_box"):
        image_metrics(**{**kwargs, "title_box": None}, ocr_fn=lambda rgb: "x")
    with pytest.raises(RankerInputError, match="upscale"):
        image_metrics(**{**kwargs, "upscale": None}, ocr_fn=lambda rgb: "x")
    with pytest.raises(RankerInputError, match="png"):
        image_metrics(**{**kwargs, "png": tmp_path / "missing.png"}, ocr_fn=lambda rgb: "x")
    with pytest.raises(RankerInputError, match="ocr_similarity"):
        def boom(rgb):
            raise RuntimeError("engine down")
        image_metrics(**kwargs, ocr_fn=boom)
    off = image_metrics(**{**kwargs, "title_box": [20, 1500, 1040, 220]}, ocr_fn=lambda rgb: "WICKET")
    assert off["safe_area_violation_px"] == 20 + 20 + 140


# ── hook metrics ─────────────────────────────────────────────────────────────

def _words(*triples):
    return [{"text": t, "start": s, "end": e} for t, s, e in triples]


def test_hook_metrics_values():
    words = _words(("wicket", 0.3, 0.7), ("gaya", 0.8, 1.1), ("yaar", 1.2, 1.5), ("kya", 2.5, 2.7),
                   ("hua", 17.0, 17.9))
    m = hook_metrics(words, 18.0, min_duration=10, max_duration=38)
    assert m["first_word_latency_s"] == 0.3
    assert m["words_in_first_2s"] == 3
    assert m["hook_token_hits"] >= 2          # meme:wicket and stock:wicket
    assert m["ends_on_word_edge"] is True and m["duration_fit"] == 1.0
    straddle = hook_metrics(_words(("a", 0.1, 0.2), ("b", 17.0, 18.4)), 18.0, min_duration=10, max_duration=38)
    assert straddle["ends_on_word_edge"] is False
    long_tail = hook_metrics(_words(("a", 0.1, 0.2), ("b", 5.0, 6.0)), 18.0, min_duration=10, max_duration=38)
    assert long_tail["ends_on_word_edge"] is False
    assert hook_metrics(words, 4.0, min_duration=10, max_duration=38)["duration_fit"] == pytest.approx(0.4)
    assert hook_metrics(words, 57.0, min_duration=10, max_duration=38)["duration_fit"] == pytest.approx(0.5)


def test_hook_metrics_reads_config_bounds_and_rejects_bad_words():
    m = hook_metrics(_words(("a", 0.1, 0.4)), 20.0)   # bounds come from config.yaml clip_selection
    assert m["duration_fit"] == 1.0
    for bad in ([], [{"text": "a", "start": "x", "end": 1}], [{"text": "a", "start": 2, "end": 1}]):
        with pytest.raises(RankerInputError):
            hook_metrics(bad, 18.0, min_duration=10, max_duration=38)
    with pytest.raises(RankerInputError, match="duration"):
        hook_metrics(_words(("a", 0, 1)), 0, min_duration=10, max_duration=38)


# ── input validation ─────────────────────────────────────────────────────────

def test_rank_input_validation():
    with pytest.raises(RankerInputError, match="kind"):
        rank_variants([cover("v01")], kind="video")
    with pytest.raises(RankerInputError, match="variants"):
        rank_variants([], kind="cover")
    with pytest.raises(RankerInputError, match="duplicate"):
        rank_variants([cover("v01"), cover("v01")], kind="cover")
    with pytest.raises(RankerInputError, match="unknown hard flag"):
        rank_variants([cover("v01", {"complete_thought": False})], kind="cover")
    with pytest.raises(RankerInputError, match="weights_version"):
        rank_variants([cover("v01")], kind="cover", weights_version="w9")
    with pytest.raises(RankerInputError, match="variant_id"):
        rank_variants([{"metrics": COVER}], kind="cover")


def test_every_weight_is_labelled_and_sums_to_one():
    doc = json.loads((ROOT / "automation/ranker/weights.json").read_text(encoding="utf-8"))
    for kind in ("cover", "hook"):
        metrics = doc["versions"]["w1"][kind]["metrics"]
        assert abs(sum(m["weight"] for m in metrics.values()) - 1.0) < 1e-9
        for name, spec in metrics.items():
            assert spec["basis"] in {"OPINION", "ANECDOTAL", "EVIDENCE"}, name
            assert spec["note"], name
    assert "UNCALIBRATED" in doc["versions"]["w1"]["status"]


# ── 7: no persistence ────────────────────────────────────────────────────────

def test_no_db_written(tmp_path):
    src = tmp_path / "variants.json"
    src.write_text(json.dumps({"kind": "cover", "variants": [cover("v01"), cover("v02", face_sharpness=2.6)]}),
                   encoding="utf-8")
    out = tmp_path / "ranking.json"
    before = {p.name for p in tmp_path.iterdir()}
    done = run_cli(src, "--out", out, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert {p.name for p in tmp_path.iterdir()} == before | {"ranking.json"}
    assert json.loads(out.read_text(encoding="utf-8"))["order"] == ["v02", "v01"]
    # stdout mode writes nothing at all
    done = run_cli(src, cwd=tmp_path)
    assert done.returncode == 0 and json.loads(done.stdout)["method"] == "ranker-v1"
    assert {p.name for p in tmp_path.iterdir()} == before | {"ranking.json"}
    # and the package cannot open a database
    for path in (ROOT / "automation/ranker").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "sqlite3" not in text and ".db" not in text, path.name
    assert not list((ROOT / "automation/ranker").glob("*.db")) and not list((ROOT / "automation/ranker").glob("*.sqlite"))


def test_cli_reports_input_error_with_field_and_exit_2(tmp_path):
    src = tmp_path / "bad.json"
    bad = cover("v01")
    del bad["metrics"]["upscale"]
    src.write_text(json.dumps({"kind": "cover", "variants": [bad]}), encoding="utf-8")
    done = run_cli(src, cwd=tmp_path)
    assert done.returncode == 2 and "variants[v01].metrics.upscale" in done.stderr


# ── 8: eval cases ────────────────────────────────────────────────────────────

@pytest.mark.slow
def test_eval_cases_agreement(tmp_path):
    cases = json.loads((ROOT / "evals/ranker/cases.json").read_text(encoding="utf-8"))
    assert len(cases["cases"]) >= 12
    assert all(c["label_basis"] and c["labelled_by"] and c["winner"] for c in cases["cases"])
    done = run_cli("--eval")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "agreement" in done.stdout and "baseline" in done.stdout
    # a baseline above the achievable agreement must fail (offline cases only: no PNG/OCR needed)
    cases["cases"] = [c for c in cases["cases"] if not any("synth" in v for v in c["variants"])]
    cases["baseline"]["agreement"] = 1.01
    raised = tmp_path / "raised.json"
    raised.write_text(json.dumps(cases), encoding="utf-8")
    done = run_cli("--eval", "--cases", raised)
    assert done.returncode == 1 and "FAIL" in done.stdout
    assert "agreement" in done.stdout


# ── cheap import (dry run stays fast) ────────────────────────────────────────

def test_import_pulls_no_heavy_modules():
    code = ("import sys; import automation.ranker, automation.ranker.metrics_image, "
            "automation.ranker.metrics_text, automation.ranker.rank; "
            "bad = [m for m in ('cv2', 'easyocr', 'torch', 'numpy', 'automation.effects_layer') if m in sys.modules]; "
            "assert not bad, bad")
    done = subprocess.run([PY, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert done.returncode == 0, done.stderr
