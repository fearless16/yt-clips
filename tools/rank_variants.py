r"""Rank cover or hook variants with the deterministic ranker, or run the ranker eval.

    .venv\Scripts\python.exe tools\rank_variants.py variants.json [--out ranking.json] [--weights w1]
    .venv\Scripts\python.exe tools\rank_variants.py --eval [--cases evals/ranker/cases.json]

variants.json: {"kind": "cover|hook", "variants": [{"variant_id": "v01",
                "metrics": {...}, "hard": {"chat_free": true, "host_match": null}}]}

--eval ranks every pair in evals/ranker/cases.json, prints one line per case and the
agreement (cases where the labelled winner ranks first / all cases). It exits 1 when
agreement is below the stored baseline, 2 on an input or environment error. Nothing is
written except --out; there is no database. The autonomous loop must not edit the cases.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from automation.ranker.rank import (  # noqa: E402
    RankerInputError, canonical_json, rank_file, rank_variants)

CASES = ROOT / "evals/ranker/cases.json"
EPS = 1e-9


def _merge(base: dict, override: dict) -> dict:
    return {**base, **override}


def case_variants(case: dict, scratch: Path) -> list[dict]:
    """Turn a case's variants into rank_variants input (measuring words and PNGs when asked)."""
    out = []
    for variant in case["variants"]:
        entry = {"variant_id": variant["variant_id"], "hard": variant.get("hard") or {}}
        if "synth" in variant:  # cover pair measured from a generated PNG
            from automation.ranker.fixtures import synth_cover
            from automation.ranker.metrics_image import image_metrics
            spec = _merge(case.get("synth_base", {}), variant["synth"])
            kwargs = synth_cover(spec, scratch / f"{case['id']}-{variant['variant_id']}.png")
            entry["metrics"] = image_metrics(**kwargs)
        elif "words" in variant:  # hook pair measured from timed words
            from automation.ranker.metrics_text import hook_metrics
            low, high = case["duration_bounds"]
            words = [{"text": t, "start": s, "end": e} for t, s, e in variant["words"]]
            entry["metrics"] = hook_metrics(words, variant["duration"], min_duration=low, max_duration=high)
        else:
            entry["metrics"] = _merge(case.get("base_metrics", {}), variant.get("metrics", {}))
        out.append(entry)
    return out


def run_eval(cases_path: Path, weights_version: str | None = None) -> int:
    doc = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    baseline = doc["baseline"]
    version = weights_version or baseline["weights_version"]
    rows, hits, owner_hits, owner_total = [], 0, 0, 0
    with tempfile.TemporaryDirectory(prefix="rank-eval-") as tmp:
        for case in doc["cases"]:
            result = rank_variants(case_variants(case, Path(tmp)), kind=case["kind"], weights_version=version)
            ok = result["order"][0] == case["winner"]
            hits += ok
            if case.get("labelled_by") == "owner":
                owner_total += 1
                owner_hits += ok
            margin = result["scores"][result["order"][0]] - result["scores"][result["order"][1]] \
                if len(result["order"]) > 1 else 0.0
            rows.append((case["id"], case["kind"], case.get("label_kind", "?"), case["winner"],
                         result["order"][0], ok, margin))
    for cid, kind, label_kind, want, got, ok, margin in rows:
        print(f"{'ok  ' if ok else 'MISS'} {cid:<52} {kind:<5} {label_kind:<13} want {want} got {got} margin {margin:.3f}")
    total = len(rows)
    agreement = hits / total if total else 0.0
    print(f"agreement {agreement:.4f} ({hits}/{total}) weights {version} baseline {baseline['agreement']:.4f}")
    gate = doc.get("first_switch_gate", {})
    if owner_total:
        owner_agree = owner_hits / owner_total
        status = "MET" if owner_agree >= gate.get("min_agreement", 0.7) else "NOT MET"
        print(f"first-switch gate on owner-labelled pairs: {owner_hits}/{owner_total} = {owner_agree:.2f} {status}")
    else:
        print(f"first-switch gate (>= {gate.get('min_agreement', 0.7)} on owner-labelled pairs): "
              "NOT MET (0 owner-labelled cases; every label here is an agent judgement on synthetic pairs)")
    if agreement + EPS < baseline["agreement"]:
        print(f"FAIL: agreement {agreement:.4f} fell below the stored baseline {baseline['agreement']:.4f}")
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", nargs="?", help="variants JSON to rank")
    parser.add_argument("--out", help="write the ranking JSON here (default: stdout)")
    parser.add_argument("--weights", default=None,
                        help="weights version in automation/ranker/weights.json (default: w1, or the eval baseline's)")
    parser.add_argument("--eval", action="store_true", help="run the eval cases and compare with the baseline")
    parser.add_argument("--cases", default=str(CASES), help="eval cases file")
    args = parser.parse_args(argv)
    try:
        if args.eval:
            return run_eval(Path(args.cases), args.weights)
        if not args.input:
            parser.error("give a variants JSON file or --eval")
        text = canonical_json(rank_file(Path(args.input), weights_version=args.weights or "w1"))
    except RankerInputError as exc:
        print(f"RankerInputError: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
