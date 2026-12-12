r"""Edit-plan eval: run a planner over the golden set and score it (no rendering).

    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner rules
    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner llm            # local model, 3 samples, ~15 min
    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner llm --provider deepseek --model deepseek-v4-flash
    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner llm --only bumrah-hammered,kohli-wicket

Writes output/evals/edit_plan/<time>-<planner>/report.json and report.md.
Compare runs by `score` (recall + precision - penalties); read the `bad` and
`wrong` rows first, they say what to fix in edit_plan.SYSTEM or the skill.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from automation import edit_plan as ep  # noqa: E402
from automation import edit_plan_eval as ev  # noqa: E402
from automation import effects_layer as fx  # noqa: E402
from automation.broll.newspaper import add_cards  # noqa: E402

CASES = ROOT / "evals/edit_plan/cases.json"


def run(cases, planner, ai=None, thinking=True, sample=0):
    photos, results = fx.load_stock_index(), []
    for case in cases:
        started, evidence = time.monotonic(), {}
        stock, _ = add_cards(photos, case["words"])  # as post_edit does
        if planner == "llm":
            events, evidence = ep.plan_with_llm(case["words"], case["duration"], stock,
                                                ai=ai, thinking=thinking,
                                                seed=f"{case['id']}#{sample}" if sample else case["id"])
        else:
            events = fx.plan_events(case["words"], case["duration"], stock, seed=case["id"])
        result = ev.score_case(case, events, stock)
        result.update(seconds=round(time.monotonic() - started, 1),
                      planner=evidence.get("planner", "cue rules"),
                      error=evidence.get("error"), dropped=evidence.get("rejected", []),
                      why=evidence.get("why", []))
        results.append(result)
        print(f"{case['id']:<22} hit {result['hit']}/{result['moments']}  good {result['good']} "
              f"wrong {result['wrong']} bad {result['bad']} extra {result['extra']}  "
              f"{result['seconds']}s{'  ERROR ' + result['error'] if result['error'] else ''}", flush=True)
    return results


def markdown(summary, results, label):
    lines = [f"# Edit-plan eval: {label}", "",
             f"score **{summary['score']}** · recall {summary['recall']} · precision {summary['precision']} · "
             f"bad {summary['bad']} · over cap {summary['over_cap']} · moments {summary['moments']} · "
             f"events {summary['events']}", "",
             "| case | hit | good | wrong | bad | extra | s |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['hit']}/{r['moments']} | {r['good']} | {r['wrong']} | {r['bad']} | "
              f"{r['extra']} | {r['seconds']} |" for r in results]
    for r in results:
        lines += ["", f"## {r['id']}" + (f" — planner fell back: {r['error']}" if r["error"] else "")]
        lines += [f"- {row['start']:.1f}s {row['kind']} {row['pick']} → **{row['verdict']}** "
                  f"“{row['cue']}” {row.get('note', '')}" for row in r["rows"]] or ["- (no effects)"]
        lines += [f"- dropped: {d.get('reason')} ({d.get('cue') or d.get('item')})" for d in r["dropped"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", choices=["rules", "llm"], default="rules")
    parser.add_argument("--provider", help="override ai.provider for this run (e.g. deepseek)")
    parser.add_argument("--model", help="override ai.model for this run")
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--samples", type=int, default=3,
                        help="LLM only: answers per case, each with its own seed (the same seed repeats itself)")
    parser.add_argument("--out", default=str(ROOT / "output/evals/edit_plan"))
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    ai, label = None, args.planner
    if args.planner == "llm":
        from utils.ai_client import AIClient
        ai = AIClient()
        if args.provider:
            ai._provider = args.provider
        if args.model:
            ai._model = args.model
        label = f"llm {ai._provider}/{ai._model}{' no-thinking' if args.no_thinking else ''}"
    results = []
    for sample in range(max(1, args.samples) if args.planner == "llm" else 1):
        part = run(cases, args.planner, ai=ai, thinking=not args.no_thinking, sample=sample)
        results += part
        print(f"sample {sample + 1}: score {ev.summarize(part)['score']}", flush=True)
    summary = ev.summarize(results)
    out = Path(args.out) / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.planner}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"label": label, "summary": summary, "cases": results},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "report.md").write_text(markdown(summary, results, label), encoding="utf-8")
    print(json.dumps({"label": label, **summary, "report": str(out / "report.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
