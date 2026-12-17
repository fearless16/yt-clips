r"""Edit-plan eval: run a planner over the golden set and score it (no rendering).

    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner rules
    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner llm            # local model, 3 samples, ~15 min
    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner llm --provider deepseek --model deepseek-v4-flash
    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner llm --only bumrah-hammered,kohli-wicket

    .venv\Scripts\python.exe tools/eval_edit_plan.py --planner llm --replay output/evals/edit_plan/<run>    # seconds

Writes output/evals/edit_plan/<time>-<planner>/report.json and report.md. The report keeps the model's raw
answers: after a change in the CODE rules, --replay scores the same answers again without the model.
A changed prompt needs a live run. --baseline <run> scores an older run by today's rules and says
whether the difference is bigger than the noise.

Compare recall and precision, not only `score` (recall + precision - penalties): fewer picks alone can raise it.
Read the `bad` and `wrong` rows first, they say what to fix in edit_plan.SYSTEM or the skill.
A run where the model failed and the cue rules answered is INVALID (exit code 1).
"""

import argparse
import hashlib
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
from automation.centre_export import PANELS  # noqa: E402

CASES = ROOT / "evals/edit_plan/cases.json"


class Recorder:
    """Passes calls to the real client and keeps its raw answers for --replay."""

    def __init__(self, ai):
        self._ai, self._provider, self._model, self.answers = ai, ai._provider, ai._model, []

    def generate_json(self, *args, **kwargs):
        self.answers.append(self._ai.generate_json(*args, **kwargs))
        return self.answers[-1]


class Replay:
    """Gives back the recorded answers of an earlier run; never calls a model."""
    _provider = "replay"

    def __init__(self, report):
        self._model, self.recorded, self.answers = report["label"], report["cases"], []

    def load(self, case_id, sample, prompt_sha):
        old = next((r for r in self.recorded if r["id"] == case_id and r.get("sample", 0) == sample), {})
        if not old.get("answers"):
            raise SystemExit(f"{case_id}, sample {sample + 1}: this run has no recorded answer, make a live run")
        if old["prompt_sha"] != prompt_sha:
            raise SystemExit(f"{case_id}: the prompt changed since that run, make a live run")
        self.answers = list(old["answers"])
        self._left = iter(self.answers)

    def generate_json(self, *args, **kwargs):
        return next(self._left)


def stock_for(case, photos):
    return add_cards(photos, case["words"], band=PANELS["page"])[0]  # as post_edit does


def run(cases, planner, ai=None, thinking=True, sample=0, temperature=None):
    photos, results = fx.load_stock_index(), []
    for case in cases:
        started, evidence = time.monotonic(), {}
        stock = stock_for(case, photos)
        seed = f"{case['id']}#{sample}" if sample else case["id"]
        prompt = ep.SYSTEM + ep.build_prompt(case["words"], case["duration"], stock)
        prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        if isinstance(ai, Replay):
            ai.load(case["id"], sample, prompt_sha)
        elif ai:
            ai.answers = []
        if planner == "llm":
            events, evidence = ep.plan_with_llm(case["words"], case["duration"], stock,
                                                ai=ai, thinking=thinking, seed=seed,
                                                temperature=temperature)
        else:
            events = fx.plan_events(case["words"], case["duration"], stock, seed=seed)
        # post_edit also moves photos off shot changes; the cases hold no cuts, so that step is not tested here.
        events, _ = fx.ensure_news(events, case["words"], case["duration"], stock, seed=seed)
        result = ev.score_case(case, events, stock)
        result.update(seconds=round(time.monotonic() - started, 1),
                      planner=evidence.get("planner", "cue rules"),
                      error=evidence.get("error"), dropped=evidence.get("rejected", []),
                      why=evidence.get("why", []), sample=sample, prompt_sha=prompt_sha,
                      answers=ai.answers if ai else [])
        results.append(result)
        print(f"{case['id']:<22} hit {result['hit']}/{result['moments']}  good {result['good']} "
              f"wrong {result['wrong']} bad {result['bad']} extra {result['extra']}  "
              f"{result['seconds']}s{'  ERROR ' + result['error'] if result['error'] else ''}", flush=True)
    return results


def compare(summary, cases, folder):
    """Score the older run in `folder` by today's rules, on the same cases, and say what the difference is worth."""
    by_id, photos = {c["id"]: c for c in cases}, fx.load_stock_index()
    old = json.loads((Path(folder) / "report.json").read_text(encoding="utf-8"))["cases"]
    scored = [{**ev.score_case(by_id[r["id"]], [ev.event_from_row(row) for row in r["rows"]],
                               stock_for(by_id[r["id"]], photos)), "error": r.get("error")}
              for r in old if r["id"] in by_id]
    before = ev.summarize(scored)
    gap = round(summary["score"] - before["score"], 3)
    verdict = "INVALID, the model failed in one of the runs" if summary["fell_back"] or before["fell_back"] else (
        "within noise, no proof of a change" if abs(gap) < ev.NOISE else "better" if gap > 0 else "worse")
    return {"run": str(folder), "gap": gap, "verdict": verdict,
            **{k: before[k] for k in ("score", "recall", "precision", "moments", "events")}}


def markdown(summary, results, label):
    lines = [f"# Edit-plan eval: {label}", "",
             f"score **{summary['score']}** · recall {summary['recall']} · precision {summary['precision']} · "
             f"bad {summary['bad']} · over cap {summary['over_cap']} · moments {summary['moments']} · "
             f"events {summary['events']} · blocked by code rules {summary['blocked']} · "
             f"samples {summary['samples']}", "",
             *([f"**INVALID: the model failed on {summary['fell_back']} answers, the cue rules stood in.**", ""]
               if summary["fell_back"] else []),
             *([f"Baseline: {json.dumps(summary['baseline'], ensure_ascii=False)}", ""]
               if summary.get("baseline") else []),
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
    parser.add_argument("--temperature", type=float, default=None,
                        help="LLM only; production sends none = Qwen4 model card (utils/ai_client.QWEN4_SAMPLING)")
    parser.add_argument("--samples", type=int, default=3,
                        help="LLM only: answers per case, each with its own seed (the same seed repeats itself)")
    parser.add_argument("--replay", help="folder of an earlier LLM run: score its recorded answers, no model call")
    parser.add_argument("--baseline", help="folder of an earlier run to compare with")
    parser.add_argument("--out", default=str(ROOT / "output/evals/edit_plan"))
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    ai, label = None, args.planner
    if args.replay:
        ai = Replay(json.loads((Path(args.replay) / "report.json").read_text(encoding="utf-8")))
        args.planner, label = "llm", f"replay of {ai._model}"
        args.samples = max(r.get("sample", 0) for r in ai.recorded) + 1
    elif args.planner == "llm":
        from utils.ai_client import AIClient
        ai = AIClient()
        if args.provider:
            ai._provider = args.provider
        if args.model:
            ai._model = args.model
        label = f"llm {ai._provider}/{ai._model}{' no-thinking' if args.no_thinking else ''} t={'card' if args.temperature is None else f'{args.temperature:g}'}"
        ai = Recorder(ai)
    results, scores = [], []
    for sample in range(max(1, args.samples) if args.planner == "llm" else 1):
        part = run(cases, args.planner, ai=ai, thinking=not args.no_thinking, sample=sample,
                   temperature=args.temperature)
        results += part
        scores.append(ev.summarize(part)["score"])
        print(f"sample {sample + 1}: score {scores[-1]}", flush=True)
    summary = {**ev.summarize(results), "samples": scores}
    if args.baseline:
        summary["baseline"] = compare(summary, cases, args.baseline)
    out = Path(args.out) / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.planner}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"label": label, "summary": summary, "cases": results},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "report.md").write_text(markdown(summary, results, label), encoding="utf-8")
    print(json.dumps({"label": label, **summary, "report": str(out / "report.md")}, ensure_ascii=False))
    if summary["fell_back"]:
        print(f"INVALID: the model failed on {summary['fell_back']} answers, the cue rules stood in.")
    return 1 if summary["fell_back"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
