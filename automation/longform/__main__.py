r"""Make a long-form edit from one downloaded stream.

    .venv\Scripts\python.exe -m automation.longform VG3Egu-Ip5Y                 # plan + render
    .venv\Scripts\python.exe -m automation.longform VG3Egu-Ip5Y --plan-only     # LLM plan only
    .venv\Scripts\python.exe -m automation.longform VG3Egu-Ip5Y --plan longform/VG3Egu-Ip5Y/<edit>/plan.json --segments 2
        (render only the first 2 segments of an existing plan: a cheap check, written to <edit>/first-2/)

Output: longform/<source id>/<edit id>/ plan.json, longform.mp4, chapters.txt, render.json.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def make_longform(source_id, *, minutes=(12, 14), plan_path=None, plan_only=False, segments=None,
                  preset="medium", root=ROOT, source=None, transcript=None, output=None):
    """``output`` is the folder that holds <source id>/<edit id>/ (default <root>/longform)."""
    from automation.longform.plan import plan_longform
    from automation.longform.render import render_plan
    source = Path(source or root / "input" / source_id / "video.mp4")
    transcript = Path(transcript or root / "transcripts" / source_id / "video.json")
    if plan_path:
        plan_path = Path(plan_path)
        out_dir = plan_path.parent
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        plan, evidence = plan_longform(transcript, target_minutes=minutes)
        out_dir = Path(output or root / "longform") / source_id / time.strftime("%Y%m%d_%H%M%S")
        out_dir.mkdir(parents=True, exist_ok=True)
        plan["evidence"] = evidence
        (out_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    if plan_only:
        return {"plan": str(out_dir / "plan.json"), "segments": len(plan["segments"])}
    if segments:
        # Its own folder: a cheap check must never replace the full edit or count as one.
        plan, out_dir = {**plan, "segments": plan["segments"][:segments]}, out_dir / f"first-{segments}"
    return render_plan(source, plan, out_dir, preset=preset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_id")
    parser.add_argument("--minutes", nargs=2, type=int, default=[12, 14])
    parser.add_argument("--plan", help="render an existing plan.json instead of planning")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--segments", type=int, help="render only the first N segments")
    parser.add_argument("--preset", default="medium")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = make_longform(args.source_id, minutes=tuple(args.minutes), plan_path=args.plan,
                           plan_only=args.plan_only, segments=args.segments, preset=args.preset)
    print(json.dumps({k: v for k, v in result.items() if k != "parts"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
