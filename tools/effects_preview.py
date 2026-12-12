r"""Render a few-second effects preview from an existing Short (no pipeline run).

    .venv\Scripts\python.exe tools/effects_preview.py shorts/<id>/<batch>/clip1.mp4 --start 0 --seconds 8
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from automation import effects_layer as fx  # noqa: E402
from automation.broll.newspaper import add_cards  # noqa: E402
from automation.centre_export import PANELS  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clip")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--out")
    parser.add_argument("--planner", choices=["rules", "llm"], default="rules",
                        help="llm = local model edit plan (one call, no pipeline run)")
    args = parser.parse_args()
    clip = Path(args.clip)
    words = fx.words_from_captions(clip.with_name(clip.stem + "_captions.json"))
    duration = words[-1]["end"] if words else args.seconds
    stock, _ = add_cards(fx.load_stock_index(), words, band=PANELS["page"])
    if args.planner == "llm":
        from automation.edit_plan import plan_with_llm
        planned, evidence = plan_with_llm(words, duration, stock, seed=clip.stem)
        print(json.dumps(evidence, ensure_ascii=False, indent=1))
    else:
        planned = fx.plan_events(words, duration, stock)
    planned, _ = fx.ensure_news(planned, words, duration, stock, seed=clip.stem)
    end = args.start + args.seconds
    events = []
    for event in planned:
        if args.start <= event.start and event.start + event.duration <= end:
            event.start = round(event.start - args.start, 3)
            events.append(event)
    out = Path(args.out or clip.with_name(f"{clip.stem}_fx_preview.mp4"))
    with tempfile.TemporaryDirectory(prefix="fx_") as scratch:
        fx.render(clip, out, events, args.seconds, scratch, start=args.start, preset="veryfast", panels=PANELS)
    print(json.dumps({"output": str(out), "events": [
        {k: v for k, v in vars(e).items() if k != "extra"} for e in events]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
