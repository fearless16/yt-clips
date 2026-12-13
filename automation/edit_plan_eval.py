"""Score an edit plan against hand-labelled moments (the edit-plan eval harness).

A case (evals/edit_plan/cases.json) holds one Short's words plus labels:
  moments: [{"words": [lo, hi], "meme": [styles], "stock": [tags], "note"}]
      where a good editor would react, and which picks fit there;
  avoid:   [{"words": [lo, hi], "kind": "stock"|"meme"|"any", "note"}]
      where an effect is wrong (a stock photo on a player's name, ...);
  max_effects: optional cap for calm or off-topic clips.

Each planned event is matched by time to the words it lands on. Verdicts:
  good   - inside a moment, and the pick is one the label allows
  wrong  - inside a moment, but a pick the label does not allow
  bad    - inside an avoid range
  extra  - in no labelled range (not wrong, but not asked for)
A moment counts only if it can be reached under the timing rules (first 1 s
and last 2 s clean, a stock photo needs MIN_CUTAWAY seconds before the closing
seconds) with the stock tags that have images.
`blocked` counts the moments where the code rules refuse every pick the label
allows. They stay in recall: a stricter rule must not raise the score.
"""

from automation.edit_plan import CHOICES, MEME_STYLES
from automation.effects_layer import MIN_CUTAWAY, Event

HEAD, TAIL = 1.0, 2.0
SLACK = 0.7  # effects_layer.schedule may start an effect up to 0.6 s after its word
NOISE = 0.3  # two 3-sample runs closer than this cannot be told apart (2026-12-13: one prompt gave 1.02, then 0.83)
STYLE_BY_CAPTION = {caption: style for style, (_, caption, _) in MEME_STYLES.items()}


def _span(case, lo, hi):
    words = case["words"]
    return words[lo]["start"] - 0.05, words[hi]["end"] + SLACK


def pick_of(event):
    """('meme', style id) or ('stock', tag) for a planned event."""
    if event.kind == "meme":
        return "meme", STYLE_BY_CAPTION.get(event.text, event.text)
    return "stock", event.tag


def event_from_row(row):
    """The planned event behind a report row, so an old run can be scored again by today's rules."""
    caption = MEME_STYLES[row["pick"]][1] if row["pick"] in MEME_STYLES else row["pick"]
    shown = {"text": caption} if row["kind"] == "meme" else {"tag": row["pick"]}
    return Event(row["kind"], row["start"], 0.0, row["cue"], **shown)


def blocked(case, moment, picks, stock):
    """True when the planner's own code checks refuse every allowed pick on every word of the moment."""
    lo, hi = moment["words"]
    return all(CHOICES[kind]({"style": value, "tag": value}, case["words"], index, stock)[1]
               for kind, value in picks for index in range(lo, hi + 1))


def reachable_picks(case, moment, stock):
    words, (lo, hi) = case["words"], moment["words"]
    first = max(words[lo]["start"], HEAD)
    if words[hi]["start"] + 0.6 < HEAD:  # even the latest word cannot be delayed past the head
        return set()
    picks = set()
    if first <= case["duration"] - TAIL:
        picks |= {("meme", s) for s in moment.get("meme", [])}
    if first <= case["duration"] - TAIL - MIN_CUTAWAY:
        picks |= {("stock", t) for t in moment.get("stock", []) if stock.get(t)}
    return picks


def score_case(case, events, stock):
    moments = [(m, reachable_picks(case, m, stock)) for m in case.get("moments", [])]
    moments = [(m, picks) for m, picks in moments if picks]
    rows, hit = [], set()
    for event in events:
        kind, value = pick_of(event)
        row = {"start": event.start, "kind": kind, "pick": value, "cue": event.cue}
        avoid = next((a for a in case.get("avoid", [])
                      if a.get("kind", "any") in ("any", kind)
                      and _span(case, *a["words"])[0] <= event.start <= _span(case, *a["words"])[1]), None)
        inside = [i for i, (m, _) in enumerate(moments)
                  if _span(case, *m["words"])[0] <= event.start <= _span(case, *m["words"])[1]]
        good = [i for i in inside if (kind, value) in moments[i][1]]
        if avoid:
            row.update(verdict="bad", note=avoid.get("note", ""))
        elif good:
            row.update(verdict="good", note=moments[good[0]][0].get("note", ""))
            hit.add(good[0])
        elif inside:
            row.update(verdict="wrong", note="allowed here: " + ", ".join(
                sorted(f"{k} {v}" for k, v in moments[inside[0]][1])))
        else:
            row["verdict"] = "extra"
        rows.append(row)
    count = {v: sum(r["verdict"] == v for r in rows) for v in ("good", "wrong", "bad", "extra")}
    cap = case.get("max_effects")
    return {"id": case["id"], "moments": len(moments), "hit": len(hit), "events": len(rows),
            "blocked": sum(blocked(case, m, picks, stock) for m, picks in moments), **count, "over_cap": max(0, len(rows) - cap) if cap is not None else 0, "rows": rows}


def summarize(results):
    """Totals over cases. recall = moments hit; precision = good / events."""
    total = {k: sum(r[k] for r in results)
             for k in ("moments", "hit", "events", "good", "wrong", "bad", "extra", "over_cap", "blocked")}
    total["fell_back"] = sum(bool(r.get("error")) for r in results)  # the cue rules answered, not the model
    total["recall"] = round(total["hit"] / total["moments"], 3) if total["moments"] else 0.0
    total["precision"] = round(total["good"] / total["events"], 3) if total["events"] else 0.0
    # One number to compare runs: reward hits and good picks, punish bad picks and clutter.
    total["score"] = round(total["recall"] + total["precision"]
                           - (2 * total["bad"] + total["over_cap"]) / max(len(results), 1), 3)
    return total
