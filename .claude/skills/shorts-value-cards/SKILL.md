---
name: shorts-value-cards
description: Rules for the end-of-Short B-roll value card (stat / quote) in yt-clips — what it may show, where it sits, when it appears, the grounding rule for numbers, and the exact evidence it writes. Use when touching automation/broll, the effects `card` event, or deciding whether a Short needs a card. Load local-model-operating-manual and shorts-auto-edit first.
---

# Shorts value cards (end-of-clip touch-up)

## Owner's brief (decided)
- A light touch-up at the END of a Short only. Our own HTML/CSS; copy nothing. YPP channel: the audio is the
  streamer's live voice; no match audio, no music is ever added by us.
- Default OFF (`export.finish.broll.enabled: false`). A card is decoration: its failure NEVER holds or fails a clip (A1).

## Grounding rule (the point of the module)
Every digit run shown on a card must appear VERBATIM as a token in the clip's own output words. No inference, no
converting number-words to digits, no invented stats. If no number exists, there is no stat card; fall back to a quote of the
payoff line (last complete sentence) or no card at all.

## Placement and timing (Q1 default: overlay)
- Overlay in the top blurred band, y in [96, 600]; the 16:9 frame starts at y=656 and captions sit at 1232-1504, so the card
  covers neither the face nor the captions.
- Visible during the final <= 2.0 s with a 0.15 s alpha fade. Clip duration, edit map and QC expected duration unchanged.
- Silent. Gameplay compositions return no card in v1.

## Anti-patterns seen here
- More B-roll to make a Short "richer": the owner rejected a scene "polluted" with it. One value card per Short, in the last
  2.0 s. Photo and newspaper cutaways are a different effect: at most 2 per Short, 3-3.5 s each, only when the thing is spoken.
- A news or stat card from one loose cue word: a toss win showed "INDIA WINS!". Test a new cue on all saved transcripts and
  read every hit before it ships.
- Letting a failed card take the other effects with it. Render with the card, then without, and record the reason.

## Output requirements (pin-point)
`_finish.json["broll"] = {"status":"rendered|none|dropped","kind":"stat|quote","lines":[...],"numbers":["64"],"source_word_ids":[41],"png_sha256":"...","reason":null|"GroundingError: ..."}`.
`plan_card` is deterministic (same words + seed => identical spec) and calls no LLM in v1.

## Proof commands
```powershell
.venv\Scripts\python.exe -m pytest tests/automation/test_broll_cards.py -q
.venv\Scripts\python.exe tools\eval_edit_plan.py
```
