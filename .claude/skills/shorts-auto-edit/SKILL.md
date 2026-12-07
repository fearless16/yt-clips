---
name: shorts-auto-edit
description: How the yt-clips Shorts get their edit — meme reaction stickers, cricket stock cutaways, punch zooms, sound effects and the progress bar — and how a LOCAL model (Qwen4-35B-A3B) plans, previews, checks and improves that edit without a full pipeline run, including when and how to drive Premiere Pro through the installed premiere-pro MCP. Use when choosing effect moments, changing the look of effects, previewing an edited Short, or doing any Premiere Pro work. Load local-model-operating-manual first.
---

# Shorts auto-edit (effects, stock, memes, Premiere)

Goal: every Short looks edited by a person who loves cricket — the viewer *feels* what the
streamer just said — with no human finishing step. Moves the north star: avg % viewed and
engaged views. Load `local-model-operating-manual` first; `shorts-automation-guardrails` for
anything in `automation/`.

## 1. How the edit is made (do not change this split)

| Step | Who | Where |
|---|---|---|
| Pick the moments (which word gets a meme / stock photo) | **you, the LLM** | `automation/edit_plan.py` → `plan_with_llm` |
| Check the picks (word exists, style/tag on the menu, images exist, timing) | code | `edit_plan.check_plan` → `effects_layer.schedule` |
| Fallback when your plan fails to parse | code (cue rules), error recorded | `effects_layer.plan_events` |
| Render (sticker, punch zoom, Ken Burns, flash, SFX, progress bar) | ffmpeg, deterministic | `effects_layer.build_command` / `render` |
| Cut long pauses (measured silence only), then plan + effects, one QC-checked encode | code, in the pipeline | `automation/post_edit.finish_clip` ← `gameplay_export.render_gameplay_clip` (`export.finish`) |
| Long-form 12–14 min edit per stream (best parts, chapters, pauses cut) | **you** pick cue ranges; code checks + renders | `automation/longform/` (pipeline stage 9, `longform:` config) |
| Optional Premiere finish | fixed recipe via MCP | `references/premiere-mcp.md` |

You make *taste* decisions in JSON. You never write ffmpeg filter graphs or Premiere scripts at
run time, and you never place effects by timestamp — you cite word ids. Code owns timing.

## 2. The look (house style — keep it)

- Canvas 1080×1920 stadium layout (`automation/stadium_layout.py`): host panel top, gameplay
  panel bottom, captions in the middle band. Effects stay **inside** a panel's inset (10 px).
- **Meme:** emoji + Impact word with black stroke, pops in (ease-out-back 0.18 s), wobbles,
  fades; host panel punch-zooms and shakes; boom + pop SFX. 1.4 s. Max 2 per Short.
- **Stock cutaway:** photo over the gameplay panel, slow zoom 1.00→1.10, white flash in,
  whoosh, "REPRESENTATIVE IMAGE" label always on. 2.2 s. Max 4 per Short.
- Thin yellow progress bar above the legal footer.
- Timing grammar: first 1 s clean (the hook is the streamer's face and words); last 2 s clean
  (the payoff belongs to the speaker); ≥ 2.5–3 s between effects; one effect at a time;
  the effect lands **on** the trigger word, never before it.
- SFX at 0.55 under the voice; the voice must always win. Limiter at −2 dBFS (QC ceiling −1 dBTP).
- **No music, ever.** Only synthesized SFX are added. Never add a track, even "royalty free".

## 3. Choosing moments (your job inside the pipeline)

Answer only the JSON in `edit_plan.SYSTEM`. Good picks:

| Words said | Pick | Why |
|---|---|---|
| "Bumrah ne maar khayi hai" | meme `cooked` on "maar" | a roast — the sticker is the audience laughing |
| "World Cup se pehle" | stock `stadium` on "World" | place talk → a ground photo fits |
| "kya chakka maara" | meme `fire` on "chakka" | big hit |
| "Kohli ka bat dekho" | **nothing** or stock `batting` with care | a generic batter must not pose as Kohli |
| calm tactical explanation | `{"events": []}` | effects on a calm clip feel cheap |

Bad picks: an effect every few seconds; a meme on a neutral word ("to", "hai"); `pain` on a
win; a stock photo on a player's name; inventing word ids; styles/tags not in the menu.
Quote the trigger words in `why` — that is your evidence.

Code also rejects an action photo (batting, big_shot, bowling, fielding, celebration, sad…)
when a player was named in the 5 s before the trigger (`edit_plan.named_player_near`): it
would pose as that player. Place photos (stadium, ground, crowd, india_fans) stay allowed.

## 3b. Measure before you change the prompt (eval harness)

`evals/edit_plan/cases.json` = 14 real Shorts with labelled moments (where a good editor
reacts, which picks fit) and avoid ranges (named players for stock; off-topic clips).
Labels are drafts from transcripts — the owner may correct them.

```bash
.venv/Scripts/python.exe tools/eval_edit_plan.py --planner rules   # baseline, instant
.venv/Scripts/python.exe tools/eval_edit_plan.py --planner llm     # local model, ~5 min
```
Read `output/evals/edit_plan/<run>/report.md`: `bad` and `wrong` rows first. A prompt or
rule change ships only if `score` goes up and `bad` does not. Never tune the labels to
the model. Bar on 2026-12-07: rules 0.12, local LLM 0.92 (bad 0). The model is not
deterministic: when a change scores near the bar, run it twice before deciding.

## 3c. Pauses (trimming)

`post_edit.plan_keeps`: every silence longer than 0.45 s (threshold 18 dB under the
clip's own speech level) shrinks to a 0.24 s breath; cuts land on whole frames; the
source→output timeline is recomposed (`_edit.json`, `_finish.json`). Loud gaps (crowd,
laughs, missed speech) are never cut. ASR word times are not trusted for pauses.

## 4. Preview and check (never a full pipeline run)

A preview re-renders seconds of an existing Short; it is cheap (~3 s per 10 s of video).

```bash
# rules planner (no LLM)
.venv/Scripts/python.exe tools/effects_preview.py shorts/<id>/<batch>/clip1.mp4 --start 0 --seconds 10
# your edit plan (one local LLM call, prints evidence: picks, why, rejected + reason)
.venv/Scripts/python.exe tools/effects_preview.py shorts/<id>/<batch>/clip1.mp4 --start 0 --seconds 10 --planner llm --out output/fx-llm.mp4
# look at a frame 0.4 s after each event start (sticker/photo fully in)
ffmpeg -v error -ss 2.0 -i output/fx-llm.mp4 -frames:v 1 output/frame_2.0.png
```

Before calling an edit good, check each frame and write the answers:
1. Is the sticker/photo fully inside its panel, not over captions or the face's eyes?
2. Does the effect match the words at that moment (read the `why` and the caption)?
3. Is the voice clearly louder than the SFX (listen, or `ffmpeg -af volumedetect`)?
4. Is the first second and the last two seconds clean?
If you cannot view images, write UNVERIFIED for 1 and route to owner review.

Forbidden: running `main.py`/the orchestrator or a full export to "test" an effect; enabling
Wikimedia images (licence not recorded); stock with the `pro_player` tag; new hold gates (A1).

## 5. Changing the look (code work)

- Styles and stock tags: `MEME_STYLES`, `STOCK_TAGS` in `automation/edit_plan.py`; a new tag
  needs images tagged in `assets/stock/cricket_stock_index.json` (`tools/build_stock_index.py`
  adds new files disabled; tag them only after looking at each picture).
- Animation, sizes, SFX, label: `automation/effects_layer.py` (`render_sticker`,
  `build_command`, `synth_sfx`, `representative_label`).
- ≤ 80 changed lines per step, then: `pytest tests/automation/test_effects_layer.py
  tests/automation/test_edit_plan.py -q`, one 8–10 s preview, frames checked, then the full
  suite + dry run before any commit (root `AGENTS.md`).

## 6. Premiere Pro

Read `references/premiere-mcp.md` before any Premiere call. Short version: the MCP is
installed and works only while Premiere is open with the bridge panel running. Use the fixed
recipes there, one mutation at a time with readback. Shorts ship from ffmpeg; Premiere is for
polish ffmpeg cannot do (Lumetri looks, Essential Sound, MOGRT titles) and long-form.
