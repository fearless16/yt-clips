---
name: shorts-auto-edit
description: How the yt-clips Shorts get their edit — emoji reactions, cricket stock cutaways, sound effects and the captions — and how a LOCAL model (Qwen4-35B-A3B) plans, previews, checks and improves that edit without a full pipeline run, including when and how to drive Premiere Pro through the installed premiere-pro MCP. Use when choosing effect moments, changing the look of effects, previewing an edited Short, or doing any Premiere Pro work. Load local-model-operating-manual first.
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
| Render (emoji, photo moves, dissolves, SFX) | ffmpeg, deterministic | `effects_layer.build_command` / `render` |
| Cut long pauses (measured silence only), then plan + effects, one QC-checked encode | code, in the pipeline | `automation/post_edit.finish_clip` ← `centre_export.render_centre_clip` (default) or `gameplay_export.render_gameplay_clip` (`export.finish`) |
| Long-form 12–14 min edit per stream (best parts, chapters, pauses cut) | **you** pick cue ranges; code checks + renders | `automation/longform/` (pipeline stage 9, `longform:` config) |
| Optional Premiere finish | fixed recipe via MCP | `references/premiere-mcp.md` |

You make *taste* decisions in JSON. You never write ffmpeg filter graphs or Premiere scripts at
run time, and you never place effects by timestamp — you cite word ids. Code owns timing.

## 2. The look (house style — keep it)

- Canvas 1080×1920. **Default layout (owner decision 2026-12-09): `cricket-centre-16x9-v1`**
  (`automation/centre_export.py`): the whole stream frame, 16:9, centred at y 656–1264 on a
  blurred copy of itself, tinted by the caption palette; captions under it. **No gameplay footage** (flag risk). The old stadium
  layout (`automation/stadium_layout.py`: host panel top, gameplay panel bottom) stays selectable
  via `export.composition: cricket-gameplay-stadium-v1`. Effects stay inside the layout's
  panels (`effects_layer.build_command(panels=…)`; stadium inset 10 px, centre 0).
- **Captions (centre layout, owner's pick 2026-12-12):** `marker-royal-v1` (`automation/marker_caption.py`):
  one line of Anton capitals, up to 5 words / 24 letters; a blue marker sits behind the spoken word
  and slides to the next one (real ASR word times). No tilt, no bounce, no keyword colours. A phrase
  never starts with a leaning word (hai, ka, to…). Palettes `royal`, `ballred`, `floodlight`; the same
  palette tints the canvas above and below the frame. The owner rejected the old yellow/green pop
  look (`centre-pop-v1`) as cheap, and dislikes pink. Effects must not cover the caption band (y 1280–1504).
- **Reaction (event kind `meme`):** one emoji, ~120 px with a white edge, whole, centred on the lower
  edge of the stream frame, above the captions; pops in, fades; a soft pop sound. No words, no shake,
  no punch zoom, no boom (owner, 2026-12-12: "too big, right aligned, cut from top"). 1.4 s. Max 2 per Short.
- **Nothing fights a cut:** an effect never starts just after a shot change (`effects_layer.clear_of_cuts`
  moves it, recorded as `moved_for_cuts`).
- **Stock cutaway:** photo over the gameplay panel (stadium) or over the whole frame (centre), slow push, pull or drift
  (`camera_move`), one colour grade for all photos (`GRADE`), 0.2 s dissolve in and out (never a flash), whoosh, "REPRESENTATIVE IMAGE" label always on. 3 s. Max 2 per Short,
  newspaper included (`MAX_STOCK`); under 3 s of room = no cutaway (`MIN_CUTAWAY`). Few, but long enough to take in: the owner rejected a scene "polluted" with it (2026-12-12).
  The normal centre layout stays; the owner rejected the three redesigns (A, B, C).
- Progress bar: stadium layout only.
- Timing grammar: first 1 s clean (the hook is the streamer's face and words); last 2 s clean
  (the payoff belongs to the speaker); ≥ 2.5–3 s between effects; one effect at a time;
  the effect lands **on** the trigger word, never before it.
- SFX at 0.55 under the voice; the voice must always win. Keep `TRUE_PEAK_LIMITER` (4x oversampled;
  QC ceiling −1 dBTP): the older plain limiter at −2 dBFS let peaks reach −0.08 dBTP and QC threw the edit away.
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

**News headlines** (`news_*` tags, `automation/broll/newspaper.py`): an own-drawn newspaper cutting, offered only in a
clip whose words speak that news (`newspaper.spoken`); doubt words ("agar", "shayad") near the cue refuse it. A card
never shows a score, date, crest or face. New topic = one `Topic` entry, then look at the drawn card.
- In a layout that names a caption strip (`PANELS["page"]`) the card is a full-screen page (`templates/page.html`) with
  that strip torn open; a layout that moves the captions must move the strip with them. Otherwise it is `news.html`.
- Full 9:16 page, 1 per Short, 3.5 s (owner: "3-4 second screen pe dikhe"), only on the spoken cue (`MAX_NEWS`, `NEWS_SECONDS`). When the plan has none but the words
  speak one, `ensure_news` adds it (after the first 3 s if it can; never instead of a reaction; evidence `news_added`).
  A cue pattern must therefore be safe on its own: "dher ho gayi", not "dher".

**Caption spelling:** `automation/caption_words.py` fixes what the model keeps getting wrong (KL, Jansen, "sau ki seedhi
baat"). A new mistake = one table line and one test. Word times never change.

The answer schema only allows word ids, styles and tags that exist. Code sends a broken pick back once with
the reason (`evidence["retry"]`). No photo of any kind may land on a player's name itself.

## 3b. Measure before you change the prompt (eval harness)

`evals/edit_plan/cases.json` = 14 real Shorts with labelled moments (where a good editor
reacts, which picks fit) and avoid ranges (named players for stock; off-topic clips).
Labels are drafts from transcripts — the owner may correct them.

```bash
.venv/Scripts/python.exe tools/eval_edit_plan.py --planner rules   # baseline, instant
.venv/Scripts/python.exe tools/eval_edit_plan.py --planner llm     # local model, 3 samples, ~16 min
.venv/Scripts/python.exe tools/eval_edit_plan.py --replay <run folder>   # rules changed, prompt not: seconds, no model
```
Read `output/evals/edit_plan/<run>/report.md`: `bad` and `wrong` rows first. A prompt or
rule change ships only if `score` goes up by more than 0.3 against `--baseline <old run>` and `bad` does not.
An INVALID run (the model failed, the cue rules answered) is no result. Never tune the labels to
the model. Bar on 2026-12-12: rules 0.12, local LLM about 0.87, the
mean of three runs of 3 samples (1.00, 1.02, 0.59; bad 0, 0, 1). Even a pooled run moves: the same prompt gave 1.02 and 0.83 on 2026-12-13.
Repeating a run reuses its seed and proves nothing, so `--samples` (default 3) changes the seed;
compare only pooled scores, old prompt and new prompt on the same samples.

**Already tried, no gain (2026-12-12):** a longer prompt, an answer schema, a retry with the reasons. Do not try them again
on these 14 cases: the spread of one unchanged prompt (0.59 to 1.02) is larger than any gain they could show. What would help
first is more labelled cases, or the owner correcting the labels. A hard rule (cap, forbidden tag, timing) belongs in code,
where it always holds, not in the prompt.

## 3c. Pauses (trimming)

`clean_cuts.plan`: every silence longer than 0.45 s (threshold 18 dB under the
clip's own speech level) shrinks to a 0.16–0.45 s breath (at the very start the limit is 0.3 s). Inside the pause the cut lands on the two
frames that look most alike; when none match, the shot changes size at the cut (`shots`, one face centre per shot,
`export.finish.hide_jumps`) and a cut that saves under 0.5 s is not made. Whole frames only; the
source→output timeline is recomposed (`_edit.json`, `_finish.json`). Loud gaps (crowd,
laughs, missed speech) are never cut. ASR word times are not trusted for pauses.

`clean_cuts.check` re-reads the finished file (edges, joins, whether a shot change really changed the shot, jumps nobody planned) into
`_finish.json` → `cut_check`; a problem shows in the owner's review as "Cut: …" and never holds a clip.
Look at it: `.venv/Scripts/python.exe tools/cut_report.py <clip or folder> --out <folder>` draws the start, the
frames around every join, the effects and the end of each clip on one sheet.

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
Wikimedia images (licence not recorded); stock with the `pro_player` tag; a `PERSON_TAGS` photo (`edit_plan.py`) on a line that names a player; new hold gates (A1).

## 5. Changing the look (code work)

- Styles and stock tags: `MEME_STYLES`, `STOCK_TAGS` in `automation/edit_plan.py`; a new tag
  needs images tagged in `assets/stock/cricket_stock_index.json` (`tools/build_stock_index.py`
  adds new files disabled; tag them only after looking at each picture).
- Animation, sizes, SFX, label: `automation/effects_layer.py` (`render_sticker`,
  `build_command`, `synth_sfx`, `representative_label`). A new effect kind is one entry in
  `effects_layer.EFFECTS` (place + draw) and one in `edit_plan.CHOICES` (check the LLM's pick).
- ≤ 80 changed lines per step, then: `pytest tests/automation/test_effects_layer.py
  tests/automation/test_edit_plan.py -q`, one 8–10 s preview, frames checked, then the full
  suite + dry run before any commit (root `AGENTS.md`).

## 6. Premiere Pro

Read `references/premiere-mcp.md` before any Premiere call. Short version: the MCP is
installed and works only while Premiere is open with the bridge panel running. Use the fixed
recipes there, one mutation at a time with readback. Shorts ship from ffmpeg; Premiere is for
polish ffmpeg cannot do (Lumetri looks, Essential Sound, MOGRT titles) and long-form.
