# AGENTS.md — Source of Truth

---

## Start here (a person or an agent, new to this repo)

1. Read this file, then `git status --short`: the owner keeps uncommitted work here. Files you did not change are theirs.
2. Find your job in the table. Load that skill and open only those files. Where everything else lives: `ARCHITECTURE.md`.
3. Look for your idea in `cancer-register.md` (known bugs) and `decisions-that-did-not-pay.md` (tried, gave nothing), both in
   `.claude/skills/shorts-automation-guardrails/references/`. Use `grep`, do not read the register from end to end.
4. Write the goal, the bet and how you will prove it in three lines. Then start.

| Job | Skill | Files | Test while editing |
|---|---|---|---|
| Which clips, where they start and end | `shorts-cut-quality` | `automation/clip_selection/`, `editorial_planner.py`, `speech_alignment.py`, `clean_cuts.py` | `tests/automation/`, `-k "clean_cut or editorial"` |
| Captions, effects, edit plan | `shorts-auto-edit` | `marker_caption.py`, `effects_layer.py`, `edit_plan.py`, `post_edit.py` | `-k "caption or effects or post_edit"` |
| Covers | `thumbnail-design` | `automation/thumbs/`, `automation/ranker/` | `-k thumbs` |
| Long-form edit | `content-quality-playbook` | `automation/longform/` (plan, audio check, render) | `-k longform` |
| Titles, tags | `content-quality-playbook` | `automation/seo/` | `-k seo` |
| Review, schedule, upload | `shorts-publish-path` | `release_review.py`, `upload.py`, `scheduler.py` | `-k "release or upload or schedul"` |
| A prompt or LLM call | `qwen4-structured-output` | `utils/ai_client.py`, `utils/local_llm.py` | the test of the caller |
| Make it faster | guardrails section 9 | the slowest stage of the last real run | the test of that stage |

Every job in `automation/` also needs `shorts-automation-guardrails`.

## Local models and current plan

- LLM stages run on local `qwen4-35b-a3b` via llama-swap (`config.yaml` → `ai`); no cloud fallback.
- Local agents (OpenCode etc.): load skill `local-model-operating-manual` first, then
  `content-quality-playbook` and the `shorts-*` skills in `.claude/skills/`
  (`shorts-auto-edit` for effects, stock, memes and Premiere Pro).
- Plan: `docs/ROADMAP-2026-12.md`. Research evidence: `docs/research/`.
- Shorts layout: `export.composition` (default `cricket-centre-16x9-v1`: stream frame centred, no gameplay;
  the stadium/gameplay layouts stay selectable). Its captions: `export.centre.caption_style`
  (default `marker-royal-v1`, one Anton line with a marker that slides to the spoken word, `automation/marker_caption.py`;
  its palette also tints the canvas. `centre-pop-v1` and `stadium-reference-v1` stay selectable).
- Covers: `thumbnail.engine: thumbs-v1` cuts the host out of a stream frame into one of 5 templates
  (`automation/thumbs/templates/`; load skill `thumbnail-design` before changing one).
- Editing runs inside the pipeline: each Short gets pauses cut + the LLM edit plan
  (`automation/post_edit.py`, `export.finish`), and each stream gets a 12–14 min long-form
  edit (`automation/longform/`, stage 9, `longform:`). Measure edit-plan changes with
  `tools/eval_edit_plan.py` before shipping them. No music is ever added.

---

## Testing (MANDATORY)

**Every code change MUST be validated before commit:**

```bash
# 1. Run unit tests
.venv\Scripts\python.exe -m pytest tests/ -v --ignore=tests/test_face_detect.py

# 2. Run pipeline dry run (stubs all external APIs)
.venv\Scripts\python.exe dry_run.py https://youtu.be/test --skip-download --skip-transcribe
```

If either fails, DO NOT commit. Fix first.

Run these two **once, at the end**. While editing, run the touched test file; after a step, add `-m "not slow"` to the first
command (skips the 43 slow tests). Measured times, and what the LLM eval and a real run cost: `tests/README.md`.

---

## Work rules (all agents)

1. Say the bet before anything slow: what you expect, which result would change your mind, what it costs. No such result = skip it.
2. Cheapest proof first; prove the weakest link before you build on it; stop after two failed tries of one idea.
3. A check never writes to real files (`scheduler_state.json`, `shorts_intelligence.db`, `highlights/`, `transcripts/`).
4. Report what is NOT done or NOT checked first. Tell your own mistakes at once, with the effect and the repair.
5. Looks: 3-5 stills at phone size, the owner picks, then build.
6. GPU rule: when no LLM is answering, its memory is freed (`utils.local_llm.free_gpu()`, Whisper calls it itself) and the GPU
   gets as much work at once as it can hold. Heavy work goes to the GPU, the rest runs side by side on the CPU. A model that is
   answering is never unloaded, and a time measured beside it does not count.
7. For speed, find the hardware that waits, not only the slowest step. Different hardware works side by side; a step that rarely
   changes the result must not hold up the others.
8. Check what the viewer gets. Clean captions do not prove clean sound, and a passed test does not prove a good picture.
9. Stopping a job is done when its child programs are gone too: stopping Python leaves `whisper-cli` and `ffmpeg` running.
10. Commit, push, upload, sync and schedule only when the owner asks, in this session. "Stop" means now, not after this step.
11. Done means: the touched tests pass, the real output was looked at, the docs that quoted old behaviour or numbers are right
    again, and the report says what is still open.

Details: `.claude/skills/shorts-automation-guardrails/SKILL.md` sections 6-10. Ideas that were already tried and gave nothing:
`.claude/skills/shorts-automation-guardrails/references/decisions-that-did-not-pay.md`. Read it before you plan.

Face OS is a separate project, `../face-os`, since 2026-12-13. Do not edit it from here.

---

## Automation Module (`automation/`)

**Full documentation → `automation/AGENTS.md`** (single source of truth).

```bash
.venv\Scripts\python.exe -m pytest tests/test_automation.py -v
```

---

## Shorts Intelligence (`shorts_intelligence/`)

Canonical cricket Shorts outcome learner. It accepts only this channel's exact
Shorts shelf, joins real YouTube Analytics outcomes, and uses calibrated,
recency-aware evidence. Generated metadata is never treated as an outcome.

```bash
.venv\Scripts\python.exe -m pytest tests/shorts_intelligence/ -v
.venv\Scripts\python.exe -m shorts_intelligence sync
.venv\Scripts\python.exe -m shorts_intelligence status
```

`shorts_intelligence.db` is the only persistent learning database. Selection
adjustments are bounded and cannot alter clip boundaries or bypass the
complete-thought gate.
