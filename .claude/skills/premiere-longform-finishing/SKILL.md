---
name: premiere-longform-finishing
description: How to finish a 12-14 min long-form edit in Adobe Premiere Pro through the installed premiere-pro MCP — safety rules, the project-copy workflow, tool packs, what YouTube officially requires (chapters, end screens), and what is NOT known. Use before any Premiere Pro call or when preparing a long-form handoff. Load local-model-operating-manual and shorts-auto-edit (references/premiere-mcp.md) first.
---

# Premiere long-form finishing

> **BLOCKED on this PC since 2026-12-12: do not start Premiere work.** Premiere opens with no Adobe account signed in and closes
> itself about 152 s after launch (both runs on 2026-12-12, most runs in November). An edit or export cannot finish. Only the
> owner can clear this, with a working, signed-in Adobe licence. Do not race the timer, relaunch in a loop or look for a way
> round the licence. Owner, 2026-12-12: skip Premiere for now; `longform.mp4` from ffmpeg is the deliverable. Remove this note after Premiere has stayed
> open for 10 minutes.

Source note: `docs/research/2026-12-12-premiere-longform-finishing.md` (labels OFFICIAL / SECONDARY / NOT FOUND).
Shorts ship from ffmpeg; Premiere is for LONG-FORM finishing only.

## Safety rules (never break)
1. NEVER call `execute_extendscript`.
2. Every edit gets its OWN new project, `output/premiere/<source id>-<edit id>.prproj`. Never open or change one of the
   owner's projects. On Premiere 26.0 `import_fcp_xml` ignores the project path it is given (seen 2026-12-12): it makes an
   empty folder there and opens `%TEMP%\premiere.prproj`. So always `save_project_as` to the real path next and read it back
   (this worked 2026-12-12: 18 clips, 18 markers, 671.77 s, no missing media).
3. Checkpoint before a mutation; one mutation, then read back to verify; stop on the first mismatch.
4. Exports go only to `output/premiere/`. No upload from this skill.
5. Premiere must be open with the bridge panel running and the owner at the PC. If it is not reachable,
   STOP and say so; the handoff file already exists and the owner can import it by hand. Do not retry in a loop.
6. Premiere 27.0 is current (2026-11-10). Text-Based Editing, Auto Ducking, Auto Reframe, Speech to Text exist, but whether
   any is scriptable is NOT CONFIRMED — do not promise it. No headless/CLI mode exists (NOT FOUND); Adobe's own MCP is
   private beta (early 2027). Our installed `premiere-pro-mcp` 1.18.6 is the only route today. Do not upgrade unattended.

## What went wrong here (do not repeat)
The export, the agent and the tool list were built before anyone checked that Premiere stays open on this PC. It does not, so
none of it has finished a video. For any new app or API: first one tiny action from start to end, then the code (A16).

## Who drives Premiere
The OpenCode agent `premiere-editor` (`.opencode/agents/premiere-editor.md`). It runs on the local Qwen4 and sees only the
Premiere tools named in that file. All other local agents keep `"premiere*": "deny"`. To give it one more tool, add one line
there; do not widen `PREMIERE_MCP_TOOL_PACKS` or edit the gateway (the named packs have no import tool, so `full` stays).
From the repo root:
`opencode run --agent premiere-editor "Open longform/<source id>/<edit id>/premiere.xml in Premiere and report clips and duration."`

## What YouTube officially requires (OFFICIAL)
- Chapters: first at 00:00, at least 3 entries, each >= 10 s.
- End screen: last 5-20 s, up to 4 elements, video >= 25 s.
Pacing/cut-interval advice from editors CONFLICTS across sources: do not hard-code a cut interval. Loudness targets, lower
thirds and intro length were NOT FOUND in official docs: leave them to the owner's template.

## Handoff file (what the pipeline writes for Premiere)
`longform/<source id>/<edit id>/premiere.xml`, written after every long-form render (`automation/longform/premiere.py`):
one 1920x1080 30 fps sequence that points at `longform.mp4`, cut at every chapter, with one marker per chapter and linked
stereo sound. For an older edit: `python -m automation.longform.premiere longform/<source id>/<edit id>`.
- Limit: it points at the finished video. Chapters can be trimmed, moved, removed, graded or given a transition; they cannot
  be extended past what the render kept, and the pauses are already cut.
- `chapters.txt` fits the ffmpeg render only. If chapters are moved or trimmed in Premiere, its times are wrong.

## Report (pin-point)
Say which tools ran, the clip count and duration Premiere returned, the export path, and what nobody checked. A failed
readback ends the run; `longform.mp4` from ffmpeg stays the deliverable.
