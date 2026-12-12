---
name: premiere-longform-finishing
description: How to finish a 12-14 min long-form edit in Adobe Premiere Pro through the installed premiere-pro MCP — safety rules, the project-copy workflow, tool packs, what YouTube officially requires (chapters, end screens), and what is NOT known. Use before any Premiere Pro call or when preparing a long-form handoff. Load local-model-operating-manual and shorts-auto-edit (references/premiere-mcp.md) first.
---

# Premiere long-form finishing

Source note: `docs/research/2026-12-12-premiere-longform-finishing.md` (labels OFFICIAL / SECONDARY / NOT FOUND).
Shorts ship from ffmpeg; Premiere is for LONG-FORM finishing only.

## Safety rules (never break)
1. NEVER call `execute_extendscript`.
2. Work on a COPY of the project (`output/premiere/<edit_id>/project-copy.prproj`); never the original.
3. Checkpoint before a mutation; one mutation, then read back to verify; stop on the first mismatch.
4. Exports go only to `output/premiere/`. No upload from this skill.
5. Premiere must be open with the bridge panel running and the owner at the PC. If it is not reachable, write the
   handoff package (below) and STOP; do not retry in a loop.
6. Premiere 27.0 is current (2026-11-10). Text-Based Editing, Auto Ducking, Auto Reframe, Speech to Text exist, but whether
   any is scriptable is NOT CONFIRMED — do not promise it. No headless/CLI mode exists (NOT FOUND); Adobe's own MCP is
   private beta (early 2027). Our installed `premiere-pro-mcp` 1.18.6 is the only route today. Do not upgrade unattended.

## Tool packs
`PREMIERE_MCP_TOOL_PACKS` narrows `tools/list` (valid: essential, inspection, delivery, captions, assistant-edit, intake;
comma-combinable). Current value is `full`. Target for the long-form editor agent: `essential,inspection,delivery,captions`.
Applying it needs an OpenCode restart and a Premiere restart by the owner; prepare, do not hot-edit while a job runs.
The `local*` agents keep `"premiere*": "deny"`; only a dedicated `premiere-editor` agent lifts it.

## What YouTube officially requires (OFFICIAL)
- Chapters: first at 00:00, at least 3 entries, each >= 10 s.
- End screen: last 5-20 s, up to 4 elements, video >= 25 s.
Pacing/cut-interval advice from editors CONFLICTS across sources: do not hard-code a cut interval. Loudness targets, lower
thirds and intro length were NOT FOUND in official docs: leave them to the owner's template.

## Handoff package (what the pipeline writes for Premiere)
`output/longform/<edit_id>/` with `edit_id = sha256(plan.json)[:12]`:
- `partNN.mp4` segments in plan index order, `plan.json`, `chapters.txt` (YouTube format), `handoff.json`
  `{"edit_id","parts":[{"index","file","start","end","title"}],"chapters":[{"t","title"}],"notes":[...]}`.
- The Premiere step imports `parts` in index order onto one sequence, applies the owner's finishing preset, exports
  H.264 to `output/premiere/<edit_id>/final.mp4`, and writes `premiere_result.json {"status","export","readbacks":[...]}`.

## Output requirements (pin-point)
Every Premiere call logs `{"tool","args_summary","readback_ok":bool}` to `premiere_result.json`. A failed readback ends the
run with status `held` and the reason; the ffmpeg long-form render remains the deliverable.
