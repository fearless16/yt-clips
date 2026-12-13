# Premiere Pro through the premiere-pro MCP (checked 2026-12-07)

## What is installed on this machine

- Server: `premiere-pro-mcp` **v1.18.6** (npm global, `leancoderkavy/premiere-pro-mcp`, MIT).
  Latest upstream is v1.31.0; upgrading is a download — owner approval first.
- Bridge: CEP panel `%APPDATA%\Adobe\CEP\extensions\MCPBridgeCEP`, `PlayerDebugMode=1`
  under `HKCU\Software\Adobe\CSXS.12`. UXP connector: **not** set up (no token), so UXP-only
  tools are not advertised. Premiere Pro **26.0**.
- OpenCode entry `premiere-pro` → `~/.config/opencode/mcp/premiere-pro-gateway.cjs` (rewrites
  schemas for Gemini) with `PREMIERE_MCP_TOOL_PACKS=full`: **~380 tool schemas**. That is far
  too much context for a 3B-active model, and no named pack has an import tool. So the agent
  `premiere-editor` (`.opencode/agents/premiere-editor.md`) allows only the tools it needs.
  Use that agent. Do not edit the global OpenCode config or the gateway yourself.

## Preconditions (check every session, stop if any fails)

1. Premiere Pro is open, a project is open, and Window > Extensions > the MCP bridge panel
   shows Running. You cannot open Premiere's GUI yourself; ask the owner.
2. Call `ping`, then `verify_premiere_connection`. Not connected → stop and report; never
   loop retries.
3. `get_capabilities` once: confirm each tool you plan to call is listed and enabled under
   the current authority profile. A name in this file is not proof it is available.

## Rules for every mutation

- `create_sequence_checkpoint` before the first edit of a session.
- One mutating call, then read back (`get_sequence_structure` / `get_active_sequence`) and
  compare with what you intended. Report `verified`, `committed_unverified` or `failed`
  exactly as the tool says.
- Never retry a failed or timed-out mutation blindly — it may have partly happened. Read
  back first.
- Never call `execute_extendscript` / `evaluate_expression` (not enabled: `unsafe-script`
  authority is off, keep it off).
- Exports go to `output/premiere/`; never overwrite a file in `shorts/`.
- Known gaps in 1.18.6 / Premiere 26: `add_text_overlay` stops before mutation (use
  `create_caption_track` from an `.srt` or a MOGRT); no clip-speed setter; QE edits may be
  silently ignored on some builds (read back!); there is no scripting call to remove an effect.

## Recipes

**A. Health check (read-only).** `ping` → `verify_premiere_connection` → `get_project_info` →
`get_active_sequence` → `get_sequence_structure`. Report track count, clip count, duration.

**B. Polish a rendered Short (one clip, one sequence).**
1. `import_media` the Short's mp4 (`shorts/<id>/<batch>/clipN.mp4`).
2. `create_sequence_from_clips` with that item (sequence matches 1080×1920 30 fps).
3. One look change at a time: `apply_lut` or `color_correct` on V1; `adjust_audio_levels` for
   the dialogue; read back after each.
4. `export_frame` at 2–3 event times → look at the frames (or UNVERIFIED).
5. `export_sequence` with `output_path` under `output/premiere/` (AME default H.264 unless a
   validated `.epr` is given: `validate_export_preset` first) → `get_render_queue_status` →
   `verify_delivery_file`.
6. Record in the clip's evidence what was changed and the readback result.

**C. Open a generated timeline (long-form / future Shorts writer).** `import_fcp_xml` with
`path` = the xmeml file and `project_path` = a **new** `.prproj` under `output/premiere/`.
Premiere 26.0 ignores `project_path` and opens `%TEMP%\premiere.prproj`, so call `save_project_as` to the real path
next and read it back (skill `premiere-longform-finishing`, rule 2). Then recipe A, then B5. Long-form edits
already have this file: `premiere.xml` (`automation/longform/premiere.py`). Shorts have none
(roadmap §4b) — do not hand-write XML at run time.

## When Premiere is the wrong tool

Unattended batches, anything that must run while the owner's PC is locked or Premiere is
closed, and every effect `effects_layer` already renders. Those stay on ffmpeg.
