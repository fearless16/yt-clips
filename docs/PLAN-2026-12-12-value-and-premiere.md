# Plan 2026-12-12 — Shorts value, thumbnails, Premiere finishing, autonomous loop

Status: PLAN ONLY. Nothing below is implemented. Every step is small, gated, and reversible.
Standing rule from the owner: no expensive runs (pipeline renders, paid vidIQ credits, cloud APIs) until they say so.

## 0. Owner decisions (2026-12-12)

| Topic | Decision |
|---|---|
| Channel | In YouTube Partner Program. |
| Audio | Streamer's own live voice + chat interaction. No match audio, so no match-audio copyright issue. |
| B-roll | Light touch-up at the END of a Short. Self-made HTML/CSS cards only. Nothing copied from others. |
| Thumbnails | No real cricketer faces. Clear frame of the streamer + centred, properly designed title (not plain white text). |
| Long-form finish | In Adobe Premiere Pro (not ffmpeg). |
| Premiere MCP | Upgrade + tool allowlist + config edits approved ("haa sab ka allow le le"). |
| Remotion | No dependency. Own skill text, inspired by its ideas. |
| Cadence | 2-3 Shorts per day from each daily stream. |
| Analytics refresh | No. |
| Autonomy | Local Qwen4-35B agents make 2-3 variants per run, rank them, and update skills. |
| OpenCode SDK | Claude's call. Decision: skip the SDK for now (see section 4). |

## 1. Verified recon facts (read-only, this session)

- Qwen4 is served TEXT-ONLY (no `mmproj` in `llama-swap.yaml`). It cannot look at thumbnails. Ranking must use deterministic image metrics + text rubric + real YouTube outcomes.
- Local OpenCode agents (`local`, `local-plan`, `local-verify`) have `"premiere*": "deny"`. They cannot drive Premiere until that is lifted for one named agent.
- Installed premiere-pro-mcp is 1.18.6; npm latest is 1.33.0. Installed 1.18.6 ALREADY supports `PREMIERE_MCP_TOOL_PACKS` with named packs: `essential`, `inspection`, `delivery`, `captions`, `assistant-edit`, `intake` (or `full`). A pack narrows `tools/list` only; capability guard still applies. So the "~25-tool allowlist" = pick packs (e.g. `essential,captions`), not hand-list tools. Upgrade may not be needed for this.
- Gateway `mcp/premiere-pro-gateway.cjs` has no filtering; pass-through only. Packs are set via the `PREMIERE_MCP_TOOL_PACKS` env in the `premiere-pro` MCP entry (currently `full`).
- Premiere Pro is not running now. CEP bridge `MCPBridgeCEP` is installed.
- Photos in `Pictures\my photos` are 9 low-res July selfies (959x1280). Identity/style reference only. Thumbnail faces must come from stream frames.
- SECURITY: `~/.config/opencode/opencode.jsonc` holds a plaintext OpenRouter API key. Rotate it; never commit or paste it.
- Both `opencode.json` (Dec 6) and `opencode.jsonc` (Dec 7) exist in the global config dir. OpenCode docs say configs are merged, not replaced; exact merge order is UNVERIFIED. Edit the file that actually defines `agent` and `mcp.premiere-pro` and verify with a real start.

## 2. Phases and small steps

### Phase A — Safe prep (no cost, no code in automation/)
- [ ] A1. Owner rotates the OpenRouter key.
- [ ] A2. Back up `opencode.json`, `opencode.jsonc`, gateway to a dated `.bak`.
- [ ] A3. Spike (separate temp dir): can headless Chrome render one HTML/CSS card to PNG with Devanagari + gradient + outline? Pass/fail only.
- [ ] A4. Measure stream VOD resolution/bitrate actually available for face frames (1080p?). Resolution caps thumbnail quality.

### Phase B — Thumbnails (largest visible win)
Load `shorts-automation-guardrails` first. Do not touch `face_os/`.
- [ ] B1. Frame picker: choose face frame by sharpness, eyes open, gaze at camera; reject if face would need >1.3x upscale (current `MAX_UPSCALE=2.0` is the blur cause).
- [ ] B2. Title renderer: centred, gradient fill + outline + glow, topic accent colour, max 3 words, own CSS/SVG cricket icons. No real player faces.
- [ ] B3. 3-4 templates (Shock, Verdict, Funny, Hot-take) chosen by clip topic.
- [ ] B4. Remove the empty dark bottom band; test safe areas for Shorts feed and long-form.
- [ ] B5. Offline checks: face sharpness, contrast, OCR legibility, word count. Unit tests. pytest + dry_run before commit.
- [ ] B6. Long-form only: use YouTube Test & Compare (desktop, watch-time based). Shorts have NO thumbnail A/B.

### Phase C — Shorts value
- [ ] C1. Hook-first selection: moment where the streamer reacts or chat reacts. Keep `shorts-cut-quality` gates.
- [ ] C2. Own B-roll cards (HTML/CSS): score/stat callout, chat-reaction card, poll card. End-of-clip only, max ~1-2 s each. Never invent facts: only numbers present in the transcript.
- [ ] C3. Keep uniform template effects minimal; YouTube's Oct 2026 originality update rewards the creator's own commentary, not templated bulk edits.
- [ ] C4. Evaluate with `tools/eval_edit_plan.py` before and after.

### Phase D — Long-form finishing in Premiere (needs owner at the PC)
- [ ] D1. Owner closes Premiere. Back up configs (A2).
- [ ] D2. Set `PREMIERE_MCP_TOOL_PACKS=essential,captions` (try on 1.18.6 first). Upgrade to 1.33.0 only after reading its English README/CHANGELOG in a temp dir; rollback is `npm i -g premiere-pro-mcp@1.18.6`.
- [ ] D3. `premiere-pro-mcp --install-cep` if upgraded; owner restarts Premiere.
- [ ] D4. Lift the `premiere*` deny for ONE new agent (`premiere-editor`), not all local agents.
- [ ] D5. First call `verify_premiere_connection`. Work on a PROJECT COPY only. Never `execute_extendscript`. Checkpoint before edits, one mutation then readback, exports to `output/premiere/`.
- [ ] D6. Fallback handoff: FCP7 XML / OTIO import into Premiere if the MCP misbehaves.
- [ ] D7. Re-check after Adobe's early-2027 MCP beta (private beta announced, unverified timing).

### Phase E — Autonomous loop (last; only after A-D are stable)
- [ ] E1. Per stream: generate 2-3 variants (thumbnail/hook), rank with deterministic metrics + text rubric.
- [ ] E2. Alternate variants across days; judge by YouTube "Stayed to watch" / engaged views after 48-72 h (owner can enable analytics read later).
- [ ] E3. Skill updates go to a versioned STAGING file only. Applied after `eval_edit_plan.py` passes. Revertable. `shorts-automation-guardrails` is immutable to the loop.
- [ ] E4. Research agents (cheap) read Adobe docs and pro-editor sources and write our OWN skill notes with source links and dates; unverified claims are labelled opinion.

## 3. Evidence labels (do not promote opinion to fact)
- Verified: EDL + ffmpeg architecture exists; YouTube has no Shorts thumbnail A/B; WhisperX GPU is CUDA-only; OpenShorts needs external API keys.
- Opinion only (no data found): zoom-on-peak rules, caption lead frames, breath lengths, J/L cuts, cold-open teaser.
- Unverified: -14 LUFS target, "viewed vs swiped away" metric, BiRefNet licence, 1.33.0 tool-pack changes.

## 4. Decision: OpenCode role
Keep rendering as local EDL + ffmpeg inside the Python pipeline. Use OpenCode (`opencode run --format json`, local agents) for research, skill-update and Premiere-drive loops. Skip the SDK structured-output guarantee (unconfirmed; two SDK packages exist). For strict JSON, use llama.cpp schema-constrained output through `utils/ai_client.py` (to be verified in repo).

## 5. Gates for every code step
1. `.venv\Scripts\python.exe -m pytest tests/ -v --ignore=tests/test_face_detect.py`
2. `.venv\Scripts\python.exe dry_run.py https://youtu.be/test --skip-download --skip-transcribe`
3. Fail = no commit.
