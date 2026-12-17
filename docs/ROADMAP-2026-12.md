# yt-clips roadmap, December 2026

One plan for: Shorts that grow the channel, 12–15 min 16:9 long-form cut from the same streams
(finished in Premiere Pro), plug-and-play modules, multiple thumbnail templates, and
transcript-grounded metadata. Evidence: `docs/research/` (three reports, 2026-12-06). Defects and
measurements: `.claude/skills/shorts-automation-guardrails/references/cancer-register.md`.
Junk removal, quality TODOs and refactor order: `docs/REFACTOR-2026-12-13.md`.
NEXT (owner, 2026-12-17): `docs/PLAN-2026-12-17.md`, the only active plan. Long-form and self-learning are deleted.

Status legend: DONE · NEXT · LATER · DECIDE (owner decision needed).

---

## 0. Where we are (2026-12-06)

| Area | State |
|---|---|
| LLM | DONE: every stage runs on local `qwen4-35b-a3b` via llama-swap; no cloud fallback (C14). Quality vs DeepSeek is UNMEASURED. |
| Shorts cover | DONE: expressive, chat-free face frame + `spotlight-v2` layout (C8b). One template only. |
| Alignment | DONE: C13 wide-window retry; zero-length-word holds still OPEN. |
| Publishing | BROKEN in practice: last real upload 2026-10-31; OAuth refresh tokens were revoked repeatedly (re-authed 2026-12-06); `shorts_intelligence.db` last synced 2026-08-20. |
| Long-form | Does not exist. Hard blockers: `upload._validate_shorts_video` (landscape rejected), `delivery_qc` (1080x1920, ≤180 s), `youtube_delivery.validate_thumbnail` (9:16), `#Shorts` injection in `upload.py` and `seo.py`. |
| Architecture | `orchestrator.run()` is one 670-line function; `export.py` 2133 lines; `load_config()` at import in 25 modules; compositions/covers are string `if`-ladders. |

## 1. What the research says (short)

From `docs/research/channel-diagnosis-2026-12.md` (213 Shorts, Mar to Aug 2026):
- **Volume hurt.** At 4–5 Shorts/week (April), the median Short got ~500 views. At 11–36/week it got 66–240. Total weekly views barely rose. Near-duplicate bursts (20 Shorts of one moment) did worst.
- **The hook is the main break.** 79% of views are not "engaged", and the ratio gets *worse* as reach grows (0.12 at ≥500 views vs 0.24 under 100). This points to cold viewers swiping in the first 2 s.
- **Nothing converts except explainers and star-news Shorts.** That is 6 Shorts: median 844 views, 58% of all Shorts subs. Overall 1.0 sub per 1k views. Title wording, tags, hashtags and publish hour show no measurable effect.
- **Mixed topics.** 13 gaming/WWE Shorts dilute the cricket audience signal.
- **Missing surfaces.** No caption track, playlists, links from Shorts to the streams (83% of lifetime views), or pinned/series CTA.

From `docs/research/niche-longform-metadata-2026-12.md`:
- **Proven long-form shapes:** match reaction recap (A), weekly best moments (C), rivalry nights (B), player focus (D), hot take (E). Start with A and C.
- **Structure:** 20 s cold open (the best beat), 8–12 chapters, a visual change every 3–6 s, verdict at the end, end screen to the next video in the series.
- **Metadata:** title, thumbnail and description matter most; tags barely matter. Use at most 3–5 hashtags and never repeat sentences. Upload a cleaned Hindi SRT and set the video language to Hindi. Write each name once in each script, e.g. "विराट कोहली (Virat Kohli)".
- **Rights:** this is the biggest long-form risk. BCCI/IPL and JioStar enforce actively. Keep face-cam dominant, broadcast audio ducked, contiguous match footage capped, own graphics, and check private uploads first.

From `docs/research/architecture-map-2026-12.md`:
- **Plugin design:** `FormatProfile` + `RunContext` + `Stage`/`ThumbnailTemplate`/`Composition` Protocols. Registries are plain dicts of lazy `"module:attr"` strings, and every drop is a `Hold` with an exit. Migrate strangler-style; old module names stay as facades because tests patch them.
- **Premiere:** FCP7 XML (xmeml) written with `lxml`, plus per-segment mezzanine media with handles, an ffmpeg rough cut, `captions.srt`, and an `ingest-final` command for the round trip. OTIO is a later second writer; UXP is too limited for unattended runs.

---

## 2. Owner decisions (my recommended default in bold)

1. **North star for long-form.** Add `published_longform_per_week` and long-form AVP%, or leave long-form unmeasured? → **Add both; Shorts metric stays first.**
2. **Order.** Fix publishing + Shorts quality before long-form, or long-form first? → **P0 → P1 first (days), then long-form pilot in parallel with refactor steps 1–3.**
3. **Long-form shape.** → **Format A (match reaction recap), chronological, 12–14 min; reuse of Shorts ranges allowed.**
4. **Sequence spec.** → **1920x1080, 30 fps** (source is 2560x1440 60 fps VP9; 1440p60 doubles mezzanine size).
5. **Premiere finish.** `external` (hold until you export from Premiere) or `auto` (ffmpeg rough cut ships)? → **`external` for the first 4 videos, then decide.**
6. **Rights policy.** Contiguous match-footage cap and IPL handling. → **≤6 s contiguous, broadcast audio ducked −18 dB; IPL long-form face-cam only.**
7. **Non-cricket Shorts.** → DECIDED 2026-12-09 (owner): **banter and live moments from a cricket stream are allowed**, on the same payoff bar; cricket wins a tie. Non-cricket sources stay off.
8. **Shorts cadence.** → **2–3 per day max, 1 per distinct moment.**

---

## 3. Phases

### P0. Publishing works again (NEXT, ~1–2 days)
- Run one real stream end-to-end on the local model. Record proposals, holds, timings and titles in C14; compare against the last DeepSeek run.
- OAuth: move the OAuth client to production mode (testing-mode refresh tokens expire after 7 days), or add a token-health check that alerts before a run. Run `shorts_intelligence sync` on a schedule and fail loudly if the DB is >7 days old.
- Point test runs to their own log file (A10).
- **Done when:** ≥3 real Shorts carry `*_delivery.json` COMPLETE this week, and the DB is fresh.

### P1. Shorts that survive the first 2 seconds (NEXT)
- Hook-first selection. The editorial `_DISCOVER`/`_REVIEW` prompts score "what does the viewer see/hear at 0–2 s". Trim to the payoff word. Reject lead-ins. This is a score, not a new gate (A1).
- Volume shaping: cap per day and dedupe per *event* (not only by time overlap). No 8–11-clip bursts.
- Learner: add stayed-vs-swiped and impressions columns to `shorts_intelligence` when the Analytics API exposes them per Short (verify the field first).
- Recurring series: a fixed title stem + cover template per series, plus 1–2 evergreen explainer/star-news Shorts a week (the only content that converts).
- **Done when:** the median engaged ratio over the next 30 Shorts is above 0.25, and the per-Short median is above the April level (~500), measured, not assumed.

### P2. Metadata the algorithm can read (NEXT, both formats)
- Transcript-grounded packaging. Extract entities from the final-cut transcript; every proper noun in the title/description must appear in it (the existing `_ungrounded` check). Density caps: one mention per entity in the title, ≤3 in the description, ≤5 hashtags, no repeated sentences.
- Fix ASR name garbling before it reaches tags. Match names against a verified cricket name list (players/teams) rather than raw ASR. Check `transcript.py:424` (spelling pass skips the `youtube_api` source; unverified).
- **Caption track.** Upload a cleaned Hindi SRT via `captions.insert`, and set `defaultAudioLanguage`/`defaultLanguage` = `hi`.
- **Surfaces.** Add to playlists per series via `playlistItems.insert`. Put a "full stream" line in descriptions. Add a pinned comment with the CTA.
- **Done when:** every new upload has an SRT track, a playlist and a grounded title; the dry run asserts all three.

### P3. Plug-and-play core, steps 1–3 (NEXT, low risk, no behaviour change)
1. `FormatProfile` (`shorts` built from today's config). Replace the hard-coded 9:16, ≤180 s, `#Shorts` and aspect checks with profile reads.
2. Thumbnail template registry. `spotlight-v2` becomes the first template. Add the family (all 16:9 and 9:16 variants share font, face placement and badge position):
   T1 Shock Face · T2 Scoreboard Verdict · T3 Versus Split · T5 Funny Frame · T6 Hot-Take Card (T4 Player Spotlight, T7 Series Plate later).
   Template choice is deterministic per content type and recorded in `_cover.json["design"]`; never random.
   Long-form uses YouTube Test & Compare (Studio, manual); Shorts cannot A/B.
3. Composition registry replacing the 5 string ladders; CLI choices come from the registry.
- **Done when:** the tests and dry run are green and the Shorts output is byte-identical on the dry run fixture.

### P4. Long-form pilot (LATER, after P3.1–2)
**v1 built 2026-12-07 (owner asked for hands-free long-form):** `automation/longform/` — `plan.py` (one local LLM pass over the romanized transcript → cue ranges + chapter titles; code checks ids, order, overlap, 15–180 s, total), `render.py` (1080p30 lanczos from 4K, two-pass −16 LUFS, pauses cut, joined with MP4 chapters + `chapters.txt`), pipeline stage 9 (`longform:` config, after the Shorts, one per stream, never uploads). VG3: 15 segments / 14.8 min planned in 7 min; a 2-part render checked −16.0 LUFS, −1.5 dBTP, A/V 0.04 s. Not yet: rights pass (step 3), captions/graphics, cover, Premiere package, upload (Shorts-only validators).
New files only, under `automation/longform/`, output to `longform/<source_id>/<edit_id>/`.
1. `plan.longform`: two LLM passes over the whole transcript. First an arc outline of ordered segments by cue range, then a selection totalling 12–14 min, with a reason and a chapter title per segment. Each segment obeys the cut contract (starts on the claim, one thought, ends on the payoff).
2. Boundaries: word-align only the first and last 10 s of each segment (`alignment_plan`). A failure is a recorded Hold with exit `regenerate` or `accept_cue_edge`.
3. Rights pass: compute contiguous match-visible time per segment (the overlay/feed mask from `cover_frames` is a starting signal), cap it, and duck the broadcast audio. Over the cap → Hold.
4. `render.roughcut` (ffmpeg, 1080p30, −14 LUFS) and `edl.json` (generalised `_edit.json["timeline"]`).
5. `package.premiere`: `timeline.xml` (xmeml v4, chapter markers), `media/seg_NN.mp4` with 3–5 s handles, `captions.srt`, `README.txt`. **Before building it:** a 10-minute manual import test of a 3-cut sample in your Premiere.
6. `ingest-final <edit_id> <file>`: hash the export, run the profile `delivery_qc`, continue to cover (16:9 template), packaging (chapters, grounded title/description, SRT), review and delivery (private first, read the copyright check, then schedule).
7. Shorts ↔ long-form: 2–3 Shorts per long-form whose promise equals the long-form cold open. Emit a "set Related video" checklist; this is a manual Studio step (no confirmed API).
- **Done when:** 4 pilot videos are published, with 30 s retention and APV read from Studio and recorded.

### P5. Runner, manifest, export decomposition (LATER, only after P0 succeeds)
Stage runner with `RunContext` (leaf stages first), a `manifest.json` that resume/status actually read (A5), then `export.py` split behind facades. These do not publish anything, so they wait.

---

## 4. Premiere Pro workflow (target, P4)

1. The pipeline drops `longform/<src>/<edit>/premiere/` and a rough cut `<edit>_roughcut.mp4`.
2. In Premiere: File → Import → `timeline.xml`. Relink to `media/` if asked. The sequence has the cuts, with chapter markers.
3. Edit: punch-ins (105–115% on punchlines, max 1 in 3 sentences), own score lower-third, stat cards from named entities, whooshes/impacts, a music bed under banter only, burned captions only on key punchlines.
4. Export H.264 1080p to `longform/<src>/<edit>/final/`.
5. Run `ingest-final`. The pipeline packages, reviews and uploads privately; you read the copyright check; then it schedules.

**Premiere via MCP (checked 2026-12-07).** Installed: Premiere Pro 26.0, which runs UXP plugins (25.6+). Adobe has no official MCP server. Community servers (for example `leancoderkavy/premiere-pro-mcp`, UXP connector + token, CEP fallback) can drive the timeline from Claude or OpenCode. They are not right for the unattended Shorts pipeline:
- Premiere must be open with the GUI and a licence.
- Rendering goes through Media Encoder, not headless.
- The UXP API is still behind CEP/ExtendScript, which is supported only to September 2026.
- 26.x has reports of `setValue`/`TrackItem.start` failing silently.

Decision: ffmpeg stays the Shorts engine (`automation/effects_layer.py`). Premiere is for polish ffmpeg cannot do and long-form finishing through the `timeline.xml` handoff.

**Already installed (found 2026-12-07):** `premiere-pro-mcp` v1.18.6 (leancoderkavy, CEP bridge `MCPBridgeCEP`, `PlayerDebugMode` set), wired into OpenCode as `premiere-pro` with `PREMIERE_MCP_TOOL_PACKS=full` (~380 tools — too much context for the local model). Chosen over `hetpatel-11/Adobe_Premiere_Pro_MCP` (Windows only CI-checked) and `muhwagwa0112/premiere-pro-full-mcp` (needs Premiere 26.3+). Local-model rules and recipes: `.claude/skills/shorts-auto-edit/references/premiere-mcp.md`. Open: a ~25-tool allowlist in the gateway for local sessions; upgrade to v1.31.0 (owner approval).

## 4b. Shorts effects layer (prototype 2026-12-07)

`automation/effects_layer.py` runs after the gated render and never moves a cut or a caption. Every effect needs a spoken cue in the clip's own words:
- **Stock cutaways:** a slow zoom on a tagged photo in the gameplay panel, with a "REPRESENTATIVE IMAGE" tag, a dissolve (the white flash was removed 2026-12-12) and a whoosh.
- **Reactions:** one small whole emoji and a soft pop (2026-12-12; the Impact word, punch-zoom, shake and boom were removed on the owner's feedback).
- **Progress bar:** above the legal footer, stadium layout only.

Sound hits are synthesised (no licensed SFX). Stock comes from `assets/stock/cricket_stock_index.json` over `~/CricketStockImages`:
- 149 Pexels images are tagged by eye and enabled.
- Excluded: off-topic sport, football grounds, identifiable pro players.
- All 486 Wikimedia files stay disabled: their licences are not recorded, and 91 are keyword-scrape noise (bowler hats, cars, people named Bowler).
- `tools/build_stock_index.py` adds new files as disabled.

Preview without a pipeline run: `tools/effects_preview.py <clip.mp4> --start 0 --seconds 8`.

Open:
- ~~Wire it into `gameplay_export.render_gameplay_clip`~~ done 2026-12-07: `automation/post_edit.finish_clip` (config `export.finish`) cuts measured-silent pauses (>0.45 s → 0.24 s breath, threshold 18 dB under the clip's speech, whole-frame cuts, timeline recomposed), then the LLM edit plan + effects, one encode, delivery QC before it replaces the render; any failure keeps the plain render. Over the 14 eval Shorts it would remove 0–3.7 s each. Effects limiter lowered to −2 dBFS (the old 0.95 failed the −1 dBTP QC).
- Eval harness: `evals/edit_plan/cases.json` (14 Shorts, draft labels — owner to review) + `tools/eval_edit_plan.py`. Cue rules 0.12 → local LLM 0.56 → named-player guard 0.64 → wicket photos guarded + blunder≠lmao 0.92 (bad picks 4 → 2 → 1 → 0; one run each, the local model is not deterministic).
- ~~Let the local LLM pick reaction moments~~ done: `automation/edit_plan.py` (LLM cites word ids, code checks menu + timing via `effects_layer.schedule`, cue rules on failure with the error). VG3 clip1: qwen4 picked cooked / big_shot / sad in 26 s; the checker dropped the late one. Preview: `--planner llm`. Skill: `shorts-auto-edit`.
- Record Wikimedia licences.
- VG3 clip1 has a 17 s stretch (1574.3–1591.1) with no aligned words, so one caption card sits on screen for about 12 s. This belongs to cut quality, not effects.

## 5. Skills for local models

`.claude/skills/` (read by Claude Code and OpenCode):
- `local-model-operating-manual`: load first. Failure modes, thought process, commands.
- `content-quality-playbook`: how to judge a Short, a long-form edit, a cover and metadata.
- Existing: `shorts-automation-guardrails`, `shorts-cut-quality`, `shorts-publish-path`.
