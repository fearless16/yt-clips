# Cancer register: Shorts automation

Review date: 2026-11-27. Scope: automation/, export.py, upload.py, scheduler.py and config.yaml. face_os is excluded.
Status key: **CONFIRMED** means reproduced from code and on-disk or log evidence. **PLAUSIBLE** means the code path is real but impact is unmeasured.
Review: no code changed. Rehaul on 2026-11-27: see **Fix log** at the end. Statuses below are updated.

## Funnel evidence at review time
- On disk: 33 mp4, 7 metadata, 7 `_review.json`, **0 `_delivery.json` receipts**.
- All 7 reviews are **UNAPPROVED**, with only 1/10 or 1/12 checks PASS (the auto `full_decode`).
- Real-source runs in `logs/pipeline.log` (fixtures excluded): **0 uploads**.
- Top hold reasons in real runs: `Missing or invalid ASR confidence` 36, `Missing word timestamps inside selected range` 36, `NO_PUBLISHABLE_CANDIDATES` 36, `Editorial curation held` 23, `Gameplay coverage held` 22, `Release held (REVIEW)` 7, `Cut straddles a spoken word` 4.

---

## C1. CRITICAL. The release-review gate is unreachable, so nothing publishes. FIXED 2026-11-27
- `config.yaml:15-16` sets `release_review.required: true`.
- `automation/release_review.py:21-26, 168-183`: release needs 10 hand-written checks (12 for gameplay). Each needs status, evidence and method strings, plus `selection.reason`, `alternatives`, `coverage_gaps == []`, and then an `approve` CLI call.
- `orchestrator.py:775-782` creates the review draft in the same run that then tries to upload (`:812-818`), so the first run always holds.
- Any artifact change (re-render, SEO retry, cover change) breaks the hash match (`release_review.py:196-198`). `create_review` refuses to overwrite an existing review (`:125-126`), so a stale review deadlocks until someone deletes the file by hand.
- Also blocks Instagram fan-out (`export.py:2075-2077`).
- **Fix direction:** one-command review (contact sheet plus play, then y/n per clip). Auto-fill the machine-verifiable checks (decode, duration, aspect, caption-word match, credit present). Archive and recreate automatically when artifacts change. Optionally an `auto` trust tier after N approved clips with no rejects.

## C2. CRITICAL. The speech-alignment gate kills normal cricket speech. FIXED (thresholds still unmeasured)
- `automation/speech_alignment.py:237-250` holds a clip for any of these:
  - a lead or trail gap over 1.5 s
  - **any internal gap over 2 s**
  - mean Whisper probability under 0.75
  - more than 15% of words under 0.5 probability
- `:197-198` (`words_in_range`) hard-fails when any segment in range has no words. Whisper emits wordless segments over crowd noise or music. PLAUSIBLE root cause of the 36 "Missing word timestamps" holds.
- The gate runs twice: in editorial alignment (`:142`) and again at export (`export.py:2015-2017`).
- Source transcripts are YouTube captions with **0 word timings** (all 3 files under `transcripts/` checked). So every clip depends on one local Whisper pass clearing these thresholds.
- **Bias:** wickets and sixes produce crowd roar and commentator pauses over 2 s. The gate selects *against* the best moments.
- **Fix direction:** first measure the probability and gap distribution on 3 real sources (anti-pattern A7). Then treat gaps as edit decisions (trim, or keep as a reaction beat) and low confidence as a caption-review flag, not a cut-killer. Skip wordless non-speech segments unless they fall at a cut edge.

## C3. HIGH. A single LLM is the only path to any clip, and its failures are opaque. FIXED except the theatre scorers (A5)
- `clip_selection/pipeline.py:1026` forces every candidate to UNVERIFIED. `:1064` keeps only `completeness is True`, which only `editorial_planner._finalize` sets (`editorial_planner.py:230`).
- Log: 28 holds have an **empty** error (`Editorial decision unavailable: "}`) because `str(exc)` was empty (`editorial_planner.py:115-121`). 8 more are "Response requires a proposals list".
- Phrase anchors must match exactly once (`speech_alignment.py:48-49`, `editorial_planner.py:172-175`). An LLM that quotes Hinglish in a different spelling than the captions gets its proposal dropped.
- The 7-agent scorer, topic segmenter, RMS and `ClipScorer` (`pipeline.py:899-1021`, `orchestrator.py:482-513`) run on every source but are only "hints" in editorial mode. They cost time and decide nothing (A5).
- **Fix direction:** log the exception type and repr. Add a deterministic fallback that sends the top heuristic windows to the review queue. Make anchor matching tolerant (fuzzy or transliteration-normalised, with the best unique match).

## C4. HIGH. Gate stacking. FIXED 2026-11-27 (second pass)
- The cricket-only predicate runs 4 times: `pipeline.py:865`, `editorial_planner.py:183`, the export prefilter (`export.py`, around line 1898), and `seo/seo.py:1383,1425`.
- The completeness check runs twice: `pipeline.py:1064` and `export.py:1992`.
- `seo/seo.py` has 22 or more `SEOGenerationError` hard blocks, for example `:1990`, which blocks when the title names an entity not spoken in the clip.
- The SEO deadline is batch-wide (`export.py:2146-2159`). One slow call marks every clip still waiting as failed (seen in `wRP_KO9vP5g-stock` batch_failures).
- **Fix direction:** one gate per predicate, at the earliest stage. Downstream stages read the verdict. SEO failure falls back to a safe template title for review, not a hold.

## C5. HIGH. One bad clip aborts the whole batch. FIXED
- `orchestrator.py:723-738`: if any clip fails delivery QC, `_abort_required_stage` returns before thumbnails, review and upload for **all** clips.
- `orchestrator.py:156-168`: `editorial_target` marks the run failed when there are fewer than 2 exports, even when 1 good clip exists.
- **Fix:** quarantine the failing clip and continue with the rest (A2).

## C6. HIGH (policy/reach risk). The default composition is stock gameplay split-screen. OPEN (owner decision)
- `config.yaml:136-137` uses `cricket-gameplay-stadium-v1` with an EA07 stock library.
- YouTube's reused/inauthentic policy targets "mass-produced, generic, repetitive" content and "clips … with little or no narrative" (https://support.google.com/youtube/answer/1311392, OFFICIAL). Unrelated gameplay under a talking track is a well-known low-effort template. Its effect on distribution is UNVERIFIED but it is a monetisation risk.
- Third-party game footage needs licence evidence (`release_review.py:113-117`), which makes C1 harder.
- `Gameplay coverage held` = 22 in real runs (third-largest hold).
- **Fix direction:** make portrait-of-own-stream the default. Run gameplay only as a measured A/B arm through `shorts_intelligence`.

## C7. MEDIUM. Schedule collisions and expired schedules. COLLISIONS FIXED (scoped-run gap closed 2026-12-07); expired-schedule hold FIXED 2026-12-25 (a new slot, `youtube_delivery.wants_slot`)
- `scheduler.py:198-224` builds slots from "now" without reading existing receipts or scheduled videos. Two runs on the same day stack. A lone clip always lands at 19:00 (`:157-160`).
- `youtube_delivery.py:175-177`: once a persisted `publish_at` passes, the delivery is held permanently ("explicit reconciliation required"). That is likely, given that review is slow (C1).
- `config.yaml:247-250` sets `avoid_days`/`priority_days` from about 200 Shorts with a median of about 325 views. That is overfitting (A9).

## C8. HIGH. A Short went live with a frame that YouTube chose. FIXED 2026-12-25
- **Seen:** 23 December, clip2 (`yqBwg4ptM5o`, live since 24 December 09:40 IST). The cover engine found no clean frame inside the clip, and the
  old rule below ("best-effort") published the Short anyway. YouTube then shows a frame of its own.
- **Now, making the cover:** the engine searches the whole stream first (also with a looser layout, `loose_max_upscale` 1.5) and the clip
  only when that gives nothing. `_cover.json["frame_search"]` names the search that worked. Checked on 8 clips of 4 real streams: 8 of 8 got
  three covers from the whole stream. A first version (the stream up to 90 s around the clip) gave clean covers with a dark face and the
  head bent over the keyboard; the owner refused it. How frame and light are chosen now: skill `thumbnail-design`.
- **Now, uploading:** `thumbnail.required: true`. A clip without a usable cover is held before it gets a slot; a cover that YouTube does not show yet
  keeps the video private and the next run goes on from the receipt. **Exit:** `python thumbnail.py <run folder>`, or save an own
  1080x1920 JPEG as `<clip>_thumb.jpg`; then upload again. `required: false` brings the old behaviour back.
- **Price (A1):** this replaces the best-effort rule, so it can hold a clip that would have gone out. False-hold rate: not measured on a real run yet.

The first version of this entry, and its fix until 2026-12-25:
- `upload.py:391-402`: if the cover fails validation, the whole upload preflight fails.
- Delivery then waits up to 180 s for processing plus 90 s to verify, per clip.
- Whether the Shorts feed shows custom thumbnails is UNVERIFIED. Blocking delivery on it is disproportionate. **Fix:** make the cover best-effort after the video is live.

## C8b. MEDIUM. The auto cover showed stream chat and a random frame. FIXED 2026-11-27 (branch feat/reusable-thumbnail)
- Old `thumbnail.py::_generate_source_cover` took 12 frames inside the portrait `active_crop`, ranked them by edge variance only, and boxed the winner (`cover_design` "aurora-v1"). On `Iv07M7UbJwg` clip1 the chat callout covered half the face, and the frame was a mid-blink look-down.
- **Fix:** `automation/cover_frames.py` samples 16 full-source frames. Each is scored with MediaPipe blendshapes (smile, brows, open eyes, frontal; an open jaw is a cost since 2026-12-17) plus face sharpness. Burned-in overlays are masked with CRAFT text boxes (easyocr), merged into panels. The candidate plus its neighbours are masked, because intermittent callouts only matter when they are on screen. Then a face-anchored window that touches no overlay is solved. `cover_design` "spotlight-v2" lays out the head at the top, zoomed from the landmarks (upscale ≤2x, no ML upscaler needed at 1440p), with the hook under the mouth and clear of the feed's bottom band. Faces present but no clean window → raise, and the upload proceeds without a cover (C8). No faces → largest clean window.
- If easyocr is unavailable on every frame, the analysis raises instead of shipping an unmasked cover, which could show chat. This replaces the old all-frames exposure raise; it is not an added hold. Text printed on the speaker's clothing or a background banner is masked like an overlay, so it can block every window (false-hold risk, unmeasured).
- Measured: 4/4 real clips across 2 streams (`Iv07M7UbJwg` clip1/2, `wRP_KO9vP5g` clip1/2) produced chat-free covers, 24–40 s per clip on CPU (OCR dominates). The `Iv07M7UbJwg` clips needed the 0.86-chin fallback because the callout sits right under the chin. Unmeasured: the hit rate on other streams and layouts, and CTR. Judge it on `shorts_intelligence` impressions→views, not on how it looks.

## C9. MEDIUM. Upload errors are swallowed and quota is unhandled. FIXED
- `upload.py:502-504` returns None. `orchestrator.py:919-920` then raises the generic "upload returned no video ID", and the real API reason is lost (A13).
- There is no `quotaExceeded`/`uploadLimitExceeded` handling anywhere, so the loop keeps calling the API.
- `youtube.upload_max_retries` and `upload_deadline_seconds` are **dead config**: only `dry_run.py:63-64` references them (A11). `resumable=False` (`upload.py:477`).
- `orchestrator.py:800`: the presence of `cookies.txt` counts as YouTube auth, but upload only uses the OAuth token.

## C10. LOW. Tests pollute the production log. CONFIRMED
- `logs/pipeline.log`: 1283 runs for fixture `AbC123xyz98` and 205 for `youtu.be/test`. Raw log stats are meaningless (A10).

## C11. LOW. Duration rules contradict each other. FIXED 2026-11-27
- `highlight.target_duration: 15` against output 10–38 s. Proposals are allowed up to 44 s (`editorial_planner.py:177`), but alignment requires 10–38 s. An LLM-chosen 40 s complete thought is accepted, then held.

## C12. LOW (process). Plan sprawl. ROOT FIXED 2026-12-07 (4 root plans moved to `docs/archive/`, deleted 2026-12-13; git keeps the text)
- The repo root has 4 review/strategy docs (about 1400 lines) and `docs/` has 12 more. Earlier sessions added gates and docs, but nothing reached a receipt (A8).

---

## External facts used (evidence labels)
| Fact | Label | Source |
|---|---|---|
| Square or vertical and ≤ 3 min counts as a Short (uploads from 2024-10-15) | OFFICIAL | support.google.com/youtube/answer/15424877 |
| A Short over 1 min with an active Content ID claim is blocked globally | OFFICIAL | same |
| Reused content without narrative is not allowed. Commentary with your own storyline is allowed | OFFICIAL | support.google.com/youtube/answer/1311392 |
| Since 2025-03-31, Shorts views count each play and replay. "Engaged views" is the old metric | SECONDARY | TechCrunch, 9to5Google |
| `#shorts` is not required for classification | UNVERIFIED (absent from docs) | — |
| videos.insert quota cost (research said "1 unit, 100/day"; older docs say 1600 units) | **CONFLICTING. Check your Cloud console** | developers.google.com/youtube/v3/determine_quota_cost |
| Unverified API projects force uploads to private (research says no longer) | **CONFLICTING. Check the `privacyStatus` readback** | developers.google.com/youtube/v3/docs/videos/insert |
| Feed-distribution signals (swipe-away, APV) | UNVERIFIED (no official doc) | — |
| Safe zones on 1080×1920 | ANECDOTAL (no official spec) | third-party tools |

## C-UPLOAD-READBACK (FIXED 2026-11-27, found in job ff59721c)
`automation/youtube_delivery.py` `finish_publication` read the status once, immediately after
`videos.update`, and raised "Publication readback does not yet match the authorized intent".
On the real run Iv07M7UbJwg, both videos (SuVwNwAbfko, HSpXuZw81NQ) were actually processed and private,
with the correct publishAt and thumbnails VERIFIED. Minutes later the readback matched. This was
eventual consistency, not a real failure, but it reported 0 uploaded and left the receipts in PUBLICATION_UNKNOWN.
Both receipts were reconciled to COMPLETE by hand from the live readback.
Fix (branch fix/upload-readback-poll): readback now polls `PUBLICATION_READBACK_ATTEMPTS=5` times,
`PUBLICATION_READBACK_DELAY_S=3.0` apart, before it raises. The update is still sent exactly once, and
the error now names the observed privacy and publishAt. These are not gates (A1): the same predicate
is retried, not added. The 3 s delay is a guess (A7) based on one observation that "minutes later it
matched"; widen it if the raise recurs. Regression: tests/automation/test_publication_readback_lag.py.

## Open questions / traps (ask the user, do not chase)
1. Is the owner willing to review clips manually at all? If not, C1 must become an auto tier and not just a faster form.
2. Is the stock-gameplay composition a deliberate brand choice, or an experiment? (C6)
3. The quota and unverified-project facts conflict (see table). Check the Google Cloud console for the API project's audit status and quota.
4. Were the 36 "Missing or invalid ASR confidence" holds caused by older code paths? Repro on one real source with current code before you trust the count.
5. ~~Does `seo/seo.py` need a register pass?~~ Replaced by a ~330-line grounded packager (fix log, pass 2).
6. Do real Hinglish Whisper `medium` word probabilities sit below 0.75? This needs a measurement run. Do not guess (A7).

---

## Fix log 2026-11-27 (rehaul, no hot patches)
| Item | Change | Where |
|---|---|---|
| C1 | Release review rebuilt (schema v2). Every check is recomputed from disk: decode/QC, metadata, completeness, source range, word-edge cut, gameplay rights. No hand-typed evidence. The owner gives one y/n through `python -m automation.release_review review shorts/ --open`. `release_review.mode: auto` approves only when every machine check is PASS. Stale or legacy reviews are archived to `.review-archive/` and rebuilt each run. Rejections stick until `reset`. | `automation/release_review.py`, `orchestrator.py` (prepare_review), `config.yaml` |
| C2 | `alignment_issues` keeps only cut-integrity holds: invalid, straddled or overlapping words, no speech, >1.5 s dead air at the edges, mean confidence <0.4. Interior pauses and low or missing confidence became `alignment_flags`, shown to the reviewer. Wordless noise segments are skipped, but a wordless segment **with text** still holds. | `automation/speech_alignment.py` |
| C3 | The LLM error keeps its type and repr. Anchors are transliteration-normalised (Devanagari→roman) and fuzzy (≥0.8, unique best). A provider outage now routes the top heuristic windows to the owner as `heuristic_fallback`, which is never auto-approved. | `editorial_planner.py`, `speech_alignment.py` |
| C5 | A QC failure quarantines only that clip. `editorial_target` fails the run only when there are 0 exports. | `orchestrator.py` |
| C7 | Slot assignment avoids `publish_at` values already reserved in `*_delivery.json`. | `scheduler.py` (`occupied_publish_times`) |
| C8 | No usable cover = no upload; a set or verify error is tried twice, then the video stays private and resumable (`thumbnail.required`). | `upload.py`, `youtube_delivery.py`, `stages/publish.py` |
| C9 | `upload_video` raises `UploadRejected(reason, stop_batch)` and no longer returns None. A 4xx on insert clears the pre-insert receipt. quota/auth stops the loop and lists pending clips. 5xx/timeout keeps `VIDEO_UPLOAD_UNKNOWN`. `cookies.txt` no longer counts as upload auth. Dead keys `upload_max_retries`/`upload_deadline_seconds` were removed. | `upload.py`, `orchestrator.py`, `config.yaml`, `dry_run.py` |

**Measured after (read-only, the 7 real exports on disk):** 1/7 is auto-ready, up from 0/7 READY. The other 6 are held correctly by `gameplay_rights_and_attribution`: 4 are a LOCAL_REVIEW_ONLY stock library and 2 are gameplay evidence that changed after render. That is C6, an owner decision, not a bug.
**Tests:** 1520 passed, 0 failed (face_detect excluded). `dry_run.py` OVERALL PASS.

## Fix log 2026-11-27, pass 2 (discovery + SEO rewrite; layout and gameplay untouched)
| Item | Change | Where |
|---|---|---|
| C4 cricket ×4 | One predicate per item, at birth. Source gate runs once. Window gate `is_cricket_window` (own words, ≥2 cricket signals, ≥7% density) runs once in `_build_livestream_windows`, and editorial proposals are checked once in `_proposal`. The export prefilter and the SEO cricket check are deleted. | `clip_selection/pipeline.py`, `export.py`, `seo/seo.py` |
| C4 SEO blocks | `seo.py` rewritten (2494 → ~330 lines). One grounded LLM call per clip and at most one corrective retry. Style (length, emoji, hashtags, tag budget, cover words) is **repaired**, never blocking. The only rejection is a fact problem (a name nobody said, clickbait filler, empty fields). After one retry it becomes `seo_method: template`, which release review marks `NEEDS_OWNER` (never auto). Provider errors keep `type: reason`. `vidiq.py` and the trend research in the SEO path are removed. | `automation/seo/seo.py`, `release_review.py` |
| C4 SEO deadline | The batch-wide deadline is gone. The per-clip budget is 2×`clip_timeout_seconds`+30 s from that clip's submit. A timeout degrades **that clip** to template packaging. Workers return metadata and the export thread writes it, so a late worker cannot write anything. | `export.py` |
| C4 retry | `retry_failed_seo` always resolves a legacy `_seo_failed.json` marker (LLM, or template for the owner, A4). It upgrades template packaging when the provider is back, only on `--skip-export` re-runs, and never touches a clip with a delivery receipt. Since 2026-12-24 also not one a person approved, rejected or gave a cover; new cover words retire the old picture. | `seo/seo.py`, `orchestrator.py` |
| A5 | Removed the 7-agent selector, arbiter, topic segmenter, cricket heuristics, keyword lists, `automation/scoring/*` lock score and the orchestrator hook-audit stage. None of them decided anything once editorial curation was on. `hook_auditor.analyze_clip_hook` is kept, because export's hook overlay (layout) reads it. | `clip_selection/`, `scoring/`, `orchestrator.py` |
| Ranking | Windows are ranked 0–100 by loudness spike against the stream's own robust baseline (median/MAD), reaction language, a hook in the first 3 s, a payoff in the last 3 s, cricket density, source-team match and duration fit, with a lead-in penalty ("toh guys…"). Ranking only orders the editor's suggestions and the outage fallback; it never holds a clip. **Weights are unmeasured priors (A7).** | `clip_selection/pipeline.py` (`score_window`) |
| Dedupe (new bug) | Cross-run dedupe read `highlights/<match>.dedupe_history.yaml`, but **nothing ever wrote it**, so re-runs could re-pick the same moments. Now the orchestrator records exported windows (`record_exported_windows`) and discovery filters against them. | `pipeline.py`, `orchestrator.py` |
| C11 | Clip length comes from one source: `clip_selection.output_min/max_duration`. The editor's proposal ceiling is that max + 2×`alignment_max_boundary_shift`, not a hard-coded +6. Dead keys were deleted: `highlight.{use_ai_refinement, audio_energy_threshold, max_duration, merge_gap, max_clips, fast_speech_wpm, silence_penalty_seconds}`, `clip_selection.{enabled, use_llm_arbiter, min_quality, min_selected, prefer_source_match, source_match_min_candidates, editorial.enabled}`, and 13 `seo.*` keys including `vidiq`. | `config.yaml` |
| Empty run | Zero publishable candidates is an honest `empty` run. `editorial_target` fails only when drafts were selected but none exported. | `orchestrator.py` |
| Dry run | It now exercises the LLM SEO path and fails if any clip falls back to a template. Its acceptance checks were keyed on the deleted `editorial.enabled` key and were re-enabled. The class-level provider rate limiter is reset per sandbox. | `dry_run.py` |

**Measured (read-only discovery on 3 real transcripts, no LLM):** 1,878–2,503 cricket windows reduce to 58–60 diverse candidates per stream. Score p10/p50/p90 is 26/47/68 with audio, and 19/32/41 and 19/29/41 transcript-only. The top picks are real cricket talk (bowling figures, wicket counts, scores). Discovery CPU is 100–135 s per source (see traps).
**Tests:** 1295 passed, 0 failed, 4 xfailed (face_detect excluded). About 240 tests of deleted internals were removed and 12 contract tests added (`test_seo_grounded.py`, `test_discovery_ranking.py`). `dry_run.py` OVERALL PASS.

### Pass 2 review: real-data spelling defect (2026-11-27)
**Found:** Whisper and YouTube emit Hindi in Devanagari. `to_roman` keeps the inherent vowel (क्या→kyaa, धोनी→dhonee, आउट→aauta). The lexicons and the name table held only casual spellings. On 3 real streams:
- The reaction signal matched only "wicket" and "abe" across 178 candidates, so the ranking was effectively energy + density + duration.
- The cricket gate missed romanized names. Dhoni alone occurs 108 times.
- SEO grounding would have flagged a correct "Dhoni" title as invented and routed the clip to template packaging (NEEDS_OWNER).

**Fixed:**
- `CRICKET_SPELLING_CORRECTIONS` now has romanizer spellings for the player names and cricket terms that actually occur, with counts. Look-alikes that are ordinary Hindi words were excluded by hand (bolate, kauna, andara, khaana, puraanaa). A generic fuzzy key was rejected as a trap, because schwa rules collide (puraanaa ≈ Pooran).
- The reaction, lead-in and hook lexicons carry both spellings. Too-common words (gaya, kya, no, what) count only inside phrases. "?" is no longer a hook, because `to_roman` emits it for unmapped characters.
- The seed correction regex is compiled once (`_static_corrections`).
- The editor LLM gets hints for its own section as cue ranges with the audio signals, without repeating the cue text.

**Measured after:**
- Cricket windows: 1,896→5,600, 1,878→4,060 and 2,503→3,087.
- Windows with any reaction hit: 30–62%. Hook text fires on 19–26% of openings, so it discriminates.
- Candidate duration p50: 13–19 s (it was 13–14 s).
- Discovery CPU is unchanged at 89–123 s per source while handling ~2.5× more windows.

**Tests:** 1298 passed. `dry_run.py` PASS.
**Remaining trap:** LLM proposals use `is_cricket_content(text, source_title)`, so the title can rescue a proposal. Windows use the stricter `is_cricket_window`. This leniency is deliberate for the editor, but it is two predicates for one question. Owner decision.

### Pass 3: banter policy, GPU, caption language (2026-11-27)
- **Owner policy:** a cricket stream's Shorts may be non-cricket banter or a live moment.
  The only cricket gate is now the source gate (`detect_highlights`). The per-window gate
  (`is_cricket_window` in `_build_livestream_windows`) and the per-proposal gate
  (`editorial_planner._proposal`, which let the title rescue it) are gone. This closes the
  "two predicates" trap. Window `cricket` and `cricket_density` are ranking labels only.
  The discover/review prompts now ask for banter and live moments on the same payoff bar,
  and reject stream-tech talk and inside references. The SEO prompt no longer forces cricket.
- **Discovery cost:** cricket counts are summed per thought, not re-scanned per window.
  Measured on 3 real streams: windows 24,124 / 18,044 / 20,263, discovery CPU 5 / 1 / 1 s
  (was 123 / 89 / 102 s on about 4-5x fewer windows). Top-6 picks are still mostly cricket,
  because cricket_density (15) and cricket reaction words favour it. Without audio (2 of 3
  streams) banter can only rank on text reactions. The editor LLM reads all sections, so
  banter reaches it through discovery, not through the hints.
- **GPU (Radeon AI PRO R9700, 32 GB):**
  - Before: transcribe.py picked whisper_vulkan first and its pref picked `small`, though
    `large-v3-turbo` is on disk.
  - 5 min of real Hindi audio: vulkan+small 57 s, rocm+turbo 41 s, rocm+turbo -p 2 24 s
    (-p 4 also 24 s); small garbled names.
  - Now ROCm is first and turbo leads both prefs.
  - Still on CPU: `speech_alignment` (faster-whisper medium int8; CTranslate2 has no
    ROCm on Windows), and the Shorts export (libx264: measured 2026-12-13, AMF takes 1.3 s instead of
    1.4 s for a 12 s Short at the same VMAF, with a 34 % bigger file). The long-form is encoded by AMF.
- **Caption language:** Data API and youtube-transcript-api preferred English tracks. On a
  Hindi stream that is a translation or mis-tagged ASR. Now the configured
  `transcription.language` goes first. All 3 cached real transcripts are `youtube_api`
  Hindi Devanagari with no word timings, so alignment re-times the cut ranges.
- **Open:**
  - shorts_intelligence `domain.py` marks Shorts non_cricket and drops them from training.
    Uploaded banter Shorts would then never be learned from. That is an owner decision
    (learner ownership), not changed here.
  - The banter share among the editor's picks is unmeasured until a real DeepSeek run.

### Real local run + intelligence audit (2026-11-27)
- **Run:** `automation.cli <H8OjNZ8XLbI> --skip-download --skip-transcribe --skip-instagram`
  (no upload), run_id f7b0c7c8.
  - Result: status ok, exported=2, failures=0. Layout cricket-gameplay-stadium-v1, 1080x1920,
    20.5 s and 16.6 s. QC PASS, grounded LLM titles.
  - Both picks were cricket debate (no banter chosen this time).
  - Elapsed 1,459 s, of which selection took 1,367 s:
    - DeepSeek V4 Pro "high thinking": 4 sequential calls, 253 + 174 + 186 + 75 s.
    - CPU speech alignment: about 11 min for 6 ranges.
  - Fixed alignment (config): turbo is now primary. On CPU, 30 s of audio takes medium 122 s
    vs turbo 14.5 s (8 threads made no difference). Medium failed 2 of 3 ranges.
  - Still open: `release_review.mode: auto` approved both clips with visual and listening
    "NOT CHECKED". With --upload they would publish unwatched.
- **shorts_intelligence:**
  - The selection influence is dead (A5). `apply_selection_policy` runs only at discovery,
    where every candidate is UNVERIFIED, and the policy returns 0 for UNVERIFIED.
  - Measured: applied=0 and shadow=0 for every candidate.
  - Even when applied, it has 1 active recommendation (duration under_15, effect +0.028),
    capped at 3 of 100 points, on a score the editor treats as advisory.
  - The model was last fitted 2026-08-20.
  - Value is the store: 213 Shorts and 381 real Analytics snapshots, the only evidence for
    ranking weights and duration.
  - Owner decision: delete the bridge, or use the store to fit ranking weights.

### ASR options research (2026-11-27, cheap-model web research + local measurement)
- **GPU alignment:** whisper.cpp ROCm DTW (turbo) took 11.7 s vs CPU faster-whisper turbo
  14.5 s on 30 s of audio. Word starts disagree p50 0.2 s, p90 2.1 s, with no ground truth.
  No verified Windows gfx1201 CTranslate2 build exists. Decision: alignment stays on CPU
  turbo, about 1.5 min per run.
- **Hinglish STT APIs with word timestamps (vendor-reported; no independent Hinglish WER):**
  - ElevenLabs Scribe batch: $0.20/hr plus $0.05/hr keyterms (up to 1,000 player names),
    15 h per file, words[] with start/end. Ranked first.
  - Deepgram Nova-3 `language=multi`: about $0.31/hr.
  - AssemblyAI Universal-3.5 Pro: about $0.21/hr.
  - Dropped: OpenAI gpt-4o-transcribe (no word timestamps), Sarvam Saaras (no word
    timestamps).
  - Google Chirp 3: word timestamps capped at 20 min per batch request.
  - Vendor table: Whisper large-v3 FLEURS Hindi 33.3% WER.
- **Design note:** an STT whose words carry timings can feed `speech_segments`.
  `align_candidate` then uses the "supplied" path, with no re-transcription and no
  11-minute alignment. Next step is a bake-off on the same 5 min (YouTube captions as the
  reference); it needs API keys from the owner.

### whisper.cpp is the only ASR engine (2026-11-27, branch feat/whisper-cpp-only)
- **Why:** CTranslate2 has no AMD GPU path on Windows, so faster-whisper ran only on CPU. Now
  removed from code, requirements and config (guard: `tests/test_no_faster_whisper.py`).
  `face_os/colab_*.py` still `pip install faster-whisper` in Colab text; face_os is fenced, not touched.
- **Alignment on GPU (reverses the "stays on CPU" decision above):** 5 real ranges of 10-12 s
  (3 streams), ROCm turbo: 2.7-7.5 s each, 0 zero-length and 0 overlapping words (was CPU turbo
  about 14.5 s per 30 s, medium about 122 s and failed 2 of 3 ranges). Fallback model is now
  `small` (only other ggml on disk): zero-length words in 2 of 5 ranges, so it is a weak retry.
- **Trap fixed:** the old whisper.cpp path treated each sub-word token as a word (Devanagari split
  into byte pieces with empty text). Words now come from `-ml 1 -sow` (one segment per whole word).
- **Padding artifact:** whisper.cpp pads to a 30 s window and emitted words at/after the audio end
  (zero-length at the clip end, last word stretched to the window end, e.g. 88.0 s for a 72 s
  context). They lie outside the audio, so `parse_words` drops them and clamps the last end.
  Nothing inside the audio is repaired.
- **Behaviour changes:** no automatic model download (error names the file and URL); a failed
  `transcribe()` now raises the real reason instead of silently switching engine; no per-word
  `--dtw` (t_dtw stayed -1 in a measured run, so not assumed).
- **Open (A7):** whisper.cpp heuristic word times can clump words at one instant (60 s full-source run:
  2 of 107 words zero-length, "के सामने" at 7.68 s; alignment ranges with turbo: 0 of 233 words). Alignment's
  hold/retry policy applies; rate on more sources unmeasured. Segment grouping thresholds (`GROUP_MAX_GAP_SECONDS` 0.5, `GROUP_MAX_WORDS` 25)
  are presentation-only and unmeasured. Full-source `transcribe()` on whisper.cpp with `-ml 1 -sow`
  was not run end to end on a long stream in this change.

### Still open
- Real SEO quality is unmeasured. Run once against DeepSeek on real exports and read the titles. Check whether `find_canonical_entities` misses names in context (e.g. "Arre Kohli ne"). Grounding now also accepts any spoken name part.
- Discovery cost: about 90–120 s CPU per source. The correction regex is now cached. The remaining cost is `find_canonical_entities` per growing window. Caching per thought would fix it. Not chased (trap).
- Ranking weights: calibrate against `shorts_intelligence` outcomes (A7/A9).
- C6 composition/licence: the stock library is not cleared for upload.
- `VIDEO_UPLOAD_UNKNOWN` (ambiguous insert) still has no scripted reconcile. Needs a channel lookup by title/receipt time.
- C10 test-polluted log.
- Measure real Hinglish ASR confidence and gap distributions, then revisit `MIN_MEAN_PROBABILITY=0.4` and `EDGE_GAP_SECONDS=1.5` (A7).

## C13. CRITICAL. whisper.cpp alignment drops speech, so every editorial pick dies. FIXED 2026-11-28 (zero-length words still OPEN; see fix below)
- Run: DeepSeek gave 12 good proposals (scores 70-88). 0 drafts came out. selected=0, review_candidates=0, ABORT "no approved drafts".
- **Root cause (measured):** whisper.cpp large-v3-turbo on the short alignment window (range ±3 s) **skips whole stretches of speech**, usually the opening line. Example: cues 1083-1084 ("रोहित शर्मा जैसे ही आया ना तो वो बाहुबली…") are missing from the 31.8 s window. They are present when the same audio is decoded in a 50 s window. Flags are not the cause: `-ml 1 -sow`, `-mc 0` and default context all give identical text. The window and the model are the cause.
- Effect: opening/closing anchors resolved on turbo for only 1 of 8 ranges (20-22, and that was 8.0 s, under the 10 s floor). One more (67-75) resolved, then hit a zero-length word.
- `speech_alignment.align_candidate:150` discards turbo on anchor failure and retries `small`. Boundary review is then built from **small's words** (the worse transcript). The LLM rejected 5/6 as "garbled ASR".
- This regressed with commit 20ee6b2 (whisper.cpp only). The f7b0c7c8 success used faster-whisper CPU turbo. The earlier GPU measurement checked zero-length/overlap words on 5 ranges, not content completeness.
- Secondary defects on the same path:
  - `_BOUNDARIES` prompt never states the 10-38 s bound that `_repair_boundaries:326` enforces. `_proposal` has no min-duration check, so ~11 s caption ranges tighten below 10 s and die.
  - `_recover_speech_rejections` is dead with the current config. It skips any item with a `small` attempt (always present) and only reads final-review rejections. The "garbled" rejections come from boundary review.
  - `max_alignment_candidates: 8` is cumulative across rounds. Round 2 aligned 2 of 5 new proposals. The other 3 (scores 82/78/74) were dropped with **no hold recorded** (A13).
  - The LLM works but output is zero: heuristic fallback runs only on provider error (A6: never zero).
  - Status `REVIEW_REQUIRED` with 0 review candidates. Nothing to review, and a rerun replays the cached LLM answers and speech cache, so it fails identically (A4: no exit).
- **Measured before fix (8 real ranges, RcwjmWblA-U, turbo, anchors + `alignment_issues`):**

  | Range (cues) | 3 s ctx | 8 s ctx | 15 s ctx |
  |---|---|---|---|
  | 637-644 | miss | open only | both, zero-length word |
  | 545-554 | open only | open only | open only |
  | 105-111 | open only | both, zero-length word | **clean 17.0 s** |
  | 1083-1090 | miss | open only | **clean 22.4 s** |
  | 20-22 | **clean, but 8.0 s (< 10 s floor)** | close only | miss |
  | 222-228 | miss | both, zero-length word | miss |
  | 1007-1013 | close only | close only | close only |
  | 67-75 | both, zero-length word | open only | open only |

  No width dominates. 3 s alone gives 1/8 clean anchors, 15 s alone 2/8, and 3 s then 15 s 3/8. The fix below turns those into drafts.
- **Fix 2026-11-28:**
  - `speech_alignment.alignment_plan`: the plan is primary@`alignment_context_seconds`, then primary@`alignment_retry_context_seconds` (15), then fallback@base. Every fresh step runs before editorial repair.
  - On a full miss, boundary review gets the attempt with the highest `caption_coverage`, recorded in `boundary_evidence`.
  - `_BOUNDARIES` payload/prompt now carries `duration_bounds_seconds` and `max_edge_shift_seconds`.
  - `_recover_speech_rejections` continues the plan from the last tried step (`plan=` kwarg). It is live again.
  - Budget-dropped proposals are recorded as holds.
  - Proposals that all die before final review trigger `heuristic_fallback` (owner-only, `trigger: proposals_lost_in_alignment`).
  - Status `REVIEW_REQUIRED` now means only: provider error, a fallback that also produced nothing, or only invented proposals. An editorial "nothing good" verdict with holds is `NO_PUBLISHABLE_CANDIDATES` (an honest empty run).
  - Regression tests: `tests/automation/test_alignment_plan_c13.py`.
- **Fix 2026-11-28, review pass 2 (same path):**
  - `_repair_boundaries` silently dropped every candidate that boundary review rejected or did not answer. In 64af9b5f, 5 of 6 were rejected with 1 hold recorded, and round 2 returned `cuts: []`. Each pending item now records a hold: `Boundary review rejected: <reason>` or `Boundary review returned no cut or rejection`, with `cue_range` (A13).
  - The `_BOUNDARIES` prompt was a second content gate (A1) with cricket-only framing. It rejected banter as "off-topic social media/dance, no clear cricket setup/payoff", which contradicts `_DISCOVER`/`_REVIEW`. It is now a cut edit only: it rejects only when no span meets the word/duration/shift rules, and it must answer every candidate. The prompt change invalidates the cached boundary answers for this source.
  - `transcribe_range`: ffmpeg `CalledProcessError`/`TimeoutExpired` are `SubprocessError`, not RuntimeError/OSError. Every handler missed them, so one bad range aborted stage 3-5 for the whole run (A2). They are now re-raised as RuntimeError with the stderr tail, which makes them a per-proposal hold.
  - Regression tests were added to `tests/automation/test_alignment_plan_c13.py`.
- **Still OPEN:**
  - Zero-length words (whisper.cpp heuristic timing) inside anchored spans hold 3 of 8 ranges as "Invalid word timestamp". The no-repair policy is unchanged. Next options: measure `--dtw large.v3.turbo` or a VAD model on these ranges (A7).
  - `export.py:1938` (cue-only input) still transcribes at `alignment_context_seconds` (2 s, narrower than alignment's 3 s base, no 15 s retry). It also re-runs `alignment_issues` on already-aligned segments (A1 re-check).
  - Budget exhaustion in round 2 (`Editorial provider-call budget exhausted`) is treated as a provider error, so fallback runs with `trigger: provider_error` after round 1 was already judged.
  - `lost` also fires when boundary review rejected everything, so the fallback trigger label says `proposals_lost_in_alignment` for those.
  - The 15 s value comes from one source. Re-measure on 2 more streams.

## C14. HIGH. DeepSeek credits exhausted; every LLM stage now runs on local Qwen4-35B-A3B. CHANGED 2026-12-06
- `ai.provider: local`, `ai.model: qwen4-35b-a3b` via llama-swap (`http://127.0.0.1:8081/v1`). `ai.fallback_providers: []` so an empty DeepSeek balance never burns a failed call per request. Captions (`export.captions.model`) use the same local model; `caption_hinglish` routes any non-`deepseek-*` model to llama-swap with thinking off.
- Strict JSON on local: llama.cpp grammar via `response_format: json_object`; thinking goes to `reasoning_content` and counts against `max_tokens`. `reasoning_effort` is DeepSeek-only and is not sent; an explicit effort turns `enable_thinking` on.
- llama-server reports the GGUF path as `model`, so the caption model check accepts a `.gguf` path on the local route and records it in evidence.
- Measured: cold load + 527-token JSON answer 25 s, ~86 tok/s decode; Roman Hindi of a short Devanagari line correct with thinking off.
- **Unmeasured (OPEN):** editorial quality vs DeepSeek V4 Pro on real streams (discovery/boundary/final review), prefill time for a 180k-char Devanagari transcript section (timeout raised to 1200 s for this), Roman-Hindi accuracy at clip scale, and SEO title quality. Judge the first real run's proposals and holds before trusting unattended uploads.
- **First real local runs, 2026-12-06** (no upload, `--skip-download --skip-transcribe`):
  - `VG3Egu-Ip5Y` (run 0c8e1325, the Siraj T20-squad stream; DeepSeek had returned 402): 633 s total. Discovery over the whole transcript took 258 s (prefill-bound), the other four LLM calls 6–43 s each. 2 exported. No timeouts, every JSON answer valid.
  - `Iv07M7UbJwg` (run 775955d9, DeepSeek baseline exists): 600 s total, discovery 232 s, 2 exported.
  - **Picks:** across both streams, 4 local exports. One cricket take (Bumrah: "jitne bure din…"), one personal cricket anecdote, and two non-cricket banter clips (girlfriend, grandfather's exam). DeepSeek on `Iv07M7UbJwg` exported one cricket prediction and one AI-girlfriend banter clip. Neither model prefers the content that converts (explainer/star-news); the prompts do not ask for it (P1).
  - **Model judgement looked sound** given its input: specific reasons, and it reserved or rejected weak candidates with stated causes. Roman-Hindi captions are faithful to their input, with uncertain words flagged.
- **Root cause found, not the model:** review and captions read whisper.cpp alignment text, which is much worse than the YouTube transcript for the same range.
  - The stream's best on-topic hot take (YouTube text ends "…यह बंदा आ कैसे गया टीम में?") was rejected as "ends mid-sentence" because whisper wrote "…यहबंदाहांकैसेटीम".
  - Clip 1's burned captions read "chaar aur mein short run" (the YouTube transcript has "चार ओवर में 64 रन").
  - **FIXED 2026-12-06 (P2):** review and captions read the transcript text; whisper gives word timing only. See "Transcript text fix" below.
- **FIXED, swallowed speech:** one whisper word "भी" spanned 16.8 s (1574.3–1591.1) and hid the whole Zaheer/Ross Taylor example. `alignment_issues` did not see it, so the single attempt passed and the clip exported with 17 s of missing captions.
  - Measured over 187 cached attempts (15,229 words): p99 word 2.12 s; 56 words > 5 s; 41 > 8 s (hallucinated repeats such as "केलेगागागा…").
  - The fix: `MAX_WORD_SECONDS = 5.0` is now a cut-integrity issue. The existing alignment plan retries (wide context, then the fallback model); if every attempt fails, the existing hold and replacement path runs. This is not a new gate (A1).
  - The ASR still swallows speech often on these streams: both attempts on the Siraj explainer range had a 13–15 s word.
- **Transcript text fix, 2026-12-06** (owner: "local LLM for everything; YouTube transcript first, whisper the backup"):
  - **Source order** (`transcript.fetch`): youtube_api, then the timedtext api, then vtt, and only then local whisper.cpp. The spelling pass now also runs on the `youtube_api` route; it was skipped there before.
  - **Name fix on the local LLM** (`automation/transcript_fix.py`, `transcription.llm_name_fix: true`): the model returns only lines it would change; each change must keep numbers, script and word count, and every changed word must be a sound-alike (romanised letters >= 0.75 alike). Temperature 0, thinking off, 100-line chunks; two failed chunks in a row stop the pass, which never blocks the run. Applied and rejected changes are stored with the transcript. The whisper-only path (`transcribe.py`) uses the same local fix.
    - The 0.75 threshold comes from 10 hand-labelled Devanagari pairs (fixes 0.83-0.94, wrong-person swaps 0.31-0.67). Small sample (A7): re-measure from the stored counts.
    - Measured on VG3Egu-Ip5Y (55 min): 14 applied in 22 s, 13 judged right. One harmful fix passed: "ब्रार" -> "बर". Temperature 0 so a rerun gives the same fixes.
  - **Text vs timing** (`automation/transcript_words.py`): the transcript words inside a cut are timed by spreading the ASR span over their letters (measured 0.052 s per letter on these streams). `edit.json` keeps `text` = the retained ASR words (the dry-run contract) and adds `display_text` = the transcript text; captions and final review use the transcript text, marked `text_source`.
  - **Review cache evidence:** final review shows transcript text, which an ASR re-decode does not change, so a re-decoded cut reused its old attestation. `_Requests.ask(..., evidence=)` now keys on the retained ASR scripts without sending them; a changed script gets a fresh review.

---

## Fix log 2026-12-07: junk removal (Phase 1)
- **Evidence:** AST import reachability from the real entry points, dead-config grep, theatre-telemetry check (A5/A11).
- **Removed modules:** `automation/{colab,kaggle,env,worker,packaging_design}.py`, `automation/providers/`, `automation/memory/`,
  `automation/instagram/integration.py`, `seo/analytics.Analytics`, the `Orchestrator` class and stage 9a/9d,
  `utils/{face_restore,ocr}.py`, root `worker.py`, `video_analyzer.py`, `prompts.py`, with their tests and 2 locked xfails.
- **Removed CLI flags:** `--dry-run`, `--override`, `--override-clip-id`, `--memory-report`, `--status` (each printed a fixed string or wrote to a store lost at exit).
- **Removed dead config:** 21 keys and 2 whole sections (`upload_schedule.prime_time`, `testing`), no value changes (parsed diff).
- **Repair found by the dry run:** `post_edit._duration` parsed bare ffprobe text; it now reads JSON, which also works under the dry-run stub. Before this, stage 9 Long-form failed in the dry run.
- **Guard:** `tests/test_removed_junk.py` fails if a removed path returns or any `*.py` imports a removed module.
- **North star unchanged** (deleting code does not ship Shorts): funnel `mp4=41 meta=15 review=15 receipts=2 seo_failed=1`.
- **Still open, owner decision:** D5 in the plan (default composition = C6). D4: the Instagram code stays (owner, 2026-12-13). D1–D3 (CUDA premium stack, `--mode` enhancement, hook overlay + its A5 audit) deleted 2026-12-07.

## Fix log 2026-12-07: Phase 1b bug hunt

Evidence: one read-only agent over the pipeline and the Phase 1 diff; every finding re-read against the code. Details: git history of `docs/PIPELINE_CLEANUP_PLAN-2026-12.md`, Phase 1b.
- **C7 re-opened and fixed.** `--source-scoped` (always on in `run_pipeline.bat`) narrowed `occupied_publish_times` to one stream's folder, so two streams stacked at 19:00. `source_runtime` now keeps `paths.shorts_root`; scheduling reads reservations from it. The Thursday shift ran after the collision filter and produced duplicate `publish_at`; `avoid_days` is now `skip_days` inside `scheduler.generate_schedule`, `automation/scheduling.py` and dead `priority_days` deleted.
- **In-pipeline editing never shipped an effect.** The `alimiter` sample-peak limit let SFX reach −0.08 dBTP after AAC (QC ceiling −1 dBTP), so `finish_clip` failed QC and threw away the pause trim too. Now a 4× oversampled limiter (measured −3.17 dBTP, QC PASS on a real clip) and a trim-only fallback when effects fail.
- **Smaller:** finish timeline returned after replace (B4); long-form keyed per file for QUICK runs + atomic write (B5); dead `quality_score` slot ranking removed (B6, A5); UTF-8 config reads (B7); `_duration` carries the ffprobe error (B8, A13); `_qc.json` refreshed after finishing (B9).
- **Guard:** `tests/automation/test_phase1b_fixes.py` (7 tests). Tests 1269 passed + 2 xfail; `dry_run.py` PASS.
- **North star unchanged:** funnel `mp4=41 meta=15 review=15 receipts=2 seo_failed=1`. B1 is the first fix in this pass that changes what a published Short looks like.

## C15. HIGH. The local LLM was down, so a run burned download time and ended in heuristic drafts. FIXED 2026-12-09
- **Seen:** run 830d6e5a (`g2iKhLks4Hc`) printed "Transcript name fix: chunk N failed: Connection error" and "Editorial decision unavailable: APIConnectionError". The result was NO OUTPUT / HEURISTIC_DRAFTS after 146 s of download.
- **Root cause, not the model:** llama-swap was not running. Nothing listened on 8081, and its log stopped at 19:44 while the run started at 19:45. `ai.fallback_providers: []` (C14), and nothing checked the server before the run.
- **Fix:** `utils/local_llm.py`.
  - `ensure_ready` runs in `orchestrator.run` before download. It starts llama-swap with `ai.local_autostart_script` and waits up to `ai.local_autostart_wait_seconds`. If the server or the configured model is still missing, it aborts with `[ABORT] local LLM: …` and the fix.
  - `release` runs in `_report_run`'s `finally`, so it covers every exit including crashes. With `ai.local_autostop: started` it stops llama-swap and orphaned llama-server only when this run started them; `always` and `never` are the other modes.
  - The script runs with no pipes: a detached child that inherits a stdout pipe made `capture_output` hang forever on Windows.
- **Measured on this machine:** the server was stopped, autostart answered in about 4.4 s, `release` stopped it, and 0 llama processes were left. A real Qwen4 generation after autostart was NOT RUN.
- **Guard:** `tests/test_local_llm.py` (13). `tests/conftest.py` and `dry_run.py` stub the preflight.

## Fix log 2026-12-12: review of the in-pipeline-editing changes
- Table with evidence and root cause: `docs/research/2026-12-12-realrun-findings.md`, last section.
- **Whole-clip losses removed (A2):** long words in pop captions; a B-roll card that fails QC; malformed `uncertain` fields.
- **Evidence that lied (A5/A13):** ranker sharpness was always 0; cover `frame_t` was up to 4.9 s off; `broll: rendered` on a clip without the card; long-form loudness showed the input only.
- **Single LLM slot:** edit plan and captions now queue in `utils/llm_gate.py` beside SEO. A new local call that can overlap the SEO threads must use `stage_scope` or `stage_slot`.
- **No gate added.** North star not moved by this session: no real run, no upload.

## Fix log 2026-12-12: covers rebuilt as five cutout templates
- **Why:** owner rejected the blur-melt covers (pink, hair/face cut, visible chest edge) and sent a reference sheet to keep as templates.
- **Change:** `automation/thumbs/cutout.py` + five files in `templates/`; old shock/verdict/funny/hottake and the unused 16:9 layouts are gone. No new hold: a bad cutout moves to the next frame, a title that does not fit moves to the next template, reasons go to `_cover_rank.json["skipped"]`, and C8 still lets the Short upload without a cover.
- **Metrics that lied (A5):** `ocr_similarity` now reads only the title lines (newsprint letters scored 0.38 for a readable title); `face_sharpness` leaves out the chin, where a template's own edges counted as sharpness.
- **Dependency:** `selfie_multiclass_256x256.tflite` in the repo root (missing file = named CoverError per clip).
- **North star:** not moved: no run, no upload, no new receipt. No CTR evidence for any template yet.

## Fix log 2026-12-12: cuts checked at the join, marker look
- **Cuts:** `automation/clean_cuts.py` places joins in real silence and writes a `cut_check` (start, end, every join) into `_finish.json`; `tools/cut_report.py` makes a contact sheet per clip. A REVIEW verdict is evidence for the owner, not a hold (A1).
- **Look:** owner rejected the pop captions, the large emoji and the yellow/black/navy colours. Default is now `marker-royal-v1` (`automation/marker_caption.py`); the emoji is small and centred on the frame's lower edge; no boom, zoom or shake; an effect moves away from a cut.
- **Still open:** the ASR mishears words and the captions print them ("VAS" for bas, "JATA" for zyada, "Polter" for Walter). Any fix must be measured on real clips and must not invent words.
- **Still open:** real clip a2 starts in the middle of a sound; the check reports it, the cut does not repair it.
- **North star:** not moved. No upload, no new receipt.

## Fix log 2026-12-12: four review findings closed, face_os on the skip list
- **Last word with zero length** (`word_timing.refine`): a word heard after the last sound was placed at the end of the file. It now stays on that sound, and every word keeps 40 ms.
- **Lead silence** (`clean_cuts.LEAD`): 0.3-0.45 s of silence at the start used to stay; the limit is now 0.3 s.
- **The check never measured a "shot change"** (A5): it only looked at the shot length. `clean_cuts.reframed` now compares the two pictures. On real clip a1 with the zoom switched off it says "jump cut without a new shot size at 6.1s"; with the zoom on it passes.
- **Face position sampled once, at mid-clip:** now the median of 3 pictures per shot (`clean_cuts.shots`), shared by Shorts and long-form.
- **Evidence:** 4 real segments trimmed and checked, effects and LLM off: 5 shot changes and 1 match cut, no join flagged. Two of the four were flagged for starting inside a sound (a2, and one range picked by hand).
- **face_os:** the root `conftest.py` never collects it; `RUN_FACE_OS_TESTS=1` turns it on for work on face_os itself.
- **Still open:** real clip a2 starts in the middle of a sound (the cut does not repair it); captions print misheard words.
- **North star:** not moved. No upload, no new receipt.

## Fix log 2026-12-12: one lost clip and 13 minutes of Whisper (real run 41de83aa, OKbKAHzigC4)
- **Clip 1 lost** ("Centred layout requires intact source-word alignment"): the transcript word "जॉर्जी" matched the ASR
  pieces "जोर" and "जी" on both sides of a silence and became one word of 5.4 s. A word now keeps only the ASR piece that
  matched most of it (`transcript_words._spoken_span`), and a retimed transcript that still has alignment issues falls back
  to the ASR words instead of failing the clip (`export.py`). Checked on that run's saved data; the clip was not exported again.
- **Whisper starved by the loaded LLM:** 13 alignment calls took 13 min 14 s of a 33 min run. Same audio: 25.7 s with Qwen4
  on the GPU, 10.9 s without. `local_llm.free_gpu()` unloads an idle model first and leaves a busy one alone
  (checked on the live server: loading, answering and idle). The time of a whole run is not measured yet.
- **Edit-plan prompt:** a longer prompt, an answer schema and a retry with the reasons did not beat the plain prompt on the
  eval (two seeds), so all three were taken out. A third seed of the plain prompt fell to 0.59: the eval is too noisy to
  rank small changes. Kept in code: no photo on a player's name, one retry when the answer cannot be read.
- **"MI Support Nahi":** the cover cap of three words made the model drop who and why. The cover may now have 6 words and 30
  characters, the title 60; a second LLM call reads both like a stranger and picks the clearest of each
  (`automation/seo/seo.py`). The title was also cut before its length was judged, so half a title could pass. Owner taste,
  not a measured view gain.
- **North star:** not moved by this change itself.

## Fix log 2026-12-12: four review findings on c120ea7
- **Slur filter missed other spellings** (`language_check.py`): ड़ as one codepoint (130 of 1,544 in saved transcripts), ड without
  its dot, "behen chod" as two words, "chootiya". Text and stems are now folded to one spelling. The player Chamari
  Athapaththu is no longer a slur. On 170,986 saved words the hits are the same 6 as before: nothing new is held.
- **False newspaper headlines** (`broll/newspaper.py`): a toss win showed INDIA WINS!, "Sri Lanka lag raha hai" LANKA LAGA DI!,
  "captain ... Bangladesh" KAUN HAI CAPTAIN?. On 170,225 saved words two cues are gone, both false (one a real toss line);
  the 4 real "lanka laga" lines stay. The loose cue "update" / "official" (a phone update) is still open.
- **SEO second try was the same request** (`seo/seo.py`): at temperature 0 it would be cut again. After an unreadable answer the
  next try goes without thinking. Checked with a fake client only.
- **Thinking ran greedy** (`ai.llm_gate.temperature: 0`, 2026-12-17): SEO thought at temperature 0, which the Qwen
  model card forbids (it loops); 7 of 195 local JSON calls that day hit `max_tokens`, around SEO. Now local calls get
  the card's sampling (`utils/ai_client.QWEN4_SAMPLING`, also the server defaults in `llama-swap.yaml`). Checked
  with fake clients only; the drop in cut answers is not measured on a real run yet.
- **Recovered clips skipped the slur check** (`editorial_planner._recover_speech_rejections`): now the same `require_clean` as
  the normal path. It is the existing check on a path that lacked it, not a new gate (A1).
- **Closed 2026-12-13:** the edit-plan prompt asked for up to 4 stock photos, the code keeps 2. The prompt now says 2.
- **North star:** not moved. No real run, no upload.

## Fix log 2026-12-12: long-form reaches Premiere for the first time
- **Asked for, never built:** the owner wanted long-form finished in Premiere; no code wrote anything Premiere could open and
  every local OpenCode agent was denied its tools. Now each long-form render also writes `premiere.xml`
  (`automation/longform/premiere.py`) and the agent `.opencode/agents/premiere-editor.md` may use a short list of tools.
- **Seen on the real app (Premiere 26.0):** the local Qwen4 agent pinged it and imported OKbKAHzigC4; the project it made has
  18 video clips, 36 audio clips and the right media path. `import_fcp_xml` ignores the project path: it leaves an empty
  folder there and opens `%TEMP%\premiere.prproj`, so the agent now does `save_project_as` next. A second run did
  that: saved to `output/premiere/`, read back 18 clips, 18 markers, 671.77 s, no missing media.
- **BLOCKED, not our code:** Premiere closes itself about 152 s after launch (22:42:01 to 22:44:33, 22:48:42 to 22:51:14, and most
  November runs the same, before this work existed). Its logs say no Adobe account is signed in. The likely cause is the licence
  check; not proven. No edit and no export has been made in Premiere. Exit: the owner gets a working, signed-in licence, then
  repeat import, one edit, export, check. Until then long-form ships from ffmpeg.
- **North star:** not moved. Long-form upload is not built either.

## Fix log 2026-12-13: a slur reached a caption and a long-form edit
- **Found by the first real run after the refactor** (OKbKAHzigC4, not uploaded): one Short says and shows a caste slur.
  Every check passed: the transcript cue with the slur overlaps the cut in time but was not a chosen cue, and Whisper misheard the word.
  Captions are written from the transcript words of the final cut, and nothing read that text.
- **Repair** (`editorial_planner._drop_banned_text`): the existing `require_clean` now reads that text, on the normal, the recovered
  and the fallback path. Not a new gate (A1). On the run's 3 saved cuts it leaves out exactly that one.
- **Same slur in the long-form edit of 2026-12-12:** it was made before the word check, and each later run kept it as "exists".
  `stages/finish._longform_slur` reads the saved plan again; such an edit stays on disk and a new one is made.
- **Rule:** check the text that is published, not only the text it was chosen from. A new check must also read results already on disk.
- **North star:** not moved. No upload.
- **FIXED: the long-form could say an abuse that the captions leave out.** Second real run of 2026-12-13 (edit `20261213_152139`,
  not uploaded): the text check passed, but Whisper hears "chutiyon" at 244.9 s (source 2686.5 s). The YouTube cue there is
  "फिर यह को लेके": YouTube drops the word and leaves no mark, so no check on captions can find it. Heard in 3 of 3 large-v3-turbo
  passes; `small` writes "चुत्यों", which the word list does not match either. Shorts are safer: their cut is also read by Whisper.
  Fix: `automation/longform/audio_check.py` listens to every part while it is rendered: 2 passes, then up to 3 rounds over the
  speech no pass wrote words for (unheard: 66.7 s after the passes, 1.6 s at the end). The whole sentence is cut, the part is
  encoded and heard again. It found a second abuse nobody knew of ("Gurnoor Brar aur Gill"). Edit `20261213_184500`: both gone.
  `render.json` -> `audio_check` is the evidence; when Whisper cannot listen, there is no long-form.

## Review 2026-12-23: open bugs of B1-B22 (B1, B4, B22 fixed 2026-12-24; B2, B3, B5-B10, B12, B13, B15, B16 fixed 2026-12-25)
Steps to reproduce, smallest fix and test for each: `docs/REVIEW-2026-12-23.md`. Delete a line here when its bug is fixed.
Tests of the fixes: `tests/automation/test_review_2026_12_23.py`, one per bug. None of them has been seen in a real run yet.
- Open, all LOW: B11 (`--sample-minutes`), B14 (source replaced without `--source-scoped`), B17-B21. The audio read in
  `clip_selection/pipeline.py` (`_read_audio_rms`) still has no timeout (the rest of B13 is fixed).
