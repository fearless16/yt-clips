# Real local run 2026-12-12 (Qwen4, no upload) — findings

Command: `python -m automation.cli https://www.youtube.com/watch?v=g2iKhLks4Hc --skip-download --skip-instagram --source-scoped --json-logs`
(no `--upload/--sync/--schedule`; mode logged "LOCAL / NO YOUTUBE UPLOAD"). Temporarily `thumbnail.engine: thumbs-v1` and
`export.finish.broll.enabled: true`; config restored afterwards (backup was `%LOCALAPPDATA%\Temp\config.yaml.pre-realrun`).
Log: `output/realrun/run.log`. Output batch: `shorts/g2iKhLks4Hc/2026-12-12_074355_442b8c17/`.

Result: status=partial, 809 s, 60 candidates, 2 selected, 1 exported, 0 uploaded. Gates before the run: pytest 1312 passed / 2 xfailed, dry_run PASS.

## What worked (verified from files)
- clip2: `_finish.json` status finished; broll `rendered` (quote card, numbers []); `_qc.json` PASS 17.58 s; ranker-v1 chose v01
  (tie 0.80423 v01 vs v03, broken by variant_id); `llm_gate` evidence (seed 994868617, temperature 0, 2 requests).
- Cover: sharp host frame, centred gradient title, no dark empty band (viewed `clip2_thumb.jpg`).

## Defects found (none fixed yet; fix in this order)
1. **clip1 held: `Invalid Roman caption word`** (`automation/caption_hinglish.py:98-101`). One Qwen4 "roman" token failing the strict
   regex / >5 words fails the whole clip (A2 batch-poisoning shape). Not touched by this session's agents. Needs: log the offending
   token + raw LLM entry, retry that ONE word (or whole chunk) once, then fall back to the source token; never fail the clip.
2. **Junk title/cover text on clip2**: title `treda nyooज़ beeseeaaee ऑphishiyalee kliyarda a player treda`, cover_text `treda nyooज़`.
   English words said in Hindi ASR ("trade news", "BCCI official") are phonetically transliterated, and Devanagari characters leak
   into the Roman text. SEO also fell back to template packaging because "names not said in the clip or source" (bangladesh, gujarat titans).
   Needs: cover_text must be Roman-only (reject any non-ASCII letter), prefer the transcript's own English tokens, validate with code.
3. Cover face crop is tight (face fills the frame): consider a lower `max_upscale`/larger `source_bottom_margin` only after measuring.
4. Agent A: `thumbs-v1` stays opt-in because dry_run needs a stub for `automation.thumbs.engine.build_covers` (dry_run.py edit not done).
5. NOT VERIFIED: card on a real Short viewed in motion; 16:9 cover output; `thumbs-v1` + broll as defaults; whisper/GPU overlap (never enabled).
6. Ranker weights are UNCALIBRATED; 0 owner-labelled pairs, so the 0.7 first-switch gate is not met.
7. Premiere pack config (`PREMIERE_MCP_TOOL_PACKS`, `premiere-editor` agent) is documented in `premiere-longform-finishing` but NOT applied.

## Run 3 (after fixes) - 2026-12-12, run_id 379ece95

Local only, no upload, --skip-instagram, thumbs-v1 + broll temporarily on (config restored after).
Result: status=ok, exported=2, failures=0, 200 s (selection cached from run 2). Both clips delivery-QC PASS
(-16.25 / -15.97 LUFS, TP -3.4 dBTP). Titles/cover text Roman-only.

Defects found and fixed this session (run 1 -> run 3):
1. `caption_hinglish.py`: one invalid Qwen4 roman token failed the clip. Now per-word repair from source,
   evidence `repaired_words`; structural errors retry once then fail closed.
2. `utils/devanagari.py`: precomposed nukta letters / ऑ leaked Devanagari; nukta dropped the vowel. Fixed, plus
   `to_display_roman` loanword lexicon; `seo.py` template + `normalise()` guarantee Roman-only title/cover.
3. `gameplay_export.source_audio_filter`: two-pass loudnorm fell into dynamic mode on quiet sources
   (-27.8 LUFS source delivered -12.6 LUFS, QC FAIL). Now measured gain + limiter + verify pass, fail closed.
4. `dry_run.py` stubs `automation.thumbs.engine.build_covers` (dry run passes in legacy and thumbs-v1).

Still open: cover title sits in the lower third (owner asked centre); frame is upscaled/soft on clip1;
ranker weights uncalibrated (0 owner labels); thumbs-v1/broll still opt-in; long-form loudness changed by
the shared function and not re-measured; Premiere pack config not applied; spec waves 2b-2f not built.

## Code review of the uncommitted changes + root-cause fixes - 2026-12-12 (later session)

Every defect was reproduced before it was fixed; each fix has a regression test. No pipeline run, commit or upload.

| # | Defect (how it was shown) | Root-cause fix |
|---|---|---|
| a | Fallback Roman spelling wrong for common words (वनडे, बल्लेबाज, nasal after inherent "a") | `utils/devanagari.py` vowel rules + two loanwords |
| b | `caption_hinglish` fallback used the raw transliteration, not the display one | `_fallback_roman` uses `to_display_roman` |
| c | A good model word was thrown away because its `uncertain`/`reason` fields were malformed | `_word_problem` judges the word only; `_word_evidence` keeps the flag |
| e | Pop caption: "championships", "announcement", "international cricket" failed the browser bounds, which fails the whole clip | `pop_caption.growth`: the motion shrinks, never the type; all states checked by geometry and in Chromium |
| f | `llm_gate` covered SEO only, so edit-plan and caption timeouts counted SEO queue time | `stage_scope` / `stage_slot`, used by both callers, same `ai.llm_gate.enabled` switch |
| g | A B-roll card render that failed QC dropped ALL effects, and evidence still said `rendered` | `post_edit`: with card, then without; each attempt is render + QC; reason recorded |
| i | Cover = giant face or cropped card with an empty red band | new `blend` layout, below |
| j | Cover frames were half a grid step later than their recorded time (0.4-4.9 s, colour-ramp video) | `fps=...:start_time=0:round=up` |
| k | Long-form `render.json` kept only the input loudness | the full verified evidence is kept |
| m | Ranker sharpness always scored 0 (engine sent 0.5, norm is 1.0-3.0) | engine measures the ranker's own metric on the PNG |
| n | Ranker installed a half-closed-eyes frame on a 0.004 score lead | near-tie (0.02) goes to the better host frame |
| o | Score header bar leaked into the cover corner (panel ends 167 px past its last detected word) | `overlay_side_margin`, a share of the source width |

**New cover (owner brief 2026-12-12):** one stream frame, sharp face at natural size, its own blur at the bottom, wrapped
equal-width title with an accent key line. `thumbnail.engine` is now `thumbs-v1` by default (was `legacy`).
Real covers built from the stream for clip1 and clip2 and viewed at full and feed size: upscale 0.69x and 0.70x
(clip1 was 1.13x), OCR at 270x480 = 0.95-1.0 on all 6 variants.

Closes from the lists above: crop too tight, title in the lower third, soft clip1 frame, thumbs-v1 opt-in, long-form
loudness not re-measured (29 real segments: -16.0 to -16.29 LUFS, TP <= -1.32 dBTP).

Still open: a word wider than the card at full type size still fails the clip (existing policy: never shrink or drop a
word); ranker weights uncalibrated (0 owner labels); broll still opt-in; Premiere pack config not applied; the gated
edit plan was tested with a fake model only (llama-swap was not running) - the next real run is the check.

Gates after the fixes: pytest 1355 passed / 2 xfailed, `dry_run.py` PASS. Funnel on disk:
`mp4=24 meta=21 review=21 receipts=4 (all COMPLETE) seo_failed=0`; this session added none of them.

**Cover redesign, second round (owner reference sheet, 2026-12-12):** the blur-melt cover above is replaced. The host is cut
out of the stream frame and placed in one of five templates (glow, burst, neon, newspaper, poster); 16:9 layouts were
removed (nothing used them). Checked with the real engine on 4 clips of `g2iKhLks4Hc` (12 covers, ~30 s per clip, upscale
0.69x, chat-free, host matched), viewed at full and feed size. Found and fixed on the way: the OCR metric read the newsprint
as title text; the burst's spikes inflated `face_sharpness`, so burst always won; a seam where the source frame ends.
Open: ranker weights still have 0 owner labels; frames where the host looks down at chat can still win.

Gates after the cover redesign: pytest 1379 passed / 2 xfailed, `dry_run.py` PASS. Installed on the 4 test clips: burst 3, neon 1.

## Cut quality and the marker look - 2026-12-12 (last session)
Seven real clips from earlier runs (a1 a2 b2 c1 d1 d2 v2) are re-edited with the pipeline's own code
(`output/cuts_b`, local only). Viewed so far on the final look: a1 (PASS, 1 join, hidden by a shot change) and
a2 (REVIEW: starts in the middle of a sound; 2 joins, both hidden by a shot change). Misheard words remain the most
visible defect: the captions show what whisper.cpp heard. See the cancer-register entry of the same date.

## Four review findings closed - 2026-12-12
Zero-length last word, lead silence over 0.3 s, shot changes the cut check never measured, and one face sample per clip.
Each has a regression test; details and the real-clip evidence are in the cancer register, same date.
Still open: clip a2 starts in the middle of a sound; misheard words in captions; no clip has been made end to end on this code.
