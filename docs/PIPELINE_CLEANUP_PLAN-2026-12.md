# Pipeline cleanup and quality plan (2026-12-07)

Owner request: review the whole automation pipeline (not `face_os/`), remove junk,
refactor where it pays, and prefer quality over quantity so every Short and the
long-form edit are the best the stream offers.

Scope fence: `face_os/`, its tests, `face_os_config.yaml`, `lock/unlock_architecture.sh`,
`tools/run_face_os_clip_metrics.py`, `reports/face_os_*` are **not touched**.
Defects and measurements stay in
`.claude/skills/shorts-automation-guardrails/references/cancer-register.md` (A8: this
file is the owner-requested plan; it supersedes the cleanup half of
`docs/archive/REPOSITORY_CLEANUP_20261104.md`, which declined these removals pending an owner
decision — this request is that decision).

North star (guardrails §1): Shorts with a `*_delivery.json` COMPLETE receipt, then
engaged views / average % viewed from `shorts_intelligence`. Deleting code does not move
it by itself; it removes places where bugs and false "status=ok" can hide.

Funnel on disk at plan time: `mp4=41 meta=15 review=15 receipts=2 seo_failed=1`.

---

## How "junk" was decided (evidence, not taste)

1. **Import reachability.** AST walk (lazy imports, `import_module`, patch strings) from
   the real entry points: `automation.cli`, `automation.release_review`,
   `automation.longform`, `shorts_intelligence`, `utils.token_refresh`, `setup_auth`.
   A module only reachable from its own test is dead code.
2. **Theatre telemetry (A5).** Computed or recorded, never branched on.
3. **Dead config (A11).** Key never read by non-test, non-dry-run code (grep incl. f-strings).
4. **Broken entry points.** Code that calls files which no longer exist.

---

## Phase 1 — Remove junk (no behaviour change) · DONE in this pass

| Item | Evidence | Action |
|---|---|---|
| `automation/colab.py`, `automation/kaggle.py`, `automation/env.py` | Unreachable; Colab/Kaggle era; pipeline runs on a local AMD box | Delete + their tests |
| `automation/worker.py` (`ParallelPool`) | Unreachable; export uses its own `ThreadPoolExecutor` | Delete + tests |
| root `worker.py` | Calls `pipeline.py`, which does not exist; `--report` duplicates `python -m shorts_intelligence status` | Delete + test |
| `automation/providers/router.py`, `fallback_policy.py` | Only their own tests import them (architecture map §4.3) | Delete + tests |
| `automation/providers/provider_health.py` + `_PROVIDER_HEALTH` | Written to the log only; nothing branches on it (A5) | Delete, remove call sites |
| `automation/memory/` (`DecisionStore`, `memtrack`, `feedback_schema`, `event_models`) + `seo/analytics.Analytics` | In-memory store, lost at exit; stage 9a logs a summary at DEBUG; nothing reads it (A5). `shorts_intelligence` is the only learner (AGENTS.md) | Delete; keep the two real functions in `seo/analytics.py` (canonical sync + status) |
| `Orchestrator` class, `_STAGES`, `_STAGE_EVENT_MAP` | Decorative skeleton `run()` never uses (architecture map §0.1) | Delete |
| CLI `--override`, `--memory-report`, `--status`, `--dry-run` | Print a fixed string (`"Memory: OK"`, `"Pipeline: idle"`) or record into a store that is discarded at exit | Delete flags |
| `automation/packaging_design.py` | Pilot proof compositor, never called by export | Delete + tests |
| `automation/instagram/integration.py` | `publish_everywhere` is never called; Instagram fan-out lives in `export.py` | Delete + its tests |
| `utils/face_restore.py` | Unreachable, no tests (CodeFormer/GFPGAN, CUDA) | Delete |
| `utils/ocr.py` | Only its test imports it | Delete + test |
| `video_analyzer.py` | Only its test imports it; that test carries 2 locked xfails in `conftest.py` | Delete + test + xfail entries |
| `prompts.py` | "Compatibility interfaces, not evidence that a call ran"; runtime prompts live next to their code (`seo.py`, `editorial_planner.py`) | Delete; drop the dry-run "templates present" check (it checked dead strings) |
| Dead config keys | `premium.frame_interpolation`, `layout.facecam_output_height`, `layout.gameplay_output_height`, `export.variable_speed_aggressive`, `export.encoder`, `export.crop_smooth_factor`, `youtube.upload_enabled`, `youtube.niche`, `upload_schedule.prime_time.*`, `quality.{silence_threshold_db,min_silence_duration,slow_wpm_threshold,frame_sample_count,solo_preference_weight}`, `testing.*`, `ai.system_prompt`, `instagram.{api_flavor,token_file,host_provider,caption_target_chars,hashtags_count,max_posts_per_day}`, `paths.logs` | Delete (each grepped; `thumbnail_*_timeout_seconds` are read via f-string and stay) |
| Root plan sprawl (C12/A8) | `AUDIT_SHORTS_SEO.md` (VidIQ, removed), `AUTOMATION_RECOVERY_STRATEGY.md`, `CLIP_CUTTING_REACH_REVIEW.md`, `EDITORIAL_QUALITY_PLAN.md` — all pre-rewrite, contradict current code | Move to `docs/archive/` |
| Stale README sections | Reference removed modules | Fix references |

Kept on purpose: `automation/caption_review.py` (owner listening tool),
`automation/seo/analytics_report.py` (HTML view of real outcomes), `tools/*` (owner tools),
`shorts_intelligence/reporting.py`.

**Done when:** unit tests + `dry_run.py` green; no production import of a deleted module
(`git grep`); funnel numbers unchanged.

---

## Phase 1b — Bugs found after the cleanup · DONE (B10 recorded only)

Read-only bug hunt over the pipeline + the Phase 1 diff (one parallel agent, every finding
re-read against the code before it was accepted). The cleanup itself introduced no
regression (AST import scan, removed-config-key grep, removed-flag grep over `.bat`/docs all
clean); these are older defects that tests do not catch. Each fix is the smallest change
plus a regression test.

| # | Where | Bug → effect on the published Short | Fix |
|---|---|---|---|
| [x] B1 | `effects_layer.build_command` + `post_edit.finish_clip` | `alimiter` caps sample peak, not true peak: effects render measured −0.08 dBTP vs the −1 dBTP QC ceiling, so finishing fails QC and **both** the effects and the pause trim are thrown away. In-pipeline editing silently ships the plain render. | True-peak-safe end of the mix (lower ceiling + 4× oversampled limiter); when the effects render fails QC, fall back to the trim-only file instead of nothing |
| [x] B2 | `orchestrator` stage 8 + `source_runtime` | `--source-scoped` (always on via `run_pipeline.bat`) rewrites `paths.shorts` to one stream, so `occupied_publish_times` cannot see other streams' reserved slots → two streams' Shorts stack at 19:00 (C7 re-opened) | `source_runtime` keeps `paths.shorts_root`; scheduling reads reservations from the root |
| [x] B3 | `orchestrator` dead-day shift (`automation/scheduling.py`, now deleted) | Thursday slots are moved to Friday **after** the collision filter → duplicate / <1 h-apart `publish_at` | Skip `avoid_days` inside `scheduler.generate_schedule` so they never produce a slot; delete the post-hoc shift |
| [x] B4 | `post_edit.finish_clip` | A failure after `os.replace` (scratch cleanup lock, ffprobe) returns the old timeline for an already-trimmed file → `_edit.json` wrong → delivery QC quarantines the clip | Measure before replace; return the new timeline once the file is replaced; `ignore_cleanup_errors=True` |
| [x] B5 | `orchestrator` stage 9 + `longform/render.py` | Every QUICK run is keyed `youtu-be-local` → long-form made once, then "exists" for every later stream. A killed concat leaves a truncated `longform.mp4` that also counts as done | Key local sources by file fingerprint; write `longform.tmp.mp4` then rename |
| [x] B6 | `orchestrator` stage 8 `clip_scores` | Reads `quality_score`/`seo_score`, which nothing writes, with the locale codec (crashes on Devanagari, swallowed) → always empty (A5) | Delete the block; slot order = selection order (already "best first") |
| [x] B7 | `utils/config.py`, `automation/config.py` | `config.yaml` opened with the cp1252 locale codec → one Devanagari char anywhere aborts every run before stage 1 | `encoding="utf-8"` |
| [x] B8 | `post_edit._duration` | Non-zero ffprobe → `KeyError: 'format'`, stderr discarded (A13) | Raise with path + ffprobe stderr |
| [x] B9 | `gameplay_export.render_gameplay_clip` | `_qc.json` describes the pre-finish file; stale whenever `delivery_qc.enabled: false` → every finished clip held at review | Re-run `check_delivery` after a successful finish |
| — B10 | `shorts/aurora-pilot-20261102/review/packaging-v4/scripts/*.py` | Import the deleted `packaging_design` | Not pipeline code (frozen pilot evidence under `shorts/`); left as is, recorded here |

**Tightening the Phase 1 change**
- [x] T1. Guard test `test_removed_junk.py` also scans un-added files (`--untracked`) and fails if `git grep` itself errors (exit 128) instead of passing on empty output.
- [x] T2. Landed as one commit at the owner's request (Phase 1 and 1b share files: `orchestrator.py`, `post_edit.py`, `config.yaml`).

---

## Phase 2 — Bigger removals that need one owner answer · D1–D3 DONE, D4–D5 DECIDE

These are real code paths, but they cannot run on this machine or are switched off.
Removing them is ~3–4k lines. Each needs a yes/no.

- [x] **D1. CUDA/Colab "premium" stack.** `premium_analyzer.py` (1112), `premium_render.py`
      (417), `utils/super_res.py` (452), `premium.*` config. Needs CUDA (YOLOv8/GFPGAN/FILM/
      Real-ESRGAN); the box is AMD/Vulkan and `premium.enabled: false`,
      `export.super_resolution: false`. **Deleted 2026-12-07** (+ `utils/torchvision_compat.py`).
- [x] **D2. Post-render enhancement `--mode ref_grade|face_mapper`.** `ref_grade.py` (495),
      `face_mapper.py` (643), stage 6b, `enhancement.*`. Gameplay renders refuse it; only the
      portrait composition can use it, and nobody passes `--mode`. **Deleted 2026-12-07** (`--mode`, `--skip-enhancement` gone).
- [x] **D3. Hook overlay.** `export.hook_overlay.enabled: false` since the pilot ("actual
      speech opens the clip"); `hook_auditor.analyze_clip_hook` runs per clip only to feed
      that overlay (A5). Recommend **delete overlay + export-time hook audit**; hook quality
      moves to selection (Phase 3, Q1). **Deleted 2026-12-07** (+ native-res export path, `cta.mp3`).
- [ ] **D4. Instagram.** `instagram.enabled: true`, but `run_pipeline.bat` always passes
      `--skip-instagram`. ~2.3k lines + ~3k test lines. Keep (owner uses it manually) or
      remove?
- [ ] **D5. Default composition (C6).** Stadium stock-gameplay split vs portrait of own
      stream. Policy/reach risk is recorded in C6. This decides whether the portrait path
      (`frame_analyzer`, `utils/face_detect`, `portrait_*`) is the default or a fallback.

---

## Phase 3 — Quality over quantity (clip choice and edit) · NEXT

Each item names the metric it should move and how it is measured (guardrails §3, A7).
No new gates (A1): every item is a ranking score or a repair, never a new hold.

- [ ] **Q1. Hook-first selection.** Editorial `_DISCOVER`/`_REVIEW` prompts score "what does
      a cold viewer see/hear in 0–2 s", and boundaries trim to the claim (ROADMAP P1).
      *Metric:* engaged ratio (target >0.25 over the next 30 Shorts).
      *Measure first:* label hook quality on the 14 `evals/edit_plan/cases.json` Shorts, run
      the prompt A/B offline, keep it only if it wins.
- [ ] **Q2. One Short per moment, ≤2–3 per day.** Dedupe per *event* (same wicket/argument),
      not only time overlap; daily publish cap in `scheduler` (research: volume hurt, April
      4–5/week had ~500 median views vs 66–240 at 11–36/week).
      *Metric:* median views per Short.
- [ ] **Q3. Zero-length / swallowed-word holds (C13 OPEN).** A 17 s single-word span leaves one
      caption on screen for ~12 s. Detect spans >2 s with one word and re-align that range.
      *Metric:* clips with a caption card on screen >4 s = 0.
- [ ] **Q4. Measure the local LLM (C14).** One real stream end-to-end; record proposals,
      holds, timings and titles in C14 before trusting unattended uploads.
- [ ] **Q5. Calibrate thresholds (A7).** `MIN_MEAN_PROBABILITY=0.4`, `EDGE_GAP_SECONDS=1.5`,
      discovery weights: record p10/p50/p90 on ≥3 real sources, then set.
- [ ] **Q6. Retire `avoid_days`/`priority_days` (A9).** ~200 Shorts with ~325 median views
      cannot support a weekday rule; keep only as a tie-breaker or delete. Since B3,
      `avoid_days` is one argument (`skip_days`) of `scheduler.generate_schedule`, and
      `priority_days` is read by nothing (dead config, A11), so deleting either is a one-line change.

---

## Phase 4 — Refactor where it pays · LATER (after Phase 1–2 land)

Strangler rule (architecture map §2.4): root modules stay importable as facades because
tests and `dry_run` patch them by path. Each step must keep the dry-run output identical.

**Goal: extension without surgery.** Adding a composition, an effect kind or a stage
should mean one new entry plus one test, not edits across 4–5 modules. Rules that keep
this from turning into a framework:
- Extract an abstraction only when there are already ≥2 users of it (none of these is speculative).
- Plain data + functions (dicts / dataclasses keyed by name). No plugin discovery, entry points or base-class hierarchies.
- Each item lands alone, with the dry-run output unchanged.

Coupling measured on 2026-12-07:

| Hotspot | Evidence | Cost of extending today |
|---|---|---|
| Composition checks | `in GAMEPLAY_COMPOSITIONS` in `orchestrator.py`, `export.py`, `release_review.py`, `gameplay_export.py`; `"portrait-caption-v1"` literal ×8; `"EA Cricket 07"` ×9 | New layout = edit 5 modules |
| Effect kinds | `kind == "meme"/"stock"` ladders in `effects_layer.schedule`, `effects_layer.build_command`, `edit_plan.check_plan` | New effect = edit 3 functions in 2 files |
| Import-time config | `cfg = load_config()` at module import in 22 modules; `source_runtime` swaps `orchestrator._CONFIG` | Config frozen at import; tests monkeypatch globals |
| Stages | `orchestrator.run()` is one ~600-line function with 18 keyword flags | New stage = edit the middle of `run()` |
| Fonts | `C:/Windows/Fonts/*.ttf` hard-coded in `effects_layer.py` | Breaks on any other box / font |

- [ ] **E1. Effect registry.** `EFFECTS = {"meme": Effect(validate, cap, filter), "stock": ...}`
      in `effects_layer`; `schedule`, `build_command` and `edit_plan.check_plan` loop over it.
      *Done when:* a test adds a dummy kind with one dict entry and it is scheduled, validated
      and rendered with no other edit.

- [ ] **R1. Split `orchestrator.run()`** (~600 lines) into one function per stage
      (`_stage_download`, `_stage_transcript`, `_stage_select`, `_stage_export`, `_stage_qc`,
      `_stage_package`, `_stage_review`, `_stage_upload`, `_stage_longform`), each
      `fn(state: RunState) -> None` appending to `state.result.failures`. `run()` becomes an
      ordered list of stages; the 18 flags move into a `RunOptions` dataclass.
      *Done when:* adding a stage is one function + one list entry; dry-run output identical.
- [ ] **R2. One config loader, read at call time.** `automation/config.py` becomes a
      re-export of `utils/config.py`. New code takes its config section as an argument; the 22
      import-time `cfg = load_config()` globals move to call time one module per PR, starting
      with the ones tests monkeypatch most (`export`, `upload`, `seo`). `source_runtime` stops
      swapping `orchestrator._CONFIG`.
- [ ] **R3. Composition registry.** `COMPOSITIONS = {name: Composition(kind, caption_style,
      preferred_game, supports_enhancement, needs_gameplay_manifest)}` in `cricket_gameplay`;
      `cli.py` choices, `run()` validation, `export.py`, `release_review.py` and
      `gameplay_export.py` read fields instead of comparing names.
      *Done when:* `git grep '"portrait-caption-v1"\|EA Cricket 07' -- '*.py'` hits only the registry.
- [ ] **R6. Fonts and asset paths from config** (`effects_layer` fonts), with one preflight
      check that names the missing file.
- [ ] **R4. Split `export.py` (2.1k lines)** behind the `export` facade: encoder detection,
      portrait render, batch runner, SEO fan-out. D1–D3 are done; what is left is ~1.6k lines.
- [ ] **R5. Test log isolation (C10/A10).** Tests write to their own log file so
      `logs/pipeline.log` measures real runs only.

---

## Phase 5 — Publishing reliability · NEXT (owner action + code)

- [ ] **P1.** OAuth client to production mode (testing-mode refresh tokens die after 7 days).
- [ ] **P2.** `shorts_intelligence sync` on a schedule; fail loudly if the DB is >7 days old.
- [ ] **P3.** C7b: scripted `reslot` exit for an expired `publish_at` receipt (A4).
- [ ] **P4.** `VIDEO_UPLOAD_UNKNOWN`: scripted reconcile by channel lookup (A4).

---

## Log

| Date | Phase | Result |
|---|---|---|
| 2026-12-07 | Plan | Written from import-reachability, dead-config and theatre-telemetry audits |
| 2026-12-07 | 1 | Done. −5.4k lines in 50 files. Tests 1419 passed + 4 xfail → 1262 passed + 2 xfail (only tests of deleted code removed; 8 config-loader tests kept in `test_config_loader.py`). `dry_run.py` OVERALL PASS. Dry run exposed `post_edit._duration` parsing bare ffprobe text (stage 9 failed); now reads JSON. Guard: `tests/test_removed_junk.py`. Funnel unchanged: `mp4=41 meta=15 review=15 receipts=2 seo_failed=1` |
| 2026-12-07 | 1b | Done. One read-only bug-hunt agent, 10 findings, each re-read against the code; 9 fixed + 1 recorded (B10). B1 measured on a real clip: effects render true peak −0.08 → −3.17 dBTP, delivery QC FAIL → PASS, `finish_clip` now ships 4 effects + 0.6 s trim (was: plain render). `automation/scheduling.py` deleted (dead after B3). Tests 1262 → 1269 passed + 2 xfail (7 regression tests in `tests/automation/test_phase1b_fixes.py`); `dry_run.py` OVERALL PASS. Funnel unchanged: `mp4=41 meta=15 review=15 receipts=2 seo_failed=1` |
| 2026-12-07 | 2 (D1–D3) | Done. −4.9k lines in 41 files: CUDA-only premium/super-res stack, `--mode`/`--skip-enhancement` post-render enhancement, native-res export path, disabled hook overlay + its audit (A5), `cta.mp3`; matching `config.yaml` keys and commented `requirements.txt` blocks. Dated one-off docs moved to `docs/archive/` (links fixed). D4–D5 still owner decisions. Tests 1269 → 1197 passed + 2 xfail (only tests of deleted code removed); `dry_run.py` OVERALL PASS. Funnel unchanged: `mp4=41 meta=15 review=15 receipts=2 seo_failed=1` |
