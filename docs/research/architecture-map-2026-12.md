# yt-clips architecture map and plugin/long-form proposal (research, 2026-12-06)

Scope: read-only audit of `C:\Users\user\yt-clips` (face_os excluded, never touched). No existing file was edited.
Evidence labels: **CODE** = read in this repo today, **OFFICIAL** = vendor docs seen in search results, **COMMUNITY** = forum reports, **UNVERIFIED** = not checked or not checkable here.
Rules honoured (from `AGENTS.md`, `automation/AGENTS.md`, the three skills and `cancer-register.md`): never fabricate, every drop is a recorded hold with a scripted exit (A4), no silent fallback, per-item isolation (A2), no gate stacking (A1), no theatre telemetry (A5), no dead config (A11), no new top-level plan docs (A8; this file is the requested research note under `docs/research/`).

---

## 0. Executive findings

1. The pipeline is one 670-line function (`automation/orchestrator.py:309-977`, `run()`) calling lazy-imported root-level modules. The "Orchestrator" class at `:979-1070` and its `_STAGES` list are a decorative skeleton that `run()` never uses.
2. The real artifact contract is **filename suffix sidecars** next to each clip (`<clip>.mp4`, `_metadata.json`, `_thumb.jpg`, `_qc.json`, `_edit.json`, `_speech.json`, `_cover.json`, `_gameplay.json`, `_review.json`, `_delivery.json`, `_seo_failed.json`), plus batch-level `editorial.json` / `batch_failures.json`. Release review, upload, scheduler (`rglob("*_delivery.json")`, `scheduler.py:208`) and SEO retry all depend on those names. Any plugin architecture must keep them.
3. "Shorts" is baked in at about 15 places (section 3). Four are hard blockers for a 16:9 long-form: `upload._validate_shorts_video`, `delivery_qc.check_delivery`, `youtube_delivery.validate_thumbnail` / `verify_thumbnail`, and the SEO `#Shorts` injection.
4. Plugin seams already exist but are **string `if` ladders**, not registries: compositions, caption styles, cover `DESIGN_VERSION`. `automation/providers/` is NOT a seam (see 4.3).
5. The YouTube transcript is the *source stream's* captions (Data API, then youtube-transcript-api, then yt-dlp VTT, then whisper.cpp). Shorts SEO does **not** use it directly: it uses the whisper.cpp re-aligned words of the retained range (`export.py` `_export_one`, overwrites `info["text"]`). Long-form SEO can use YouTube cue text because it does not need word-edge captions.
6. **New finding for Premiere:** the working source `input/video.mp4` is **VP9, 2560x1440, 60 fps** (ffprobe, CODE). Premiere's VP9 handling is UNVERIFIED and historically poor, so the hand-off must include edit-friendly mezzanine media, not just an XML pointing at `video.mp4`.
7. **Possible defect to verify (not fixed, not chased):** `automation/transcript.py:424` applies the cricket spelling correction only when `source in ("api","vtt")`, but the Data API path returns `"youtube_api"` (`:179`), the most common source. Downstream `detect_highlights` romanises and may compensate; for long-form SEO this must be checked before trusting names.
8. North-star warning (guardrails section 1): the stated product is published Shorts and baseline was **0 receipts** on 2026-11-27. Long-form and a refactor do not move that number. Section 9 lists the owner decisions this needs.

---

## 1. End-to-end flow (as built)

### 1.1 Entry points

| Entry | File:line | What it does |
|---|---|---|
| CLI | `automation/cli.py:9-105` (argparse), `:105-200` (`main`) calls `automation.orchestrator.run` at `:168-170`, wrapped by `source_runtime` | Main entry. `--composition` choices are a hard-coded 3-tuple (`cli.py:94`). |
| Batch file | `run_pipeline.bat` | Menu over the same CLI. |
| Library API | `automation/orchestrator.py:309` `run(url, skip_*, auto_sync, auto_upload, auto_schedule, composition, gameplay_manifest, ...)` | Everything lives here. Returns `PipelineResult` (`:88-105`). |
| Class API | `orchestrator.py:979` `Orchestrator.run_pipeline` | Skeleton over `_STAGES = ["download","transcribe","score","rank","export","seo","upload","cleanup"]` (`:962`); `_run_stage` returns `{**data, name: True}` for most stages. Used only by tests. Not the real pipeline. |
| Dry run | `dry_run.py:1026` `dry_run()` -> `_run_in_sandbox` (`:270`) -> `orchestrator.run` | Real code, stubbed externals (`_api_intercept_context` `:404`, 28 `patch(...)` calls, `:948-996`). Mandatory gate. |
| Scheduler | `scheduler.py` (376 lines): `generate_schedule:102`, `occupied_publish_times:198`, `assign_clips_to_slots:221`, `format_for_youtube:339` | A **library of slot math**, not a daemon. Called by `orchestrator.py:~779`. |
| Learning worker | root `worker.py` (analytics cycle) and `automation/worker.py` (a thread pool `ParallelPool`, unrelated) | Name collision; `learn_only` branch at `orchestrator.py:~358`. |
| Delivery tools | `python -m automation.release_review review shorts/ --open` (`release_review.py:401`); `python -m shorts_intelligence sync/status` | Owner tools. |
| Other | `thumbnail.py` `__main__` (`:299`), `download.py:478`, `upload.py`, `sync.py` | Standalone CLIs of single stages. |

### 1.2 Stage table: consumes and produces

Stage numbers are the labels in `orchestrator.run`. All imports are lazy inside the stage block, and tests/`dry_run` patch by those module paths (see 2.4).

| # | Stage (orchestrator line) | Implementation | Consumes | Produces |
|---|---|---|---|---|
| 1b | Drive pull (`:~396`) | `sync.download_from_drive` | Drive | `input/video.mp4`, `transcripts/<stem>.json`, `shorts/*` |
| 1c | Download (`:~416`) | `download.download` (491 lines, yt-dlp, 3 player clients) | URL | `input/video.mp4` (**VP9 2560x1440@60** on the current source), `input/video_metadata.json` (title, description, url, duration, source_tags) |
| 2 | Transcript/ASR (`:~436`) | `automation.transcript.fetch` (`transcript.py:370`): Data API captions (`:98`), youtube-transcript-api (`:214`), yt-dlp VTT (`:305`), then `transcribe.transcribe` -> `utils/whisper_cpp.py` (the only ASR engine) | URL, video | `transcripts/<stem>.json` = `{segments:[{start,end,text}], language, source}` (YouTube sources have **no word timings**); 1-hour `TRANSCRIPT_CACHE` (`_cache.py`) |
| 3-5 | Discovery + curation (`:~470`) | `clip_selection/pipeline.detect_highlights` (`pipeline.py:756`): romanise, cricket **source** gate once, `_build_livestream_windows` (`:671`), `score_window` (`:640`), dedupe, `_select_diverse_windows` (`:481`), then `editorial_planner.curate_clips` (`editorial_planner.py:484`) with `speech_alignment.align_candidate` (`speech_alignment.py:112`) | transcript, video (audio RMS via ffmpeg), `highlights/<match>.dedupe_history.yaml`, `shorts_intelligence` policy | `highlights/<stem>.yaml` (`clipN`/`reserveN`: start, end, text, score, speech_segments with word timings, completeness, source_identity, role...), `<stem>.curation.json` (LLM request cache and decision), `.speech-cache/`, discovery evidence (`editorial.json` copied into the batch dir by export) |
| 6 | Export + SEO (`:~517`) | `export.export_all` (`export.py:1637-2130`): analysis (`frame_analyzer`/`video_analyzer`/`premium_analyzer`), hook analysis, per-clip `_export_one` (re-check alignment, `export_clip` `:1198`, captions, gameplay or portrait layout), parallel SEO pool | highlights YAML, video, transcript, `input/video_metadata.json`, `input/match_context.json` | `shorts/<date>_<time>_<id>/clipN.mp4`, `_edit.json` (source range + `timeline` parts + layout + completeness), `_speech.json`, `_gameplay.json`, `_metadata.json` (or `_seo_failed.json`), `batch_failures.json`, `editorial.json` |
| 6b | Enhancement (`:~588`) | `ref_grade`, `face_mapper` (optional `--mode`) | clips | rewrites clip in place (invalidates hashes; gameplay refuses it, `:~336`) |
| QC | delivery_qc (`:~626`) | `delivery_qc.check_delivery` (`:39`) | clip, `_edit.json` | `_qc.json` (decode, A/V timing, 1080x1920, <=180 s) |
| 7a | SEO retry (`:~650`) | `seo.retry_failed_seo` (`seo.py:307`) | `_seo_failed.json` / template `_metadata.json` | upgraded `_metadata.json` |
| 7b | Thumbnails (`:~685`) | `thumbnail.process_all_thumbnails` (`thumbnail.py:237`) -> `_generate_source_cover` (`:113`) -> `cover_frames.analyse_candidates` + `cover_design.compose_cover` | clip dir `*.mp4`, `_metadata.json` (cover_text), `_edit.json` (source path/range) | `_thumb.jpg`, `_cover.json` |
| 7c | Release review (`:~705`) | `release_review.prepare_review` (`release_review.py:244`) | all sidecars above, source | `_review.json` (hash-bound, auto mode approves when all machine checks PASS) |
| 8a | Drive sync (`:~716`) | `sync.sync_to_drive` | batch folder | Drive |
| 8b | Upload (`:~735`) | `scheduler.assign_clips_to_slots` + `upload.upload_video` (`upload.py:351`) -> `_upload_video` (`:402`) -> `youtube_delivery.*` | clip, `_metadata.json`, `_thumb.jpg`, `_review.json` | `_delivery.json` receipt (written **before** `videos.insert`), YouTube video |
| 9 | Telemetry (`:~930`) | `automation.seo.analytics`, `ProviderHealth`, `shorts_intelligence.bridge` (`record_exported`, `record_upload`, `shadow_status`) | exports/uploads | `shorts_intelligence.db` (the only persistent learner), in-memory `DecisionStore` |

Instagram fan-out runs inside `export_all` (`export.py:~1810 _make_insta_executor`), is held when `release_review.required` is true, and is out of scope here.

### 1.3 Data shapes worth knowing

- **Highlight entry** (`pipeline._write_highlights`, `:845-891`): `start`, `end`, `text`, `score`, `speed_factor`, `source_cue_ids`, `speech_segments` (word-timed), `complete_thought`/`completeness` (`shorts_intelligence.completeness`), `semantic_review`, `role` (`primary|reserve`), `source_identity` (file fingerprint via `speech_alignment._fingerprint:24`).
- **`_edit.json`** (`export.py` `_export_one`): `source_path`, `source_start`, `source_end`, `timeline` (list of `edit_timeline.RetainedPart.to_dict()`: `source_start`, `source_end`, `speed`, `output_start`, `output_end`), `layout_type`, `composition`, `export_config`, `qc_status`. **This is already an EDL**; it is the natural seed for the long-form EDL and the Premiere export.
- **`_metadata.json`** (`seo.build_metadata` `:242`, `_finish` `:276`): `title`, `description`, `tags`, `hashtags`, `cover_text`, `seo_method` (`llm|template`), `is_shorts: true`, `seo_inputs` (transcript + source title/description), `packaging_version`.
- **`_delivery.json`**: hash-bound receipt (`youtube_delivery.artifact_hashes:120`, `load_receipt:180`, `delivery_intent:154`).

---

## 2. Coupling hot spots (what blocks plugins)

### 2.1 Module sizes (non-test, non-face_os)

| Lines | File | Note |
|---|---|---|
| 2133 | `export.py` | `export_all` ~490 lines (`:1637`), `export_clip` ~360 (`:1198`), `_build_enhance_stack` ~310 (`:798`). God module: layout, encoding, hooks, captions, SEO fan-out, Instagram fan-out, batch folder naming. |
| 1517 | `dry_run.py` | Fake-world harness; patches by dotted path. |
| 1112 / 847 | `premium_analyzer.py` / `frame_analyzer.py` | Face/layout analysis, 1920x1080 assumptions. |
| 1070 | `automation/orchestrator.py` | `run()` = lines 309-977. |
| 917 | `utils/ai_client.py` | Provider table `PROVIDER_MODELS` (`:102`) and `generate_*` per provider. |
| 891 / 607 | `clip_selection/pipeline.py` / `editorial_planner.py` | Discovery and LLM editor. Shorts-specific prompts. |
| 554 | `upload.py` | Shorts validation + upload + receipts. |
| 432 / 431 | `release_review.py` / `youtube_delivery.py` | Hash-bound review and receipts. |
| 354 | `automation/seo/seo.py` | Short packaging (was 2494 lines before the 2026-11-27 rewrite). |
| 302 | `thumbnail.py` | Generator + batch runner. |

### 2.2 Global config reads

- `cfg = load_config()` executes **at import time in 25 modules** (e.g. `export.py:20`, `upload.py:31`, `thumbnail.py:12`, `seo/seo.py:28`, `clip_selection/pipeline.py:33`). Two loaders exist: `utils/config.py` (cached dict, used by those modules) and `automation/config.py` (uncached; used via `orchestrator._cfg()` `:204`).
- Consequences, all CODE:
  - `dry_run._run_in_sandbox` (`dry_run.py:~318-372`) reflects over `sys.modules` and `setattr`s `cfg`/`_CONFIG`/`_ai`/`_ai_instance` on every project module. Any new module with a module-global `cfg` is silently covered; any module that copies config into its own constants is not.
  - `automation/source_runtime.py` mutates the shared config dict in place to route paths per source ("Serial CLI config scope"). It is explicitly "not a concurrent-run API".
  - A plugin cannot receive its own settings or run two formats in one process without the above hacks.

### 2.3 Cross-imports and stringly-typed dispatch

- Composition dispatch by string: `orchestrator.py:~336-349`, `export.py:835` (`== "portrait-caption-v1"`), `:1175-1178` (caption style names `stadium-reference-v1`/`gameplay-hud-v1`), `:1239-1244` (`in GAMEPLAY_COMPOSITIONS` -> `gameplay_export.render_gameplay_clip`), `:1650-1663`, `cli.py:94`. The names are defined in `automation/cricket_gameplay.py:17-19`.
- `export.py` imports from `automation.*` and `shorts_intelligence.*` lazily inside functions; `automation/seo/seo.py` imports `cricket_gameplay.append_gameplay_credit` inside `write_metadata` (`:285`): packaging knows about one composition's credit sidecar.
- `release_review.is_gameplay` (`:61`) and `_gameplay_artifacts` (`:76`) special-case gameplay; `upload._prepare_upload_metadata` (`:203`) reads `_gameplay.json`.
- `youtube_delivery.py:168` imports `scheduler`; `thumbnail.py` imports `youtube_delivery.delivery_lock`: delivery and cover share a lock but not an interface.
- `orchestrator.run` computes slot assignment, dead-day shifting and upload inline (`:~779-870`); `scheduler.py` and `automation/scheduling.py` split that logic across two files.

### 2.4 Test and harness constraints on any refactor

- About 17.7k test lines. Tests and `dry_run` patch **by module path**: `patch("upload.build")`, `patch("upload._probe_video")`, `patch("scheduler.get_next_upload_time")`, `patch("automation.caption_engine.render_transparent_cards_batch")`, `patch("automation.stadium_layout._check_caption_browser")`, `patch("frame_analyzer.find_host_in_frame")`. Moving a function breaks the patch silently or noisily.
- ~20 test files import `export` directly (`tests/test_export*.py`, `tests/automation/test_orchestrator.py`, ...). Root modules `export`, `upload`, `thumbnail`, `scheduler`, `download`, `transcribe`, `sync` must stay importable with the same names. **Strangler rule: move code behind them, leave thin re-exporting facades.**

### 2.5 Other blockers

- `process_all_thumbnails` globs every `*.mp4` in a directory (`thumbnail.py:247`); `seo.retry_failed_seo` globs `*_metadata.json`. A long-form file placed in a Shorts batch folder would be picked up by Shorts logic. Long-form needs its own directory namespace.
- `scheduler.occupied_publish_times(root)` scans `*_delivery.json` under the Shorts root. Slot logic must see receipts of **both** formats or long-form will collide with Shorts publish times (C7).
- `shorts_intelligence` accepts only "this channel's exact Shorts shelf"; long-form uploads are out of its catalog by design. Do not teach it long-form without an owner decision (its AGENTS.md rule: no second learner).

---

## 3. Where Shorts-specific assumptions are hard-coded

| Assumption | Location (CODE) | Blocks long-form? |
|---|---|---|
| 1080x1920 canvas, 30 fps | `config.yaml export.width/height/fps`; `export.py:831-832`, `:1339-1340`, `:1190-1192`; `portrait_layout.caption_geometry:10`; `caption_engine.py:328` (viewport 1080x320); `export.py:~1452` safe-zone comment | Yes for render |
| 9:16 crop planning | `export._plan_solo_crop:770`, `_build_enhance_stack` (comments `:809-811`, `:900-975`) | Yes for render |
| Clip length 10-38 s, `max_selected: 2` | `config.yaml clip_selection.output_min/max_duration`, `max_selected`; `pipeline._durations:722`; `speech_alignment.align_candidate` (output_min/max check); `editorial_planner._DISCOVER:136` ("Prefer 10-38 seconds"), `_REVIEW:164`, `_BOUNDARIES:280` | Yes for selection |
| `shorts_max_seconds` 180, `enforce_shorts_eligibility` | `config.yaml youtube.*`; `upload.py:49` `SHORTS_MAX_SECONDS`, `:75-110` `_validate_shorts_video` (**rejects landscape**, called at `:~447`); `delivery_qc.py:53-56` (`<= 180`, `1080x1920`, message "Invalid Shorts duration") | **Hard blocker** |
| `#Shorts` injection | `upload._ensure_shorts_metadata:188-200` (inserts tag `shorts` and `\n\n#Shorts`), default title `"... #Shorts"` (`:189`, `:207`); `seo.py:82` (prompt), `:166` (hashtags start with `#Shorts`), `:226` (template), `:277` (`is_shorts=True`); `config.yaml seo.max_hashtags` "including #Shorts" | **Hard blocker** (would label a long-form as a Short) |
| 9:16 portrait cover | `youtube_delivery.validate_thumbnail:70-79` (`abs(w/h - 9/16) > .005` raises), `verify_thumbnail`/`compare_thumbnail_pixels:366-371` (served image must be 9:16, 180x320 compare); `cover_design.CANVAS = (1080, 1920):24`; `cover_frames.SUBJECT_ASPECTS:36`; docstring of `thumbnail.py` | **Hard blocker** |
| Title <= 60 chars, description ~350 chars | `config.yaml seo.title_max_chars: 60`, `description_target_chars`; `seo._settings:54` | Needs a per-format value |
| Upload cadence | `config.yaml upload_schedule` (every 2 h, 09-21 IST, prime-time, `avoid_days` from ~200 Shorts: A9) | Needs a separate lane |
| Category/kids/synthetic flags | `config.yaml youtube.*` | Reusable |
| Output dir naming | `config.yaml paths.shorts`; `export.py:1690` `Path(cfg["paths"]["shorts"]) / _new_export_batch_id()`; clip IDs `clipN/reserveN` | Needs format namespace |
| Learner scope | `shorts_intelligence.*`, `config.yaml shorts_intelligence.*` | Out of scope by design |
| Hook window 2-3 s | `clip_selection/hook_auditor.py`, `export._build_hook_overlay_*` (hook overlay disabled in config) | Not needed for long-form |

Everything else (word edge cutting, `RetainedPart`, hash-bound review, receipt-before-insert, readback polling) is format-neutral and should be reused as is.

---

## 4. Existing extension seams

### 4.1 Real seams (usable now)

| Seam | Where | Today | Gap |
|---|---|---|---|
| Composition names | `portrait-caption-v1`, `cricket-gameplay-split-v1`, `cricket-gameplay-stadium-v1` (`cricket_gameplay.py:17-19`) | String constants and `in`-checks (2.3) | No registry, no declared capabilities (needs manifest? caption style? supports enhancement?) |
| Caption styles | `portrait-glass-v1`, `stadium-reference-v1`, `gameplay-hud-v1` | `caption_engine.prepare_clip_captions:356` picks a document builder by name (`portrait_caption.caption_document`, `gameplay_caption`, `stadium_caption`) | Style names scattered |
| Cover design | `cover_design.DESIGN_VERSION = "spotlight-v2"` (`:23`); `compose_cover(source, crop, text, face)` (`:117`); evidence already records `design` (`_cover.json`) | One module, one constant | Canvas and aspects are module constants; `thumbnail._generate_source_cover` imports `compose_cover` directly (`:113-118`) |
| Frame analysis for covers | `cover_frames.analyse_candidates:222` | Format-neutral except `SUBJECT_ASPECTS:36` (portrait windows) | Parameterise aspects |
| LLM providers | `utils/ai_client.py:102` `PROVIDER_MODELS` dict + `generate_<provider>` methods; `ai.provider` in config | A real dict registry (the in-repo precedent for the style proposed below) | Not stage-related |
| Dynamic import | `automation/instagram/runner.py:44` `importlib.import_module("automation.instagram.seo")` | The only dynamic loading in the repo | Good pattern for lazy plugin resolution |
| Observer hooks | `shorts_intelligence.bridge.record_exported/record_upload/apply_selection_policy` (fail-soft) called from `orchestrator.py:~536,~870` and `pipeline._apply_policy:837` | Fail-soft side effects | Candidate for an "observer" plugin type |
| Phase wrapper | `utils.logger.run_phase(log, label, key, run_id)` around every stage | Structured timing/outcome | Natural place for a stage-runner wrapper |
| Skip flags | `skip_download/transcribe/highlight/export/sync/seo/enhancement` in `run()` | De facto stage toggles | Replace by per-format stage lists |
| Source routing | `automation/source_runtime.py` | In-place config mutation | Replace by `RunContext` |

### 4.2 Profiles

There is no "profile" concept in code. `config.yaml` sections (`export`, `clip_selection`, `youtube`, `upload_schedule`, `seo`, `thumbnail`) are the closest thing, all single-format. `layout.*` describes one facecam geometry. A `FormatProfile` is new.

### 4.3 `automation/providers/` is not a seam

`router.py` (`Taxonomy`, `classify_response`), `fallback_policy.py` and `provider_health.py` classify HTTP outcomes and track health. In production code only `ProviderHealth` is used (by `orchestrator.py:40` and `automation/__init__.py`) and only for logging. `router`/`FallbackPolicy` are referenced only by their own tests. Do not build the plugin registry on them, and (A5) do not extend them: either wire `ProviderHealth` into decisions or delete later.

---

## 5. Transcripts today and how SEO uses them

- **Source-stream transcript** (`automation/transcript.py:370` `fetch`): priority is (1) YouTube Data API captions for the owner's own video (`_fetch_via_youtube_data_api:98`, returns `source:"youtube_api"`), (2) youtube-transcript-api with `cookies.txt` (`:214`, `source:"api"`), (3) yt-dlp VTT (`:305`, `source:"vtt"`), (4) whisper.cpp on `video_path` (`transcribe.py` -> `utils/whisper_cpp.py`, `source:"local_whisper"`, with `-ml 1 -sow` word timings). Language order puts `transcription.language` ("hi") first (`:33`). Cached 1 hour per video ID. Written to `transcripts/<stem>.json`.
- YouTube sources carry **no word timings** (register: 3 of 3 cached transcripts). Hindi arrives in Devanagari; `to_roman` + `CRICKET_SPELLING_CORRECTIONS` (`utils/devanagari.py`, `seo/cricket_context.py`) normalise it inside discovery. See finding 7 about `transcript.py:424`.
- **Per-clip words for Shorts** come from `speech_alignment.transcribe_range` (whisper.cpp on the cut range plus context; plan per `alignment_plan:76`). `export._export_one` replaces `info["text"]` with `words_in_range(...)` joined (comment: "SEO must describe retained words, not the surrounding argument").
- **SEO input** (`seo.build_metadata:242`): `clip_transcript` (that aligned text, `[:6000]` chars, roman), `source_stream_title` (300 chars), `source_stream_description` (1500 chars, from `input/video_metadata.json`). One grounded LLM call plus one corrective retry; style is repaired, only fact problems (names nobody said, `_ungrounded:107`) reject; failure -> `template_metadata:208` with `seo_method: template` which release review marks `NEEDS_OWNER`. `seo_inputs` is stored in `_metadata.json` so `retry_failed_seo` can redo it without the video.
- So for the owner's goal (4): the **YouTube transcript is the right evidence for long-form** (no captions burned in, no word-edge needs, free, already cached), but it is auto-generated Hindi: names and numbers are error-prone. Keep the grounding rule (names must appear in evidence) and the template-needs-owner fallback; do not let the LLM "fix" speech.

---

## 6. Proposal: stage plugins, artifact contract, formats

### 6.1 Principles (all traced to existing rules)

1. **Strangler, not rewrite.** Root modules (`export`, `upload`, `thumbnail`, `scheduler`, ...) stay as facades; new code goes behind them (keeps `patch("upload.build")` style tests green).
2. **No new gates (A1).** A plugin may produce a *verdict* once; later stages read it. The format profile replaces constants; it adds no check.
3. **Every drop is a recorded Hold with a scripted exit (A4, A13).** `Hold(item, stage, reason, exit)` where `exit` is a command string or `"regenerate"|"archive"`. No bare `except: return None`.
4. **Per-item isolation (A2).** The runner passes items through each stage; a failing item is held, siblings continue.
5. **No silent fallback.** Unknown plugin name = startup error. A fallback exists only if the profile lists it, and its use is written to the manifest and (where the old code requires) marks `NEEDS_OWNER`.
6. **Format is data; lazy imports preserved.** Plugin references are `"module:attr"` strings resolved on use, matching today's lazy import style (and `dry_run`'s sandbox reflection).

### 6.2 Interfaces (Python Protocols)

```python
# automation/core/contracts.py  (new, ~120 lines, no imports of pipeline modules)
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Mapping, Protocol, Sequence

@dataclass(frozen=True)
class FormatProfile:
    name: str                      # "shorts" | "longform"
    canvas: tuple[int, int]        # (1080,1920) | (1920,1080)
    fps: int
    duration: tuple[float, float]  # replaces clip_selection.output_* (single source, C11)
    max_items: int
    thumbnail_aspect: tuple[int, int]      # (9,16) | (16,9)
    thumbnail_templates: tuple[str, ...]
    youtube: Mapping               # category, tag/#Shorts policy, validators, schedule lane
    stages: tuple[str, ...]        # ordered plugin ids
    finish: str = "auto"           # "auto" | "external" (Premiere)

@dataclass
class RunContext:                  # replaces module-global cfg + source_runtime mutation
    cfg: Mapping                   # one loaded config, passed in
    profile: FormatProfile
    run_id: str
    source: "SourceRef"            # path, fingerprint, url/video_id, metadata
    root: Path                     # run folder (6.3)
    log: "logging.Logger"

@dataclass
class Hold:
    item: str; stage: str; reason: str; exit: str   # exit is mandatory (A4)

@dataclass
class StageResult:
    ok: list["ItemRef"]
    held: list[Hold] = field(default_factory=list)
    artifacts: dict[str, list[Path]] = field(default_factory=dict)  # kind -> paths

class Stage(Protocol):
    id: ClassVar[str]                       # "discover.shorts", "plan.longform", ...
    consumes: ClassVar[tuple[str, ...]]     # artifact kinds, e.g. ("transcript","source")
    produces: ClassVar[tuple[str, ...]]
    def run(self, ctx: RunContext, items: Sequence["ItemRef"]) -> StageResult: ...

class ThumbnailTemplate(Protocol):
    name: ClassVar[str]                     # "spotlight-v2"
    aspect: ClassVar[tuple[int, int]]
    size: ClassVar[tuple[int, int]]
    def subject_aspects(self) -> tuple[float, ...]: ...   # fed to cover_frames.solve_window
    def compose(self, source, crop, text, face) -> tuple["Image", dict]: ...  # evidence dict

class Composition(Protocol):                # today's string ladders
    name: ClassVar[str]
    formats: ClassVar[tuple[str, ...]]
    caption_style: ClassVar[str | None]
    def preflight(self, ctx: RunContext, **opts) -> None: ...   # raises ValueError
    def render(self, ctx, item, out: Path) -> Path: ...
```

Registry: a plain dict plus decorator in `automation/core/registry.py`:

```python
STAGES: dict[str, str] = {}      # id -> "dotted.module:Class" (lazy)
THUMBNAILS: dict[str, str] = {}
COMPOSITIONS: dict[str, str] = {}
def resolve(kind, name):         # KeyError -> startup error naming the registered ids
```

**Why a dict and not setuptools entry points:** single repo, single owner, Windows venv. Entry points need package metadata reinstalled on every change, hide import errors until runtime, and add nothing without third-party plugins (UNVERIFIED need). `PROVIDER_MODELS` (`ai_client.py:102`) is the in-repo precedent. Entry points can be layered on later without changing the Protocols.

Graph validation at startup: for each profile, walk `stages` and assert every `consumes` kind is produced earlier (or is a source artifact). This replaces the `skip_*` flag matrix and fails fast instead of skipping silently.

### 6.3 Artifact contract (run folder plus manifests)

Keep what works (suffix sidecars, hash-bound review/receipt). Add one index and a format namespace:

```
shorts/<batch_id>/                      # unchanged for Shorts
longform/<source_id>/<edit_id>/         # NEW namespace, never globbed by Shorts code
    manifest.json                       # NEW, schema_version, format, source fingerprint, per-stage records
    edl.json                            # NEW, format-neutral edit decision list
    chapters.json                       # NEW
    <edit_id>_roughcut.mp4              # ffmpeg render (review + QC target)
    <edit_id>_metadata.json             # same schema as Shorts + chapters, no is_shorts
    <edit_id>_thumb.jpg (+ _cover.json) # same sidecar names -> reuse upload/review code
    <edit_id>_qc.json, _review.json, _delivery.json
    premiere/                           # section 8
    final/                              # owner drops the Premiere export here
```

`manifest.json` minimum: `{schema_version, format, run_id, source:{path,sha256-or-fingerprint,video_id}, stages:[{id, status, started, ended, inputs:{kind:hash}, outputs:{kind:[path,hash]}, holds:[Hold]}]}`. It is **read** by: resume logic (skip a stage whose inputs hash matches and outputs exist, replacing hand-passed `--skip-*`), `status` CLI, and release review. If nothing reads a field, it must not be written (A5).

**EDL v1** (`edl.json`) = generalisation of `_edit.json["timeline"]` (`edit_timeline.RetainedPart`): `{schema_version, source_path, source_identity, fps, parts:[{source_start, source_end, speed:1.0, chapter, reason, cue_ids}]}`. Cuts must sit on word edges taken from word-timed ASR with the 80 ms snap and 0.1 s/0.25 s pads (shorts-cut-quality), or on YouTube cue edges **plus a recorded `boundary_method: "cue_edge"`** and `NEEDS_OWNER`/Premiere handle (section 7.3). Do not fabricate word edges.

### 6.4 How a format selects plugins

`config.yaml` gains a `formats:` block; existing sections become the `shorts` profile values (read once in the profile loader; the old keys stay as the source of truth in step 1 so nothing breaks). Sketch:

```yaml
formats:
  shorts:
    canvas: [1080, 1920]
    duration: {min: 10, max: 38}       # moved from clip_selection.output_* (one source)
    thumbnail: {aspect: [9, 16], templates: [spotlight-v2]}
    stages: [download, transcript, discover.shorts, align.words, render.short,
             package.short, cover, review, deliver.youtube]
  longform:
    canvas: [1920, 1080]
    duration: {min: 720, max: 900}     # owner request: 12-15 min
    thumbnail: {aspect: [16, 9], templates: [face-left-bold-v1, split-compare-v1]}
    finish: external                   # or auto
    stages: [download, transcript, discover.longform, plan.edl, render.roughcut,
             package.premiere, await.final, package.longform, cover, review, deliver.youtube]
```

CLI: `--format shorts|longform` (default `shorts`; byte-for-byte unchanged behaviour). `--composition` choices come from the registry instead of `cli.py:94`.

Shared stages (download, transcript, cover frame analysis, review, delivery) are the **same plugin** parameterised by the profile; only discovery/render/package differ.

### 6.5 Thumbnail templates

- `THUMBNAILS["spotlight-v2"] = "automation.thumbnails.spotlight_v2:Template"` wraps today's `compose_cover` unchanged, with `CANVAS` and `SUBJECT_ASPECTS` moved from module constants (`cover_design.py:24`, `cover_frames.py:36`) to template attributes.
- `thumbnail._generate_source_cover` (`:113`) resolves the template by name: `explicit CLI/config override` else first of `profile.thumbnail_templates`. **Template choice is recorded in `_cover.json["design"]`** (already a field) so review sees it, and the choice is deterministic or explicit, never random.
- `cover_frames.analyse_candidates` stays shared (blendshape scoring and CRAFT overlay masking are format-neutral). Long-form: the full 16:9 frame is already the right aspect, so `solve_window` is given a 16:9 aspect and mostly picks overlay-free regions; the chat-callout problem (C8b) still applies and the "raise if OCR unavailable" rule must stay.
- Delivery validators read the profile: `youtube_delivery.validate_thumbnail:70-79` and `verify_thumbnail:366-371` take `aspect` instead of hard-coded 9/16. Upload size limit in repo is 50 MB (`MAX_IMAGE_BYTES:24`); YouTube's current long-form thumbnail spec (1280x720 class, size limit) is UNVERIFIED here: check Help before fixing the template size.
- Multiple templates is selection only. An automated A/B between templates would need YouTube's Test & Compare, which is not confirmed to be exposed via the Data API (UNVERIFIED); judge templates on `shorts_intelligence`-style real outcomes, not looks (C8b rule), and note long-form outcomes need a separate measurement source.

### 6.6 Long-form selection and EDL planner (what is new)

Reuse: windows (`_build_livestream_windows`), `score_window` (audio-spike, reaction, hook, payoff, density), `dedupe`, `align_candidate`, `curate_clips` machinery, per-clip isolation, `heuristic_fallback` (an LLM outage must never mean zero: deterministic top-K to the review queue, `semantic_review: "heuristic"`).
New/parameterised:
- Prompt pack per format: `_DISCOVER`/`_REVIEW`/`_BOUNDARIES` (`editorial_planner.py:136,164,280`) move to `prompts/<format>.py`; the 10-38 s text becomes `{min}`/`{max}` from the profile. Today `_BOUNDARIES` is already a cut-edit-only prompt (C13 fix), keep it identical.
- `plan.longform` = two LLM calls over the whole transcript: (a) arc/outline pass producing ordered topic segments with cue ranges, (b) selection of segments totalling `profile.duration` with a one-line reason each and a chapter title. Chronological order only (see section 9 owner decision). Each segment individually must satisfy the cut-quality contract: starts on the claim, one complete thought, ends within ~0.5 s of the payoff (no mid-sentence cuts).
- Budget: stream transcripts are about 82 min (`input/video_metadata.json` duration 4910 s) -> `max_transcript_chars: 180000`, `max_sections: 3`, `max_calls: 8` already exist; the local Qwen4-35B-A3B has a 1200 s call timeout (`config.yaml ai.local_timeout_seconds`) and prior real runs spent ~1367 s in selection with a cloud model. Long-form planning cost is UNMEASURED (A7): measure on 3 real sources before setting any threshold other than the owner's 12-15 min.
- Duration is compared **once**, at plan time, against the profile (C11: one source of truth per format). No downstream re-check (A1); `delivery_qc` will read the same profile numbers.
- Dedupe: use a per-format history file (`highlights/<match>.<format>.dedupe_history.yaml`, `pipeline.dedupe_history_path:732`). Whether Shorts ranges may be reused inside long-form is an owner decision.

### 6.7 Long-form SEO from the YouTube transcript (goal 4)

New plugin `package.longform` beside `seo.build_metadata` (same file family, same grounding helpers):
1. Input = ordered cue text of the EDL parts (YouTube cues in `[source_start, source_end]` of each part), tagged with output-timeline time via `RetainedPart.output_time` (`edit_timeline.py`). Roman via `to_roman`, spelling corrections applied explicitly (see finding 7).
2. Map-reduce: one grounded summary per chapter (deterministic chapter = EDL part group; each summary carries cue ids), then one packaging call with the chapter list. `seo._prompt:233` truncates the transcript to 6000 chars; 12-15 min of Hindi will exceed that, hence per-chapter summaries instead of a bigger cap.
3. Output: same `_metadata.json` schema; `is_shorts` absent or false; description includes chapter timestamps (first at 0:00; YouTube's chapter rules - minimum count and spacing - are documented by YouTube Help, not re-verified here); title <= 100 chars with `profile.youtube.title_max`; no `#Shorts`; hashtags per profile.
4. Same fact rules: `_ungrounded` names check on the evidence (transcript + stream title/description), failure -> `template` + `NEEDS_OWNER`, `seo_inputs` stored so `retry_failed_seo`-style recovery works without the video.
5. Caveat to surface in review: YouTube auto captions are the evidence; a listening/read-through check stays a human step (the Premiere finish is that step).

### 6.8 Migration order (strangler, smallest first, each step ends with `pytest tests/ -v --ignore=tests/test_face_detect.py` plus `dry_run.py https://youtu.be/test --skip-download --skip-transcribe`; record the baseline counts first, the register last measured 1298 passed)

| Step | Change | Risk | Moves north star? |
|---|---|---|---|
| 0 | Measure baseline (tests, dry_run, funnel commands in guardrails section 4). | none | n/a |
| 1 | `FormatProfile` + `SHORTS` profile built from the existing config keys. Replace constants with profile reads, default `SHORTS`: `delivery_qc.py:53-56`, `upload.SHORTS_MAX_SECONDS`/`_validate_shorts_video`, `_ensure_shorts_metadata`, `youtube_delivery.validate_thumbnail`/`verify_thumbnail` aspect, `seo` `#Shorts`/`is_shorts`. Zero behaviour change for Shorts. | very low | no (enabler) |
| 2 | Thumbnail template registry: wrap `compose_cover`; `CANVAS`/aspects become template attributes; `_cover.json["design"]` already records the name. Add second template (new file only). Existing tests: `tests/test_cover_design.py`, `tests/automation/test_thumbnail_results.py`, `test_youtube_thumbnail_delivery.py`. | low | no |
| 3 | Composition registry replacing the 5 string ladders (2.3); CLI choices from registry. | low-medium (touches `export.py` dispatch only) | no |
| 4 | `RunContext` + stage runner; extract `orchestrator.run` stage blocks **leaf first** (thumbnails 7b, review, upload 8b, sync, enhancement, then QC, export, discovery, transcript, download) into `Stage` classes, keeping `run()`'s signature and `PipelineResult`. Remove module-global `_cfg()`/`_CONFIG`; extend `dry_run` sandbox to inject `ctx.cfg` (it already reflects over `cfg`/`_CONFIG`). | medium (largest edit; `tests/automation/test_orchestrator.py`, dry_run) | no |
| 5 | `manifest.json` writer as an observer; wire `status`/resume to read it the same commit (A5). | low | no |
| 6 | Long-form as **new files only**: `plan.longform`, `render.roughcut`, `package.premiere`, `await.final`/`ingest-final`, `package.longform`, long-form validators via profile; `--format longform`; namespace `longform/`. Shorts path untouched. | medium, isolated | yes if owner adopts a long-form north star (section 9) |
| 7 | Decompose `export.py` last: move `_export_one`, pre-filter, SEO fan-out, Instagram fan-out behind `render.short`/`package.short`; leave `export.export_all` as a facade. | highest | no |

Stop-lines: do not start step 4+ while the Shorts publish funnel is still 0 receipts unless the owner chooses architecture over that metric (guardrails A12). Steps 1-3 are small and safe; step 6 can start after step 1-2 and does not need step 4 if long-form ships as its own entry module first (then absorbed by the runner).

---

## 7. Long-form render and the pieces Shorts code cannot do

1. **Rough-cut render (ffmpeg).** 16:9 landscape, no portrait crop, no gameplay split, no burned-in word captions (optional: reuse SRT). Source is 2560x1440 60 fps VP9: choose output (1920x1080 vs native 1440p, 30 vs 60 fps) as an owner decision; the profile carries it. Loudness normalisation to about -14 LUFS integrated (shorts-cut-quality render rule; confirm target for long-form, UNVERIFIED). `delivery_qc` generalised by profile.
2. **`finish: auto` lane.** If the owner does not finish in Premiere (A3: a human step must not be a deadlock), the rough cut can pass the same machine-checked `release_review` (auto mode) and ship. `finish: external` holds at `await.final` with a documented exit.
3. **Handles and boundaries.** Cuts on word edges need word timings; YouTube cues have none. For a 12-15 min edit assembled from, say, 8-20 segments, running `align_candidate` (whisper.cpp ROCm, 3-8 s per range per the register) per boundary is affordable; do it for the first/last 10 s of each segment, not the whole stream (do not repeat C13: use `alignment_plan` steps, record holds). Segments that fail alignment become a recorded Hold with exit `regenerate` or `accept_cue_edge` (explicit, owner-visible), never a silent cue-edge cut.
4. **Reaction beats are content** (cut-quality rule): long-form permits and usually wants longer pauses; do not reuse the Shorts "2 s gap" instincts. `alignment_issues`/`alignment_flags` already treat interior gaps as flags, not holds.
5. **`edit_mode: external_finish` for QC.** `orchestrator.py:~626` compares encoded duration with the `_edit.json` timeline within 0.15 s; the Premiere export will differ. The profile must define `expected_duration = None` for externally finished media, recorded in `_qc.json`, instead of a silent skip. `release_review` hash binding then covers the **final** mp4; `_edit.json`/`edl.json` remain provenance.
6. **Policy note (OFFICIAL, from register).** Long-form cuts of the owner's own live streams are the owner's content; the reused/inauthentic risk is about generic, unrelated templates (C6), so long-form with the owner's real stream is lower risk than the stock-gameplay Shorts. Whether YouTube treats a heavily trimmed re-upload of the same stream as duplicate content is UNVERIFIED.

---

## 8. Premiere Pro hand-off: options and recommendation

Evidence gathered today (searches, not hands-on):

| Option | Evidence | Fit |
|---|---|---|
| **FCP7 XML (xmeml)** | OFFICIAL: Adobe help lists "FCP XML" as an importable project format and Adobe's migration tutorial says Premiere reads FCP7 `.xml` but **not** FCPX `.fcpxml` (tutorial dated 2018; XtoCC is the third-party converter). | Longest-supported import path; plain cuts, audio, markers are the mature subset. Writable with `lxml` (already installed, 6.1.3) with no new dependency. |
| **OTIO (`.otio`)** | OFFICIAL: Adobe developer docs say OTIO is supported in Premiere Pro **25.6.0+**; File > Import and Export > OpenTimelineIO; clip markers carried. COMMUNITY: linear time-warp parsing problems (Dec 2024), time-remap keyframes lost on round trip (Apr 2026), some users saw the Export option missing (Jun 2025). `opentimelineio` is **not installed** in `.venv` (Python 3.14.6); wheel availability for 3.14 is UNVERIFIED. | Modern, but newer in Premiere and adds a dependency. Weak area (speed/time remap) is exactly what our edits avoid (`max_speedup: 1.0`, `enable_variable_speed: false`). |
| **UXP / ExtendScript automation** | OFFICIAL: UXP is the extensibility path (first beta 25.2.0, "official" listing at 25.6.0, "approaching parity"). COMMUNITY (Mar 2026): API still limited, e.g. cannot add media with in/out in one call; Adobe reply says parity is the priority. ExtendScript end-of-support claims are unconfirmed; v26.x reports of silent failures. | Needs a running, licensed Premiere GUI and a plugin; fragile for unattended runs; a worse fit for a pipeline whose rules are "no silent failures". Defer. |
| **ffmpeg only** | CODE: the repo already renders everything with ffmpeg. | Required anyway for the rough cut/QC, but it is not a hand-off: no finishing. |

### Recommendation: FCP7 XML (xmeml) as the single interchange format, plus an ffmpeg rough cut

Reasons:
1. Premiere's native FCP7-XML import is the longest-documented path (OFFICIAL), independent of Premiere version, and needs no new dependency (lxml is installed; a `~150`-line writer plus a unit test that parses its own output).
2. Our edits are straight cuts at speed 1.0; that is the subset XML carries most reliably. OTIO's known Premiere defects (time remap) are irrelevant, but its newness and the missing-export-menu reports are risk with no payoff here.
3. UXP cannot be run headless in CI/dry_run, so it cannot satisfy "validated before commit". XML can be validated by round-trip parsing in `dry_run`.
4. Keep `edl.json` as the internal truth; XML is a rendering of it. If OTIO later proves better in Premiere, add `premiere.otio` as a second writer from the same EDL (an optional second format, not a replacement).

**Package layout (`premiere/`):**
- `timeline.xml`: xmeml v4 sequence at the profile fps (60 fps is exactly representable: `timebase 60`, `ntsc FALSE`), V1/A1 clip items referencing **relative** media paths; sequence markers = chapter titles from `chapters.json`.
- `media/seg_NN.mp4`: **mezzanine per segment with handles** (e.g. 3-5 s before/after each cut, owner-configurable), H.264 high-bitrate intra-friendly or ProRes/DNxHR if the owner's machine prefers. Reason: source is VP9 (finding 6) and an 80-min 1440p60 whole-stream transcode is tens of GB; per-segment handles keep it small and let the editor extend a cut.
- `captions.srt`: cue text remapped to output time (labelled auto-caption evidence).
- `README.txt`: how to import (File > Import, relink instructions), sequence settings, and what to export into `final/`.
- Reuse the ffmpeg rough cut as the visual reference.

**Round trip:** `python -m automation.longform ingest-final <edit_id> <path>` hashes the exported file, runs generalised `delivery_qc`, records provenance in `manifest.json`, then continues to packaging/cover/review/delivery. This is the scripted exit for the `await.final` hold (A4). Ambiguity to confirm by hand with one real project: whether Premiere imports sequence markers and relative paths cleanly from our XML (UNVERIFIED until tested; a 10-minute manual test on a 3-cut sample should precede step 6).

---

## 9. Decisions and risks for the owner

1. **North star.** Guardrails define success as published Shorts (`published_per_week`) with a baseline of 0 receipts. Is `published long-form per week` an additional north-star metric? Without it this work cannot be judged under the change protocol.
2. **Priority.** Steps 1-3 are cheap and safe. Steps 4 and 7 (runner, export decomposition) are large and do not publish anything. Do you want them before the first real Short receipt?
3. **Long-form shape.** Chronological highlights of one stream (recommended, simplest, preserves context) or re-ordered topical compilations? May Shorts ranges be reused in long-form? Target resolution/fps of the Premiere sequence (1080p30 vs 1440p60)?
4. **Premiere finish mandatory?** `finish: external` (hold until you export) vs `auto` for unattended runs.
5. **Cadence.** Long-form needs its own schedule lane (not the Shorts `upload_schedule`, whose day rules come from ~200 Shorts, A9).
6. **Learning.** `shorts_intelligence` ignores long-form by design. Leave unmeasured, or approve a separate outcome source (it must not become a second persistent learner under `automation/AGENTS.md`).
7. **C6 still open** (stock gameplay default). The proposal does not depend on it; long-form uses the owner's real stream.
8. **Possible latent bug to verify:** `transcript.py:424` spelling pass skips `youtube_api` (finding 7). Add to the register's traps if confirmed.
9. **Dead/unused code worth a register note, not this proposal:** `Orchestrator` class and `_STAGES` (`orchestrator.py:962-1070`), `automation/providers/router.py` and `fallback_policy.py`, `automation/instagram/PLAN.md`-style docs (A8/A11).

## 10. Sources (external)

- Adobe Community, OTIO import/export in Premiere (beta then release announcement), and Adobe Firefly Services OTIO guide stating Premiere Pro 25.6.0+: https://community.adobe.com/t5/premiere-pro-beta-discussions/now-in-beta-otio-import-and-export/m-p/14985932 and https://developer.adobe.com/audio-video-firefly-services/guides/otio
- OTIO time-remap round-trip report: https://community.adobe.com/feature-requests-730/otio-export-import-does-not-preserve-speed-keyframes-time-remapping-keyframes-in-premiere-pro-1556474
- Adobe Premiere UXP reference and changelog: https://developer.adobe.com/premiere-pro/uxp and https://developer.adobe.com/premiere-pro/uxp/changelog
- UXP timeline-API limits (COMMUNITY): https://forums.creativeclouddeveloper.com/t/uxp-full-control-over-premiere-timeline-when/11768.md
- Adobe help, importing XML project files (FCP7 XML): https://helpx.adobe.com/premiere-pro/using/importing-xml-project-files-final.html ; migration tutorial (FCP7 `.xml` yes, FCPX `.fcpxml` no): https://www.adobe.com/learn/premiere-pro/web/migrate-from-final-cut-pro
