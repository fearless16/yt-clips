# Architecture spec 2026-12-12: parallel, deterministic pipeline + thumbnails, B-roll cards, variant ranker

Status: DESIGN ONLY. Nothing here is implemented. Read-only recon on branch `feat/in-pipeline-editing`.
Inputs read first: `local-model-operating-manual`, `shorts-automation-guardrails`, `automation/AGENTS.md`,
`docs/PLAN-2026-12-12-value-and-premiere.md`, `docs/ROADMAP-2026-12.md`.

## Evidence legend

- **VERIFIED(path:line)**: read in the code or config at that line during this session. Paths are relative to
  the repo root unless they start with `C:\`.
- **ASSUMPTION**: not checked. It must be measured or confirmed before anyone relies on it.
- **DESIGN**: a rule or proposal in this spec. It is not a claim about the current code.
- **MEASURED(register:line)**: a number that an earlier session recorded in
  `.claude/skills/shorts-automation-guardrails/references/cancer-register.md`. It was not re-measured here.

Machine facts checked in this session:
- One GPU, `AMD Radeon AI PRO R9700`, driver 32.0.32029.2010. Source: VERIFIED(`Get-CimInstance Win32_VideoController`).
  - Root `C:\Users\user\AGENTS.md:7` still says "AMD Radeon(TM) Graphics (Vulkan, UMA)". That line is stale doc drift.
- 16 logical CPUs. Source: VERIFIED(`nproc`).
- ffmpeg 8.1.1 has `h264_amf`, `hevc_amf` and `av1_amf`, and the hwaccels `d3d11va`, `d3d12va` and `amf`.
  Source: VERIFIED(`ffmpeg -encoders`, `ffmpeg -hwaccels`).
- The LLM runs with one slot on the GPU:
  - `--parallel 1`, `--gpu-layers 99`, `--threads 8`, `--threads-batch 12`, `--device Vulkan0`, `--ctx-size 153600`.
    Source: VERIFIED(`C:\Users\user\llama.cpp\llama-swap.yaml:198-214`).
  - The model GGUF is 23.66 GB + 11.52 GB = 35.2 GB on disk. Source: VERIFIED(`ls C:\Users\user\models`).
  - How much of it is resident in VRAM, versus mmap/shared memory, is **UNMEASURED** (ASSUMPTION: close to the 32 GB card limit).

"Jitter-free" in this spec means two things (ASSUMPTION about the owner's intent):
1. The same inputs plus the same caches give byte-identical artifacts, in the same order.
2. No visual crop jitter.

The temporal crop smoothing is already per thread and reset for each clip. Source: VERIFIED(`frame_analyzer.py:41`,
`frame_analyzer.py:672`).

---

## 1. Stage table: the current pipeline as it is in the code

Entry point: `automation/orchestrator.py:run` (VERIFIED `automation/orchestrator.py:257`). Every stage below runs
inside that one function, top to bottom.

| # | Stage | file:function (lines) | Bound | Serial / parallel today | Blocking behaviour |
|---|---|---|---|---|---|
| 0a | Composition and render preflight | `automation/orchestrator.py:run` (289-316) → `centre_export.preflight` (`automation/centre_export.py:79-83`) | IO (font hash, Chromium probe) | Serial | Aborts the run on failure (VERIFIED `automation/orchestrator.py:315-316`). |
| 0b | Local LLM preflight | `utils.local_llm.ensure_ready` (VERIFIED `automation/orchestrator.py:331-336`) | IO | Serial | Aborts before the download if llama-swap is down (VERIFIED `automation/orchestrator.py:336`). |
| 1b | Drive pull (optional) | `sync.download_from_drive` (VERIFIED `automation/orchestrator.py:363-373`) | Network | Serial | Any exception aborts the run (VERIFIED :373). |
| 1c | Download | `download.download` (VERIFIED `automation/orchestrator.py:376-386`) | Network/IO | Serial. Everything after it waits. | Abort on error (VERIFIED :386). |
| 2 | Transcript | `automation/transcript.py:fetch` (378-447), called at `automation/orchestrator.py:393-404` | Network (caption APIs); GPU only on the whisper fallback (VERIFIED `automation/transcript.py:410-419`) | Serial, **after** the download, although caption routes need only the URL (VERIFIED `automation/transcript.py:403-409`) | Abort on error (VERIFIED `automation/orchestrator.py:404`). |
| 2b | LLM name fix | `automation/transcript_fix.py:fix_transcript_names` (87-139): loop over 100-line chunks (VERIFIED :100-116), called at `automation/transcript.py:444-447` | LLM (one slot) | Serial chunks | Measured 22 s on a 55 min stream (MEASURED register:361). |
| 3a | Full-stream RMS audio | `automation/clip_selection/pipeline.py:_extract_audio_rms` (414-429), called at :800 | CPU + IO: decodes the whole stream's audio to a 16 kHz WAV (VERIFIED :424-429) | Serial | Has no timeout (VERIFIED :429, `subprocess.run` without `timeout`). |
| 3b | Window build and scoring | `pipeline.py:detect_highlights` (VERIFIED :801-815) | CPU | Serial | Measured 1-5 s (MEASURED register:191). |
| 4 | Editorial discovery | `automation/editorial_planner.py:curate_clips`: loop over sections (VERIFIED :548-555), `_Requests.ask` → `generate_json` (VERIFIED :125-128) | LLM prefill-bound | Serial sections × 2 rounds | Discovery took 258 s / 232 s on two real streams (MEASURED register:345-346). |
| 4b | Word alignment of proposals | `editorial_planner.py:curate_clips` (VERIFIED :572-588) → `speech_alignment.align_candidate` (:112) → `transcribe_range` (383-422) | GPU (whisper.cpp ROCm, then Vulkan; VERIFIED `utils/whisper_cpp.py:24-27`) + CPU (ffmpeg extract, VERIFIED `automation/speech_alignment.py:392-395`) | Serial loop. Every whisper run takes the global `_LOCK` (VERIFIED `automation/speech_alignment.py:16`, `:403-406`). | Up to 8 candidates (VERIFIED `config.yaml:313`). One earlier run spent 1367 s of 1459 s in selection (MEASURED register:221). |
| 4c | Final editorial review | `editorial_planner.py:curate_clips` (VERIFIED :597-599, :612) | LLM | Serial | Results are cached by the digest of the request (VERIFIED :103-111, :135). |
| 6a | Export pre-filter | `export.py:export_all`: the `analyze_clip` loop (VERIFIED `export.py:1376-1433`) → `frame_analyzer.analyze_clip` (VERIFIED `frame_analyzer.py:662-700`) | CPU (ffmpeg samples) + GPU (SCRFD on DirectML under `_INFERENCE_LOCK`, VERIFIED `utils/face_detect.py:17,216`) | **Serial** loop on the main thread | One analysis per clip, with 5 face samples (VERIFIED `frame_analyzer.py:688-693`). |
| 6b | Render, captions and finish | `export.py:export_all._export_one` (VERIFIED `export.py:1459-1552`) runs in `ThreadPoolExecutor(max_workers)`; auto is 4 when there is no NVENC (VERIFIED :1448-1455, :1586). Each clip runs `centre_export.render_centre_clip` (VERIFIED `automation/centre_export.py:148-204`) | CPU: libx264 (VERIFIED `automation/centre_export.py:133`, `automation/post_edit.py:125`, `automation/effects_layer.py:388`) | Clips run in parallel, but each clip's chain is serial (see the next row) | `-threads` is never set on these libx264 commands (VERIFIED `automation/centre_export.py:116-137`), so 4 workers each auto-thread (ASSUMPTION: CPU oversubscription). |
| 6b-i | Captions → PNG | `caption_engine.render_transparent_cards_batch` (VERIFIED `automation/caption_engine.py:309-364`) | CPU (Chromium) | **Global** `_PLAYWRIGHT_LOCK`, and a new Chromium launch on every call (VERIFIED :24, :335-337) | Serialises the caption step of every export worker. |
| 6b-ii | Finish pass | `post_edit.finish_clip` (VERIFIED `automation/post_edit.py:155-227`): silence threshold + silencedetect (2 decodes, VERIFIED :169-170), cut encode at crf 10 (VERIFIED :190-192), LLM edit plan (VERIFIED :236-237; `automation/edit_plan.py:172-173`), effects encode (VERIFIED `automation/effects_layer.py:409-412`), QC (VERIFIED `automation/post_edit.py:243`) | CPU + LLM | Serial within a clip | Per clip: up to 3 libx264 encodes and up to 4 full-decode QCs (VERIFIED `automation/centre_export.py:188,199`, `automation/post_edit.py:209/243`, `automation/orchestrator.py:525`). |
| 6c | SEO | `_seo_worker` → `seo.build_metadata` (VERIFIED `export.py:1212-1216`; `automation/seo/seo.py:242-273`) in `ThreadPoolExecutor(2)` (VERIFIED `export.py:1588`) | LLM (one slot) | Submitted as each export completes (VERIFIED :1607-1610) | The budget is wall-clock time from **submit**: 2×90+30 s (VERIFIED `export.py:1219-1222`, :1632; `config.yaml:231`). The local client timeout is 1200 s (VERIFIED `utils/ai_client.py:491`, `config.yaml:246`). |
| 6d | Instagram fan-out | `export.py:_make_insta_executor` (VERIFIED :1554-1574) | Network | 2 workers | Disabled whenever `release_review.required` is on (VERIFIED :1560-1562, `config.yaml:23`). |
| 7a | Delivery QC | `automation/orchestrator.py:run` (VERIFIED :515-532) → `delivery_qc.check_delivery` (VERIFIED `automation/delivery_qc.py:39-66`) | CPU (full decode) | **Serial** loop | Decodes each clip again (a 3rd to 5th time). |
| 7a' | SEO retry | `seo.retry_failed_seo` for each directory (VERIFIED `automation/orchestrator.py:536-545`) | LLM | Serial | — |
| 7b | Thumbnails | `thumbnail.process_all_thumbnails` (VERIFIED `thumbnail.py:237-295`) → `_generate_source_cover` (VERIFIED :113-159) → `cover_frames.analyse_candidates` (VERIFIED `automation/cover_frames.py:222-261`) → `cover_design.compose_cover` (VERIFIED `automation/cover_design.py:117`) | CPU: 16 serial ffmpeg seeks on the source (VERIFIED `thumbnail.py:134-140`), MediaPipe + EasyOCR with `gpu=False` (VERIFIED `automation/cover_frames.py:66-77`) | **Serial** across clips and frames (VERIFIED `thumbnail.py:248`) | Starts only after every clip has exported and passed QC. |
| 7c | Release review | `release_review.prepare_review` for each clip (VERIFIED `automation/orchestrator.py:570-577`) | IO: sha256 of **the whole source** on every clip (VERIFIED `automation/release_review.py:120-121,131-133`) | Serial | Re-hashes a multi-GB stream once per clip (ASSUMPTION about size; the source is described as 2560x1440 VP9 at `docs/ROADMAP-2026-12.md:50`). |
| 8a | Drive sync | `sync.sync_to_drive` (VERIFIED `automation/orchestrator.py:580-590`) | Network | Serial | — |
| 8b | Upload | `upload.upload_video` loop (VERIFIED `automation/orchestrator.py:660-711`) | Network | Serial | Slots go to clips in `result.exported` order (VERIFIED :643-654). That order is the export **completion** order (VERIFIED `export.py:1600-1605`) and not "best-first" as the comment says (VERIFIED `automation/orchestrator.py:644-645`). |
| 9 | Long-form | `longform.__main__.make_longform` (VERIFIED `automation/longform/__main__.py:22-43`; called at `automation/orchestrator.py:733-760`): LLM plan (VERIFIED `automation/longform/plan.py:109-112`), then `render_plan` with a **serial** segment loop (VERIFIED `automation/longform/render.py:79-85`). Each segment does a loudnorm measure, an encode at crf 12, 2 silence decodes and an encode at crf 18 (VERIFIED :53-70). | LLM + CPU | Serial. It runs only after the upload stage. | The plan took 7 min on VG3 (`docs/ROADMAP-2026-12.md:90`, recorded there, not re-measured). The output folder name uses the wall clock (VERIFIED `automation/longform/__main__.py:35`). |

Cross-cutting facts:
- The export batch folder name uses the wall clock plus a uuid (VERIFIED `export.py:29-31`). That folder is a path only; it is never content.
- The effects plan is seeded with the clip stem (VERIFIED `automation/post_edit.py:237-239`, `automation/effects_layer.py:151`). The SFX synthesis uses seed 7 (VERIFIED `automation/effects_layer.py:279`).
- LLM sampling has no seed anywhere:
  - The editorial route sets no temperature (VERIFIED `automation/editorial_planner.py:125-128`).
  - The edit plan and the long-form plan use temperature 0.3 (VERIFIED `automation/edit_plan.py:173`, `automation/longform/plan.py:112`).
  - The name fix uses temperature 0 (MEASURED register:359).
  - `generate_json` sends only `response_format: json_object`. It sends no `seed` and no `json_schema` (VERIFIED `utils/ai_client.py:470-475`).

---

## 2. Top 8 blocking and serialisation points: parallel and GPU designs

### Global resource budget (DESIGN, with the measurements each number still needs)

| Resource | Limit | Basis |
|---|---|---|
| LLM slots | **1** in-flight request. Every caller goes through one `LLMGate` (a priority queue). | `--parallel 1` (VERIFIED `llama-swap.yaml:202`). A 2nd slot would halve the context per slot (ASSUMPTION: llama.cpp splits `ctx-size` across slots), and discovery prompts need the full context (VERIFIED `config.yaml:315`, `max_transcript_chars: 180000`). |
| VRAM | Measure `LLM_resident` first (Windows counter `\GPU Process Memory(*)\Dedicated Usage` for llama-server). Then `GPU_free = 32 − LLM_resident − 1.0` GB of headroom. Until it is measured, treat `GPU_free ≤ 2 GB` (ASSUMPTION). | The model is 35.2 GB on disk, more than 32 GB of VRAM (VERIFIED `ls`). Whisper turbo is about 1.5-2 GB (ASSUMPTION). SCRFD on DirectML is under 0.5 GB (ASSUMPTION). One AMF session is about 0.2-0.4 GB (ASSUMPTION). |
| GPU job classes | At most 1 whisper process (the existing `_LOCK`), at most 1 SCRFD inference (the existing `_INFERENCE_LOCK`), at most 2 AMF encode sessions. Chromium runs with `--disable-gpu`, so it uses 0 VRAM and renders deterministically. | VERIFIED `automation/speech_alignment.py:16`, `utils/face_detect.py:17`. The AMF and Chromium limits are DESIGN. |
| ffmpeg processes | At most 4 at once. libx264 always gets an explicit `-threads 4`. Analysis decodes get `-threads 2`. | 16 logical CPUs (VERIFIED). No `-threads` is set today (VERIFIED `automation/centre_export.py:116-137`). |
| CPU threads | Total ffmpeg threads ≤ 12 while an LLM request is running, and ≤ 14 otherwise. llama-server keeps 8/12 (VERIFIED `llama-swap.yaml:200-201`); how much CPU it really uses with every layer on the GPU is UNMEASURED. | DESIGN |
| Chromium | One persistent browser for each worker **process**, never shared across threads | The Playwright sync API is serialised by a lock today (VERIFIED `automation/caption_engine.py:24,335`). ASSUMPTION: the sync API is not thread-safe. |

### Global determinism rules (DESIGN; every point below must keep them)

- **D1 Stable order.** A fan-out collects its results by input index. Outputs never follow `as_completed` order. The first fix:
  sort `exported_clips` by selection index before returning (bug: VERIFIED `export.py:1600-1605` plus
  `automation/orchestrator.py:643-654`).
- **D2 Seeds.** `seed = int(sha256(f"{source_fingerprint}|{clip_id}|{stage}")[:8], 16)`.
  - The fingerprint is `speech_alignment._fingerprint` (VERIFIED `automation/speech_alignment.py:24-30`).
  - Every RNG uses this seed: effects already do (VERIFIED `automation/effects_layer.py:151`), and the LLM `seed` will too.
- **D3 No output depends on wall-clock time.** Timestamps live only in `*_at` or `started` evidence fields. Budgets are measured as
  server-side service time, not queue time (see point 5). A timeout records a reason and is never cached.
- **D4 LLM.** Requests are cached by a digest of `(model file name, system, prompt, params, seed)`. This generalises the existing editorial cache
  (VERIFIED `automation/editorial_planner.py:103-111,135`). Proposal: temperature 0 and a fixed seed for SEO, the edit plan and
  the ranker rubric. Editorial temperature is an owner question (Q5).
- **D5 Encodes.**
  - Delivered media stay on libx264 with pinned preset, crf and `-threads`. x264 was chosen over AMF on quality per bit
    (VERIFIED register:203-204).
  - Intermediates are **lossless** (`-c:v ffv1` or `utvideo`), so the final encode does not depend on any GPU encoder.
  - Scaling stays on the CPU (`lanczos`).
  - ASSUMPTION: hardware VP9 decode via d3d11va is bit-exact with the software decoder. Test this before using it (R11).
- **D6 HTML/CSS render.**
  - Fonts come from repo files or pinned hashes. The pattern exists: VERIFIED `automation/stadium_layout.py:24-26`, `automation/caption_design.py:55-59`.
  - `deviceScaleFactor=1`, CSS animations off, `document.fonts.ready` awaited, Chromium `--disable-gpu`.
  - The Chromium version is recorded in the evidence.
- **D7 Per-clip isolation (A2).**
  - Every parallel task returns `Ok(value)` or `Held(reason=f"{type(exc).__name__}: {exc}")`. No task raises into the pool driver.
  - A sibling never sees another clip's failure.
  - This matches the existing pattern at VERIFIED `export.py:1619-1621`.

### Point 1: Download, then transcript, then full-stream RMS: three IO steps in strict series

- **Today:**
  - The caption fetch waits for the full download (VERIFIED `automation/orchestrator.py:376-404`), although the caption routes need only the URL
    (VERIFIED `automation/transcript.py:403-409`).
  - The RMS pass then decodes the whole stream's audio a second time (VERIFIED `pipeline.py:424-429`).
- **Design:**
  - Run `transcript.fetch(url, video_path=None)` (caption routes + name fix on the LLM) **concurrently** with `download`
    in a 2-thread `StageRunner`.
  - When the download finishes, one ffmpeg process extracts `input/<src>/audio16k.wav`. RMS (`_read_audio_rms` gets a `pcm_path` that is already on disk), the
    whisper fallback and the per-range ASR (`transcribe_range`, which can seek in the WAV instead of the video) all read that single WAV.
  - If the caption routes return no segments, the whisper fallback runs after the WAV exists.
- **Limits:** network (download) ∥ LLM slot 1 (name fix) ∥ 1 ffmpeg process, `-threads 2`. GPU work happens only on the fallback path.
- **Isolation:** the source is not per-clip. A failed caption fetch falls back to whisper, and an abort keeps its existing reasons (VERIFIED :386, :404).
- **Determinism:**
  - The transcript does not depend on which finished first, because the name fix runs at temperature 0 (MEASURED register:359).
  - The WAV is keyed by the source fingerprint.
- **Files:** `automation/orchestrator.py` (stages 1c/2 only), `automation/clip_selection/pipeline.py:_extract_audio_rms`, `automation/speech_alignment.py:transcribe_range`.

### Point 2: Editorial alignment runs strictly after discovery, one candidate at a time

- **Today:** `curate_clips` aligns proposals one by one after each discovery round (VERIFIED `automation/editorial_planner.py:572-588`).
  The whisper calls are serialised by `_LOCK` (VERIFIED `automation/speech_alignment.py:403`).
- **Design, as a 2-stage pipeline inside one round:**
  - (a) Pre-extract the range WAVs for every proposal in the shortlist. This is a CPU job with up to 4 ffmpeg processes, or WAV slicing from point 1.
  - (b) A single whisper consumer works through the ranges in **proposal order**. The order is `final_score` descending, ties broken by `source_cue_ids` (VERIFIED sort at :571).
  - (c) Only if the measured `GPU_free ≥ whisper_peak + 1 GB`: overlap section k+1 discovery (LLM) with section k alignment (whisper).
    Otherwise keep the LLM and whisper phases exclusive, which is what happens by accident today.
- **Limits:** LLM 1 slot; whisper 1 process; ffmpeg ≤ 4.
- **Isolation:** each candidate's alignment result is `Ok | Held(reason)`, and a hold goes to `decision["alignment_holds"]` exactly as today (VERIFIED :587-588).
- **Determinism:**
  - The alignment budget (`max_alignment_candidates`) is assigned **before** dispatch in proposal order, so the dispatch result does not depend on timing.
  - `aligned` is rebuilt in proposal order, not completion order.
  - Request cache keys are unchanged.
- **Files:** `automation/editorial_planner.py` (the loop at :572-588 only), `automation/speech_alignment.py` (WAV reuse).

### Point 3: The export pre-filter runs `analyze_clip` serially

- **Today:** a serial loop on the main thread (VERIFIED `export.py:1376-1433`). The pool starts only after that loop (VERIFIED :1586).
- **Design:**
  - Run `analyze_clip` in a `ThreadPoolExecutor(2)`. Each task returns `(index, analysis | Held)`.
  - This is safe: the crop state is thread-local and reset at entry (VERIFIED `frame_analyzer.py:41,672`), and SCRFD is already locked
    (VERIFIED `utils/face_detect.py:216`).
  - Better: stream the work. Submit a clip's render as soon as its analysis is `Ok`.
- **Limits:** 2 analysis threads, each running ffmpeg with `-threads 2`; SCRFD 1.
- **Isolation:** the existing per-clip `export_errors.append` (VERIFIED :1399-1403).
- **Determinism:** `filtered_items` is rebuilt in `items` order (VERIFIED sort at :1371). The reserve queue logic is unchanged.
- **Files:** `export.py:export_all` (:1373-1433 only).

### Point 4: The render chain takes 3 x264 encodes and up to 5 full decodes per clip

- **Today, per clip:**
  - centre render at crf 18, preset medium (VERIFIED `automation/centre_export.py:133`)
  - QC (:188)
  - finish: 2 silence decodes (VERIFIED `automation/post_edit.py:169-170`), a cut encode at crf 10 (:190), the effects encode (VERIFIED `automation/effects_layer.py:388`) and QC (:243)
  - QC (VERIFIED `automation/centre_export.py:199`)
  - QC again in the orchestrator (VERIFIED `automation/orchestrator.py:525`)
  - an A/V probe (VERIFIED `export.py:1550`)
- **Design:**
  1. **Plan before you encode.** The silence plan needs only audio. Run `detect_silences` and `silence_threshold` on the range WAV
     (from point 1) **before** the centre render.
  2. Build one filter graph: centre composition + `trim/concat` keeps + effects + B-roll card + progress bar.
     The result is **one delivery encode** with libx264 `-threads 4`.
  3. Where an intermediate is still needed (the effects fallback), it is lossless ffv1, not x264 at crf 10.
  4. QC runs **once**, on the final file, and writes `_qc.json` with `media_sha256`.
  5. The orchestrator's loop (VERIFIED :515-531) reuses `_qc.json` when its hash matches the file. Release review already checks that match
     (VERIFIED `automation/release_review.py:164-166`). This merges duplicated checks of the same predicate, which A1 asks for; it does not add a gate.
  6. GPU option, only after owner Q3:
     - `h264_amf` for previews (`tools/effects_preview.py`) and Premiere mezzanines, never for delivery.
     - Decode the 1440p60 VP9 source with `-hwaccel d3d11va` only after R11 shows the output is bit-exact.
- **Limits:**
  - At most 3 export workers × (1 x264 process at `-threads 4`).
  - At most 2 AMF sessions, previews only.
  - The LLM edit-plan request goes through `LLMGate` at priority 2.
- **Isolation:**
  - Today a failed finish keeps the plain render (VERIFIED `automation/post_edit.py:221-227`).
  - In the new design, a failed graph build or encode retries with the graph **without** effects/cards (trim only). If that also fails, it retries the plain composition. Each step is recorded in `_finish.json`.
- **Determinism:** pinned x264 settings and thread count (D5); the effects seed already exists (VERIFIED `automation/effects_layer.py:151`).
- **Files:** `automation/centre_export.py`, `automation/post_edit.py`, `automation/effects_layer.py`, `automation/orchestrator.py:515-531`.
- **Conflicts with wave 1** (section 4), so this point runs in wave 2.

### Point 5: The single LLM slot is shared by SEO, the edit plan and the name fix, with a wall-clock budget that counts queue time

- **Today:**
  - Export workers call `plan_with_llm` (VERIFIED `automation/post_edit.py:236-237`).
  - SEO runs in its own 2-thread pool (VERIFIED `export.py:1588`).
  - The server takes 1 request at a time (VERIFIED `llama-swap.yaml:202`).
  - The SEO budget counts from submit, so queue time counts against it (VERIFIED `export.py:1610,1632`).
  - When the budget expires the clip gets template metadata (VERIFIED :1637-1642), and release review then marks it `NEEDS_OWNER`
    (VERIFIED `automation/release_review.py:173-176`).
  - `fut.cancel()` cannot stop a call that is already running (VERIFIED :1634; ASSUMPTION: Python `Future.cancel` semantics). The abandoned
    request keeps holding the slot for up to 1200 s (VERIFIED `utils/ai_client.py:491`, `config.yaml:246`).
  - **So whether a clip gets LLM metadata or a template depends on wall-clock time.** This is the main determinism defect.
- **Design: `utils/llm_gate.py`.**
  - One process-wide `PriorityQueue`.
  - Priorities: 0 = editorial, 1 = SEO, 2 = edit plan, 3 = ranker rubric, 4 = long-form plan. Ties go to `(clip selection index, stage)`.
  - A request's budget starts when it **leaves the queue** (the service-time budget).
  - The HTTP client timeout equals that budget. There are no orphan requests.
  - Every request carries `seed` (D2) and `temperature` (D4). The llama.cpp server accepts `seed` in the request body (ASSUMPTION: verify with one curl).
  - The response cache (D4) lives in `<shorts batch>/.llm-cache/` and is keyed by the digest.
- **Limits:** exactly 1 request in flight. The queue depth is unbounded, but each item has its own service budget.
- **Isolation:**
  - A timeout or error is that clip's `Held` reason, carried to `seo_error` (A13).
  - Siblings keep their place in the queue.
- **Determinism:** with the cache, a re-run gives byte-identical metadata. Without the cache, temperature 0 plus the seed makes it reproducible to the extent llama.cpp
  sampling is (ASSUMPTION: GPU batch nondeterminism can still change logits; R9 measures this).
- **Files:** NEW `utils/llm_gate.py`. Small call-site changes in `utils/ai_client.py:generate_json` (seed pass-through) and `export.py:1586-1651`.

### Point 6: Thumbnails run serially after the whole batch, with 16 seeks per clip and CPU OCR

- **Today:**
  - One clip at a time (VERIFIED `thumbnail.py:248`).
  - 16 separate ffmpeg seek-decodes of the 1440p source (VERIFIED :134-140).
  - EasyOCR on the CPU (VERIFIED `automation/cover_frames.py:77`) and MediaPipe, both as global singletons (VERIFIED :59-70).
- **Design (folded into module (i), section 3):**
  - **Frame picking needs only the source range, not the cover text.** Run it per clip right after that clip's render, in a
    **ProcessPool(2)**: each worker process owns its MediaPipe, EasyOCR and Chromium, so no thread-safety assumption is needed.
  - Use **one** ffmpeg call per clip: `-ss start -t dur -vf "fps=N/dur,scale=..."` gives N frames from a single decode.
  - Composition (template render) waits only for that clip's SEO `cover_text`.
- **Limits:**
  - 2 cover processes, each with 1 ffmpeg at `-threads 2`.
  - Chromium is software-rendered.
  - EasyOCR stays on the CPU (torch has no ROCm on Windows; ASSUMPTION).
- **Isolation:** a failed cover is that clip's `result.failures` entry. Policy C8 still applies: an invalid cover means the video uploads without one
  (VERIFIED register:138).
- **Determinism:**
  - Frames come from a fixed timestamp grid.
  - The ranker uses deterministic metrics with ties broken by `(timestamp, variant_id)`.
  - Templates are picked by content type (`docs/ROADMAP-2026-12.md:84`: "deterministic per content type … never random").
- **Files:** NEW `automation/thumbs/*` (wave 1, agent A). The orchestrator hook comes in wave 2.

### Point 7: Release review re-hashes the source for every clip, and QC is decoded again

- **Today:**
  - `_base_paths` includes `source` (VERIFIED `automation/release_review.py:120-121`).
  - `_hashes` runs sha256 on every path (VERIFIED :131-133), for every clip in a serial loop (VERIFIED `automation/orchestrator.py:572-577`).
- **Design:**
  - Memoise `sha256(source)` by `_fingerprint` (path, size, mtime_ns; VERIFIED `automation/speech_alignment.py:24-30`) in a per-run dict.
  - Compute that hash once in a background thread that starts when the download completes.
  - Prepare reviews in a `ThreadPoolExecutor(4)`. This is IO-bound and every review writes only its own files (ASSUMPTION: no shared file per batch; verify `prepare_review` writes).
- **Limits:** IO only; 4 threads.
- **Isolation:** the existing `try/except (OSError, ValueError)` per clip (VERIFIED :574-577).
- **Determinism:** the hash value is identical, and the review digest is `sort_keys` JSON (VERIFIED `automation/release_review.py:215-218`).
- **Files:** `automation/release_review.py:_hashes`, `automation/orchestrator.py:570-577`.

### Point 8: Long-form segments render serially, and stage 9 waits for the uploads

- **Today:**
  - The segment loop is serial (VERIFIED `automation/longform/render.py:79-85`). Each segment does 2 x264 encodes, a loudnorm measure and 2 silence decodes (VERIFIED :53-70).
  - Stage 9 starts only after stage 8b (VERIFIED `automation/orchestrator.py:728-760`).
- **Design:**
  - Render segments in a `ThreadPoolExecutor(3)` of ffmpeg processes at `-threads 4`. Each task writes `partNN.mp4` and returns its info **by index**.
  - Chapters and the cursor are computed afterwards, in index order (the current logic at :82-85).
  - The intermediate becomes lossless ffv1 instead of crf 12.
  - Start the stage 9 **LLM plan** when the Shorts SEO queue is empty (`LLMGate` priority 4).
  - Run the stage 9 **render** concurrently with 8a/8b: upload is network-bound and render is CPU-bound.
  - The Premiere handoff (`docs/ROADMAP-2026-12.md:95-96`) reads the same parts.
- **Limits:** 3 ffmpeg processes × 4 threads, reduced to 2 processes while Shorts export is active; LLM 1.
- **Isolation:** stage 9 already never touches the Shorts (VERIFIED :759-760). A failed segment fails only the long-form run, with the segment index and reason.
- **Determinism:**
  - Chapter order follows the plan index.
  - The output folder should be `edit_id = sha256(plan.json)[:12]` instead of `time.strftime` (VERIFIED `automation/longform/__main__.py:35`).
- **Files:** `automation/longform/render.py`, `automation/longform/__main__.py`, `automation/orchestrator.py:728-760`.

---

## 3. Interface specs for the three new modules

Shared wave-0 helper (first commit, at most 80 lines; owner: agent A). File: NEW `automation/html_render.py`.

```python
class RenderUnavailable(RuntimeError): ...   # Chromium/Playwright missing: carries type+message (A13)
class RenderOverflow(ValueError): ...        # content does not fit the measured box

def render_html(html: str, *, size: tuple[int, int], out_png: Path, transparent: bool,
                assets_dir: Path, measure_js: str | None = None) -> dict:
    """Render one HTML document to PNG. Returns {"sha256", "size", "measure", "chromium_version"}.
    Uses caption_engine._PLAYWRIGHT_LOCK (import, never edit caption_engine.py), Chromium
    --disable-gpu, deviceScaleFactor=1, waits document.fonts.ready; raises RenderOverflow when
    measure_js returns falsy (same contract as caption_engine.py:348-350)."""
```

The dry run stubs `automation.html_render.render_html` with one patch line in `dry_run.py`. Owner: agent A. This follows the existing pattern
for captions (VERIFIED `dry_run.py:917`).

### (i) Thumbnail engine: `automation/thumbs/`

Files:
- `frames.py`: frame picker.
- `templates/{shock,verdict,funny,hottake}.html` + `templates/base.css`: own CSS and SVG icons, no external assets.
- `render.py`: template renderer.
- `engine.py`: batch API.

```python
class CoverError(ValueError): ...
class NoUsableFrame(CoverError): ...      # no frame passes face/overlay checks for ANY template
class CoverTextInvalid(CoverError): ...   # not 1-3 words (rule exists: thumbnail.py:125-126)

@dataclass(frozen=True)
class FrameCandidate:
    t: float; path: str; face: list[int] | None; upscale: float       # upscale needed for the template slot
    sharpness: float; eyes_open: float; gaze_down: float; yaw: float; energy: float
    host_similarity: float | None                                     # utils/face_matcher (photos/), None = unavailable
    overlay_mask_coverage: float

def pick_frames(source: Path, start: float, end: float, *, count: int = 24,
                scratch: Path, seed: int) -> list[FrameCandidate]:
    """One ffmpeg decode of [start,end] → `count` frames on a fixed grid; MediaPipe + EasyOCR as
    cover_frames.analyse_face/detect_text_boxes (import, do not edit). Sorted by (-score, t)."""

def choose_template(content_type: str) -> str:
    """moment→'shock', debate→'hottake', comedy→'funny', news→'verdict' (classes from
    automation/clip_selection/content_type.py:12-15). Pure function, no randomness."""

def render_cover(template: str, frame: FrameCandidate, text: str, *, fmt: Literal["9:16", "16:9"],
                 out_png: Path) -> dict:
    """HTML/CSS → PNG via html_render.render_html. Title centred, gradient fill + outline + glow,
    max 3 words, Oxanium/approved font only. Returns the design dict for _cover.json["design"]."""

def build_covers(clip: Path, *, variants: int = 3, fmt: str = "9:16",
                 rank_fn: Callable | None = None) -> CoverBatchResult:
    """Reads <clip>_edit.json + <clip>_metadata.json; writes <stem>_covers/vNN.png,
    <stem>_cover_rank.json, and installs the rank-1 variant as <stem>_thumb.jpg + <stem>_cover.json
    (names bound by release review: automation/release_review.py:121,123)."""
```

**Input JSON** (read from the existing sidecars; no new contract):
`{"edit": {"source_path": str, "source_start": float, "source_end": float}, "metadata": {"cover_text": str, "title": str}, "content_type": "moment|comedy|debate|news"}`.

The `content_type` source has to be passed into the edit sidecar or classified again from `display_text`. It is classified again with
`classify_content_type` (deterministic regex, VERIFIED `automation/clip_selection/content_type.py:17-40`) to avoid touching `export.py`.

**Output `<stem>_cover_rank.json`:**
```json
{"schema_version": 1, "engine": "thumbs-v1", "format": "9:16",
 "variants": [{"variant_id": "v01", "template": "shock", "frame_t": 12.4, "png": "…/v01.png",
               "sha256": "…", "metrics": {"face_sharpness": 0.71, "upscale": 1.18, "...": 0}}],
 "ranking": {"order": ["v02", "v01", "v03"], "method": "ranker-v1", "weights_version": "w1"},
 "installed": "v02", "review_status": "NOT CHECKED"}
```

**Rules (DESIGN):**
- A frame needing more than 1.3× upscale is not allowed in a large-face slot. That comes from plan B1 (`docs/PLAN-2026-12-12-value-and-premiere.md:43`); today's value is 2.0
  (VERIFIED `automation/cover_design.py:29`).
- That limit is a **template feasibility** rule, not a new hold (A1): the engine switches to the `frame` layout, which shows the native 16:9 frame at ≤ 1.0×.
- `NoUsableFrame` is raised only when the overlay mask makes every template infeasible. The existing chat-free requirement is VERIFIED at `automation/cover_frames.py:245-247`.
- No faces except the host:
  - `host_similarity` uses the existing `utils/face_matcher` (SCRFD + LAB histogram, `photos/p1..p5.png` exist; VERIFIED `utils/face_matcher.py:13,42`, `ls photos`).
  - It is a weak matcher (ASSUMPTION), so it is a ranking penalty plus an evidence flag. It is a hard exclusion only if the owner says yes (Q2).
- Sizes:
  - 9:16 is 1080×1920 (VERIFIED `automation/cover_design.py:24`).
  - 16:9 is 1280×720 (ASSUMPTION: YouTube's recommended size).
  - JPEG ≤ 2 MB (ASSUMPTION: the YouTube `thumbnails.set` limit).
- Safe areas: no title below y=1580 on 9:16 (VERIFIED `automation/cover_design.py:26`). The empty dark bottom band is removed (plan B4).

**Errors:** `CoverError` subclasses only. Each one carries `type(exc).__name__: message` into `ThumbnailBatchResult.failures`
(VERIFIED `thumbnail.py:292-294`).

**Acceptance tests** (`tests/automation/test_thumbs_engine.py`):
1. `test_choose_template_is_pure`: same input, same output; all 4 content types map to the expected templates.
2. `test_pick_frames_single_decode`: patch `subprocess.run`, assert exactly 1 ffmpeg call per clip.
3. `test_upscale_rule_switches_layout`: a tiny-face fixture gives the `frame` layout with upscale ≤ 1.0 and no exception.
4. `test_render_deterministic`: render the same spec twice and get equal sha256 (on the same machine).
5. `test_title_legible_at_feed_size`: downscale to 270×480; EasyOCR's reading of the title has similarity ≥ 0.8 to `cover_text`.
6. `test_text_overflow_raises_render_overflow`: 3 long words that cannot fit shrink first, then raise; the text is never clipped.
7. `test_release_review_still_binds_thumb`: after `build_covers`, `release_review._build` hashes `_thumb.jpg` and `_cover.json`.
8. `test_failure_isolated`: one clip raising `NoUsableFrame` leaves the other covers installed.
9. Plus pytest and `dry_run.py` green (root `AGENTS.md`).

### (ii) End-of-clip B-roll card renderer: `automation/broll/`

Files:
- `grounding.py`: extracts and checks the facts a card may show.
- `cards.py`: plans and renders cards.
- `templates/{stat,quote,poll}.html` + `base.css`.

```python
class GroundingError(ValueError): ...     # a card value is not in the clip's words
class CardUnavailable(RuntimeError): ...  # renderer missing; finish continues without card (A13 reason kept)

@dataclass(frozen=True)
class CardSpec:
    kind: Literal["stat", "quote", "poll"]
    lines: tuple[str, ...]                # display text, Roman Hinglish
    numbers: tuple[str, ...]              # every digit run shown, verbatim tokens
    source_word_ids: tuple[int, ...]      # indices into the clip's output words
    start: float; duration: float         # output seconds, inside [clip_end-2.0, clip_end]

def extract_facts(words: list[dict]) -> list[dict]:
    """words = post_edit.output_words(...) items {start,end,text}. Returns number tokens with
    ±4-word context, verbatim. No number words are converted to digits (no inference)."""

def plan_card(words: list[dict], duration: float, *, seed: int,
              allowed: tuple[str, ...] = ("stat", "quote")) -> CardSpec | None:
    """Deterministic: stat if a number token exists in the last 60% of the clip, else quote of
    the payoff line (last complete sentence), else None. Never calls the LLM in v1."""

def verify_grounding(spec: CardSpec, words: list[dict]) -> None:
    """Raises GroundingError unless every digit run in spec.lines ∈ spec.numbers and every
    numbers[i] == words[source_word_ids[j]]['text'] token-for-token."""

def render_card(spec: CardSpec, out_png: Path) -> dict:
    """1080 x ≤504 transparent PNG via html_render.render_html; returns {sha256,size,box}."""

def card_event(spec: CardSpec, png: Path, box: tuple[int, int, int, int]) -> "effects_layer.Event":
    """Event(kind="card", start, duration, cue=" ".join(spec.lines), image=str(png), extra={"box": box})."""
```

**Placement (DESIGN, default pending Q1):**
- Overlay only, with no change to duration. The timeline, the edit map and the QC expected duration stay unchanged.
- The box sits in the top blurred band, y ∈ [96, 600]. The 16:9 frame starts at y=656 (VERIFIED `automation/centre_export.py:27`) and captions sit at 1232-1504
  (VERIFIED :31), so the card covers neither the face nor the captions.
- It shows during the final ≤ 2.0 s with a 0.15 s alpha fade.
- It is silent: no audio is added. AGENTS says no music, and no SFX are needed.
- Gameplay compositions return `None` in v1 (ASSUMPTION: safest).

**Integration (the only edits to existing files):**
- `effects_layer.build_command`: one `elif event.kind == "card"` branch that overlays the PNG at `extra["box"]` with a fade.
  It sits beside the existing `stock` and `meme` branches (VERIFIED `automation/effects_layer.py:326,348`).
- `post_edit._render_effects`: append the card event after planning (VERIFIED `automation/post_edit.py:234-239`).
- A config gate `export.finish.broll: {enabled: false, kinds: [stat, quote]}`.

**Errors:**
- `GroundingError` means the card is dropped, and the reason is written into `_finish.json["broll"]`. It is not a clip hold, because a card is decoration (A1).
- `CardUnavailable` means the same.
- An effects-render failure already falls back to the trim-only pass (VERIFIED `automation/post_edit.py:199-202`).

**Output evidence** (inside `_finish.json`):
`{"broll": {"status": "rendered|none|dropped", "kind": "stat", "lines": [...], "numbers": ["64"], "source_word_ids": [41], "png_sha256": "…", "reason": null}}`.

**Acceptance tests** (`tests/automation/test_broll_cards.py`):
1. `test_no_number_no_stat_card`: a transcript with no digits never yields `kind="stat"`.
2. `test_verify_grounding_rejects_invented_number`: a spec with "65" and words containing "64" raises `GroundingError`.
3. `test_numbers_verbatim_property`: for 200 random word lists, every digit run in the rendered spec text appears in the words (hypothesis-style loop, fixed seed).
4. `test_card_box_avoids_frame_and_captions`: box ∩ `FRAME` = ∅ and box ∩ [1232, 1504] = ∅.
5. `test_card_inside_last_two_seconds`.
6. `test_effects_command_with_card_keeps_duration`: `build_command` keeps `-t` equal to the duration, and the input count grows by exactly 1.
7. `test_plan_card_deterministic`: same words and seed give an identical `CardSpec`.
8. `test_card_failure_keeps_finish`: a `render_card` raise still produces `status="finished"` with `broll.status="dropped"`.
9. Plus `tools/eval_edit_plan.py` before and after (plan C4, `docs/PLAN-2026-12-12-value-and-premiere.md:54`), pytest and dry run.

### (iii) Variant ranker: `automation/ranker/` (stateless and deterministic; no LLM in v1)

Files:
- `metrics_image.py`: image metrics.
- `metrics_text.py`: hook text metrics.
- `rank.py`: scoring and ordering.
- `weights.json`: versioned weights.
- `tools/rank_variants.py`: CLI.
- `evals/ranker/cases.json`: eval cases.

```python
class RankerInputError(ValueError): ...   # missing/invalid metric input; carries field name

def image_metrics(png: Path, *, face_box: list[int] | None, title: str, safe_area: tuple) -> dict:
    """Deterministic, CPU: face_sharpness (Laplacian var, log-scaled), upscale (passed in),
    title_contrast (WCAG ratio title fill vs local bg), ocr_similarity (EasyOCR at feed size,
    gpu=False), safe_area_violation_px, text_area_ratio, word_count."""

def hook_metrics(words: list[dict], duration: float) -> dict:
    """first_word_latency_s, words_in_first_2s, hook_token_hits (fixed lexicon from
    effects_layer.MEME_CUES/STOCK_CUES patterns, read-only), ends_on_word_edge (bool),
    duration_fit (vs clip_selection.output_min/max_duration)."""

def rank_variants(variants: list[dict], *, kind: Literal["cover", "hook"],
                  weights_version: str = "w1") -> dict:
    """variants: [{"variant_id": str, "metrics": dict, "hard": {"chat_free": bool, ...}}].
    Score = Σ w_i·clip01(m_i); hard flags only demote (never delete: A1). Order by
    (-score, variant_id). Returns {"order": [...], "scores": {...}, "weights_version", "method":"ranker-v1"}."""
```

**Input JSON:**
`{"kind": "cover|hook", "variants": [{"variant_id": "v01", "metrics": {"<name>": number}, "hard": {"chat_free": true, "host_match": null}}]}`.
**Output JSON:** see the `ranking` block in (i). `hook` uses the same shape.

**Rules (DESIGN):**
- There is no persistence and no learner. Learning belongs only to `shorts_intelligence` (VERIFIED `automation/AGENTS.md:15-25`).
- The ranking **decides** which variant installs as `_thumb.jpg` on a Short (A5: it must decide something). Shorts have no thumbnail A/B
  (`docs/PLAN-2026-12-12-value-and-premiere.md:48`).
- For long-form, the top 3 are written for the owner's manual Test & Compare.
- Weights change only through a new `weights_version` that passes `evals/ranker/cases.json`. The gate is: the agreement with owner-labelled pairs does not fall, and it reaches ≥ 0.7 before
  the first switch (ASSUMPTION/A7: the threshold is not measured yet).
- An optional Qwen text rubric is a v2 feature, off by default, and goes through `LLMGate` with the cache and seed. Correction 2026-12-13: Qwen4 does read images, the server loads its `mmproj`
  (`docs/PLAN-2026-12-12-value-and-premiere.md:24`; VERIFIED there is no mmproj flag in `llama-swap.yaml:193-214`).

**Errors:** `RankerInputError` only. A missing metric is an error, never a silent 0 (A13).

**Acceptance tests** (`tests/automation/test_ranker.py`):
1. `test_rank_is_deterministic`: two calls give identical output, including on ties.
2. `test_tie_break_by_variant_id`.
3. `test_hard_flag_demotes_not_deletes`.
4. `test_missing_metric_raises`.
5. `test_image_metrics_stable`: a fixture PNG gives the same metrics dict twice.
6. `test_ocr_similarity_detects_illegible_title`: a low-contrast fixture scores below a legible one.
7. `test_no_db_written`: the run creates no `*.db`, `*.sqlite` or other file outside the output path.
8. `test_eval_cases_agreement`: `tools/rank_variants.py --eval` reports agreement and exits non-zero if it is below the stored baseline.

---

## 4. File ownership and merge-conflict map (wave 1: three agents in parallel)

| File | Agent A (thumbnails) | Agent B (B-roll) | Agent C (ranker) | Others / later |
|---|---|---|---|---|
| `automation/html_render.py` (NEW) | **OWNS** (wave 0, first commit) | import only | — | — |
| `automation/thumbs/**` (NEW) | **OWNS** | — | — | — |
| `automation/broll/**` (NEW) | — | **OWNS** | — | — |
| `automation/ranker/**`, `tools/rank_variants.py`, `evals/ranker/**` (NEW) | import only (via `rank_fn`) | — | **OWNS** | — |
| `tests/automation/test_thumbs_*.py` / `test_broll_*.py` / `test_ranker*.py` | own file | own file | own file | — |
| `thumbnail.py` | **EDIT**: `_generate_source_cover` delegates to `thumbs.engine.build_covers` when `thumbnail.engine: thumbs-v1` (≤ 30 lines) | forbidden | forbidden | — |
| `automation/effects_layer.py` | forbidden | **EDIT**: the `card` branch in `build_command` only (≤ 25 lines) | forbidden | wave 2 (point 4) |
| `automation/post_edit.py` | forbidden | **EDIT**: `_render_effects` card hook only (≤ 15 lines) | forbidden | wave 2 (point 4) |
| `config.yaml` | `thumbnail:` block only | `export.finish.broll` sub-block only | none | — |
| `dry_run.py` | **one** patch line for `html_render.render_html` | forbidden | forbidden | — |
| `automation/cover_frames.py`, `automation/cover_design.py` | import only (spotlight-v2 stays as the fallback) | forbidden | forbidden | — |
| `automation/caption_engine.py` | import `_PLAYWRIGHT_LOCK` only | import only | forbidden | — |
| `export.py`, `automation/orchestrator.py`, `automation/centre_export.py`, `utils/ai_client.py` | **forbidden** | **forbidden** | **forbidden** | wave 2: points 1-5, 7, 8 (one agent at a time, this order: point 5 `llm_gate` → 3 → 1 → 7 → 4 → 8 → 2) |
| `automation/release_review.py`, `youtube_delivery.py`, `upload.py`, `scheduler.py`, `shorts_intelligence/**` | forbidden | forbidden | forbidden | release_review: wave 2 point 7 only |
| `face_os/**` | **never** | **never** | **never** | never (`.claude/skills/shorts-automation-guardrails/SKILL.md:9`) |
| `requirements.txt` | no new dependencies (playwright, easyocr, mediapipe and onnxruntime-directml are already there: VERIFIED `requirements.txt:32,37,38,45`) | same | same | — |
| `cancer-register.md`, skills, `docs/ROADMAP-2026-12.md` | forbidden; the lead updates them after merge | same | same | lead |

**Merge order: C → A → B.**
- C has no edits to existing files.
- A depends on C only through an injectable `rank_fn`. Until C lands, A's fallback orders by `(-frame_score, t)` and records
  `ranking.method="frame-score-fallback: ImportError"` (A13: the reason is visible).
- B depends only on `html_render.py`, from A's wave-0 commit.
- Every PR must pass the root `AGENTS.md` gates (pytest without face_detect, plus `dry_run.py`).

---

## 5. Risks, and how an automated test detects each

| # | Risk | Detection (automated) |
|---|---|---|
| R1 | Chromium renders differ between runs or after a Playwright upgrade (fonts, AA) | `test_render_deterministic` (sha256 equal, same machine). A cross-version golden test with mean abs diff ≤ 1/255; the Chromium version is recorded in the evidence |
| R2 | The new HTML renders contend for `_PLAYWRIGHT_LOCK` with captions, or deadlock | A test calls `render_html` and `render_transparent_cards_batch` from 3 threads; all finish within 60 s with identical outputs |
| R3 | A B-roll card shows an invented or changed number | `test_verify_grounding_rejects_invented_number` + `test_numbers_verbatim_property` |
| R4 | A thumbnail shows a real cricketer (a broadcast face in the stream frame) | A fixture with a non-host face gives `host_similarity` below the threshold, so the variant is demoted (or excluded after Q2). A test asserts it is never rank 1 |
| R5 | A blurry face, upscaled more than 1.3× | `test_upscale_rule_switches_layout`; the `_cover_rank.json` metric `upscale ≤ 1.3` is asserted for large-face templates |
| R6 | A card covers the face or the captions | `test_card_box_avoids_frame_and_captions` |
| R7 | A card breaks the delivery QC duration or true peak | `test_effects_command_with_card_keeps_duration`, plus the dry run. A card adds no audio, so the true peak is unchanged |
| R8 | New cover files break the release-review hash binding | `test_release_review_still_binds_thumb` |
| R9 | LLM outputs are not reproducible even with seed and temperature 0 | A test with a fake server asserts that `seed` and `temperature` are sent and that the cache hit returns identical bytes. A manual measurement (2 identical real calls) is recorded in the register |
| R10 | VRAM oversubscription when whisper and the LLM overlap (point 2c) | A unit test asserts `GpuBudget` never admits more than 1 whisper and blocks overlap when `GPU_free` is below the peak. The measured `LLM_resident` must be recorded before 2c is enabled |
| R11 | Hardware VP9 decode or AMF changes pixels and breaks determinism | A test decodes a 2 s fixture in software and with d3d11va and compares framemd5 (kept off until equal). AMF stays out of the delivery path |
| R12 | Export completion order leaks into slot order (exists today) | A test fakes reversed completion order and asserts `result.exported` equals the selection order |
| R13 | The SEO budget counts queue time, so metadata becomes a template depending on timing (exists today) | A test with a fake slow LLM and 3 clips asserts the budget starts at dequeue and leaves no orphaned in-flight request |
| R14 | CPU oversubscription from unthreaded x264 slows every clip | A test asserts every libx264 command carries `-threads`. A wall-clock benchmark is recorded (not asserted) |
| R15 | The ranker becomes theatre telemetry (A5) | A test asserts that the rank-1 `variant_id` equals the installed `_thumb.jpg` source |
| R16 | Text overflow on long Hinglish words | `test_text_overflow_raises_render_overflow` |

## 6. Owner questions (only the blocking ones)

1. **B-roll placement:** may the end card be an **overlay** in the top blurred band during the last ≤ 2 s (no duration change; the
   default here)? Or do you want an **appended** 1.5 s end card, which changes the duration, captions timeline and QC?
2. **Host-only faces:** may `photos/p1..p5.png` be treated as your identity reference, so that frames whose main face does not match are
   **excluded** (not just ranked lower)? The matcher is weak (a colour histogram), so it will sometimes exclude good frames.
3. **GPU encoding:** keep libx264 for every delivered Short and long-form (current policy) and use AMF only for previews and Premiere
   mezzanines? Or allow `h264_amf` for delivery if a measured quality score (VMAF/SSIM) matches x264?
4. **Chat cards:** is downloading the live-chat replay allowed? Without it a chat-reaction card cannot be grounded, and v1 ships
   only stat and quote cards.
5. **LLM determinism:** may editorial discovery and review run at temperature 0 with a fixed seed? This changes today's pick behaviour, which uses
   the server's default temperature. It would be measured with the existing eval before it ships.
