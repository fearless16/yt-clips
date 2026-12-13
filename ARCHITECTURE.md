# Architecture

16:9 cricket live stream → 9:16 Shorts and a long-form edit. Face OS, the portrait-studio system that
used to share this repo, moved to its own project (`../face-os`) on 2026-12-13.

---

## Cricket pipeline (`automation/`)

`automation/orchestrator.py` `run()` is an ordered list of stages. Each stage is one
function in `automation/stages/` (`ingest`, `select`, `export`, `package`, `publish`,
`finish`) and shares one `RunState` (`stages/state.py`). There are
**9 independently-skippable phases**. Every phase is wrapped in `run_phase()`
(see *Observability* below) so a structured `stage` + `duration_ms` + `status`
record is emitted on success **and** failure, all correlated by a per-run
`run_id`.

| Phase | Stage key | Module | Notes |
|------|-----------|--------|-------|
| 0 | `transcript_fetch` | `automation/transcript.py` | YouTube transcript API → yt-dlp VTT; skips Whisper if segments found |
| 1 | `download` (`drive_pull`) | `download.py` / `sync.py` | yt-dlp + aria2c; or pull inputs from Google Drive |
| 2 | `transcribe` | `transcribe.py` | whisper.cpp (ROCm/Vulkan GPU, `utils/whisper_cpp.py`); the only ASR engine, also used for clip word alignment |
| 3 | `highlight` | `automation/clip_selection/pipeline.py` | audio RMS + transcript scoring + LLM refinement |
| 4 | `export` | `export.py` + crop planner | 9:16 crop + encode |
| 5 | `seo` | `automation/seo/seo.py` | LLM cricket-aware SEO (escalate-not-degrade) |
| 5.5 | `thumbnails` | `thumbnail.py` | thumbnail generation |
| 6 | `sync` | `sync.py` | Google Drive backup |
| 7 | `upload` | `upload.py` | YouTube Data API v3 + jittered scheduling |
| 8 | `analytics` | `automation/seo/analytics.py` | performance metrics → SEO learning feedback |

Crop planning during export uses `frame_analyzer.py`: **SCRFD/YuNet** via
`utils/face_detect.py` + `face_recognition` identity match + EMA crop. (The
CUDA-only premium analyzer/renderer and super-resolution were removed on
2026-12-07.)

> **Note:** there is **no Haar Cascade** anywhere in the pipeline. The cheap
> detector is SCRFD/YuNet (ONNX, CPU). A regression test
> (`tests/test_pipeline_face_gpu_runtime.py`) guards against reintroducing Haar.

### Module Ownership (clip pipeline)

| Concern | Owner module(s) | Key entry points |
|---|---|---|
| Stage order | `automation/orchestrator.py` | `run()` |
| The stages and their shared state | `automation/stages/` | `RunState`, one function per stage |
| Clip rendering | `export.py` | `export_clip()`, `export_all()` |
| Encoder choice, probes, strategy, filter graph | `automation/render/` | `get_best_encoder()`, `build_enhance_stack()` |
| Shorts layouts | `automation/compositions.py` | `COMPOSITIONS`: one entry per layout |
| Effects on a Short | `automation/effects_layer.py` | `EFFECTS`: one entry per effect |
| Config | `utils/config.py` | `load_config()`, read at call time, never stored at import |
| Font files | `utils/fonts.py` | `BUNDLED`, `EFFECTS`, `missing()` |
| Dry run | `dry_run.py`, `automation/dryrun/` | fakes for media, network and AI; checks; report |
| Structured logging | `utils/logger.py` | `get_logger()`, `run_phase()`, `new_run_id()` |
| LLM orchestration | `utils/ai_client.py` | `AIClient.generate_text()`, `generate_fastest_first()` |
| Resilience primitives | `utils/resilience.py` | `CircuitBreaker` |
| SEO generation | `automation/seo/seo.py` | `generate_clip_seo()`, `process_all_seo()` |
| Cricket facts | `automation/seo/cricket_context.py` | `correct_cricket_spelling()`, `find_canonical_entities()` |
| Shorts outcomes | `shorts_intelligence/`, `automation/seo/analytics.py` | `ShortsIntelligence`, `sync_clip_performance_from_youtube()` |
| Transcription | `transcribe.py`, `automation/transcript.py`, `utils/transcript_postproc.py` | `transcribe()`, `fetch()`, `correct_segments()` |
| Upload | `upload.py` | `upload_video()` |
| Crop planning | `frame_analyzer.py` | `FaceDetector`, `analyze_clip()` |

### Reliability & quality behaviors (2026 overhaul)

- **Observability:** `run_phase()` emits start/ok/failed records with
  `stage, status, phase, phase_index, phase_total, run_id, duration_ms,
  error_type, metadata`; failures are logged at the site with `exc_info` (full
  traceback) instead of a bare warning at exit.
- **LLM orchestration:** `generate_fastest_first()` now routes every candidate
  through the shared token-bucket + circuit-breaker, honors HTTP 429
  `Retry-After` (per-provider cooldown), and keeps slow-but-valid responses
  (tier deadline instead of a 5 s `result()` timeout). On total failure it
  returns empty so callers **escalate**, never silently degrade.
- **SEO (escalate-not-degrade):** no generic/template fallback. On unparseable
  output it retries with a stricter JSON-only prompt via the failover chain;
  if still failing the clip is **queued**
  (`{clip}_seo_failed.json`, no `_metadata.json` → upload skips it). Shorts keep
  the LLM's short description; player/team/venue names are corrected on the
  transcript **and** title/scorecard before generation; the IPL season is
  derived from the clock (no hardcoded year).
- **Transcription:** cricket spelling correction is centralized
  (`utils/transcript_postproc.py`) and applied to **all** sources (api/vtt/
  whisper), with a guarded lexicon (no `sky→SKY` / `stark→Starc` corruption) and
  validated LLM corrections.
- **Shorts Intelligence:** accepts only the channel's exact Shorts shelf, joins
  real YouTube Analytics outcomes, fits a recency-aware Bayesian segment model,
  and stores all catalog, outcome, production, and model state in
  `shorts_intelligence.db`. Supported effects are bounded tie-breakers and can
  never move clip boundaries or bypass the complete-thought gate.
- **Upload:** finite resumable chunk size (real progress + resume), byte-safe
  5000-**byte** description truncation, `categoryId` validation via
  `videoCategories.list`, bounded retries + wall-clock deadline,
  `containsSyntheticMedia`/`madeForKids` from metadata/config.

---

## Test Suite

```bash
.venv\Scripts\python.exe -m pytest tests/ -v --ignore=tests/test_face_detect.py
```

---

## Configuration

`config.yaml`: download, transcription, selection, export, SEO, LLM resilience, upload.
