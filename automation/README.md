# automation — the cricket Shorts pipeline

Rules for agents: `automation/AGENTS.md` (guardrails, north star, change protocol).
Plan and open TODOs: `docs/REFACTOR-2026-12-13.md`, `docs/ROADMAP-2026-12.md`.

## Run it

```bash
# Full run, local only (no upload)
.venv\Scripts\python.exe -m automation.cli <youtube-url> --source-scoped --skip-instagram

# Full run + scheduled YouTube upload
.venv\Scripts\python.exe -m automation.cli <youtube-url> --source-scoped --upload --schedule --skip-instagram

# Re-run later stages on an existing batch
.venv\Scripts\python.exe -m automation.cli <url> --skip-download --skip-transcribe --skip-highlight --skip-export --export-dir shorts/<batch>

# Owner review of held clips (one y/n per clip)
.venv\Scripts\python.exe -m automation.release_review review shorts/ --open

# Real outcomes (the only learner)
.venv\Scripts\python.exe -m shorts_intelligence sync
.venv\Scripts\python.exe -m shorts_intelligence status
```

`run_pipeline.bat` is a menu over the same commands.

## Stages (`orchestrator.run`)

`orchestrator.py` holds only the order. The code of each stage is in `stages/`; the ffmpeg
helpers that `export.py` uses (encoder, probes, strategy, filter graph) are in `render/`.

| # | Stage | Module |
|---|---|---|
| 1 | Download / Drive pull | `download.py`, `sync.py` |
| 2 | Transcript (YouTube captions → whisper.cpp), LLM name fix | `transcript.py`, `transcript_fix.py`, `utils/whisper_cpp.py` |
| 3–5 | Discovery → LLM editorial curation → word alignment | `clip_selection/pipeline.py`, `editorial_planner.py`, `speech_alignment.py` |
| 6 | Render (stadium gameplay or portrait), captions, finish pass (pause trim + edit plan + effects), SEO | `export.py`, `gameplay_export.py`, `stadium_*`, `portrait_*`, `caption_engine.py`, `post_edit.py`, `edit_plan.py`, `effects_layer.py`, `seo/seo.py` |
| QC | Decode + A/V + format check per clip | `delivery_qc.py` |
| 7 | Cover, release review (hash-bound) | `thumbnail.py`, `cover_frames.py`, `cover_design.py`, `release_review.py` |
| 8 | Drive sync, scheduled upload with receipts | `sync.py`, `scheduler.py`, `upload.py`, `youtube_delivery.py` |
| 9 | Long-form 12–14 min edit (output only) | `longform/` |

Learning lives only in `shorts_intelligence/`. Per-clip sidecars next to each
`clipN.mp4` (`_edit.json`, `_metadata.json`, `_qc.json`, `_cover.json`, `_review.json`,
`_delivery.json`, …) are the contract between stages.

## Tests

```bash
.venv\Scripts\python.exe -m pytest tests/ -v --ignore=tests/test_face_detect.py
.venv\Scripts\python.exe dry_run.py https://youtu.be/test --skip-download --skip-transcribe
```
