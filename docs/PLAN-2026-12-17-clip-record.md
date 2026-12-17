# Plan: one record per clip, 2026-12-17

Status: Phase 0 built, checked and merged into `main` 2026-12-17 (`2e522a7`, local, not pushed;
`automation/clip_record.py`, read-only). Phases 1-3 are plan only.
**FROZEN 2026-12-17 (owner): Phases 1-3 wait. Active plan: `PLAN-2026-12-17.md`.**

**Goal.** One file per clip says what state the clip is in and which parts are stale. No stage guesses from
"which files exist".
**Bet.** Phase 0 can derive that state read-only from today's files. If it matches what release review and
publish decide today, the record is safe to become the single writer target.
**Proof.** On every real batch in `shorts/` (read-only), the record's status equals today's decision for every
clip. Plus the touched tests and `dry_run.py` after each phase.

---

## Why

Today one exported clip leaves about 14 sidecars plus a covers folder
(`shorts/<video>/<batch>/clipN_*.json`: `edit, speech, text, captions, caption_design, layout, finish, qc,
metadata, cover, cover_rank, review`, later `delivery`, sometimes `seo_failed`, `gameplay`). Each writer picks
its own file name and each reader rebuilds the state on its own:

| Sidecar | Written by | Read by |
|---|---|---|
| `_edit.json` | `export.py:609` | `release_review`, `stages/package`, `thumbs/engine`, `thumbnail.py`, `cricket_gameplay`, `dryrun/checks`, `tools/portrait_review` |
| `_speech.json` | `render/speech.py` | `release_review`, `dryrun/checks` |
| `_text.json` | `render/speech.py` | no code reader (only a comment in `export.py`) |
| `_captions.json`, `_caption_design.json` | copied in `export.py`, `centre_export`, `gameplay_export` | `effects_layer`, `post_edit`, tools |
| `_layout.json` | `centre_export` | `dryrun/checks` |
| `_finish.json` | `centre_export`, `gameplay_export`, only when `export.finish.enabled` | `release_review`, `broll/cards`, `tools/cut_report` |
| `_qc.json` | `delivery_qc` (gameplay re-runs it after finishing) | `release_review` |
| `_metadata.json`, `_seo_failed.json` | `seo/seo.py` | `artifacts.read_metadata`, `release_review`, `stages/publish`, `thumbs`, `thumbnail.py`, `upload.py`, `shorts_intelligence` |
| `_cover.json` | `thumbs/engine`, `thumbnail.py` | `release_review` |
| `_cover_rank.json` | `thumbs/engine` | no code reader outside `thumbs/engine` |
| `_review.json` | `release_review` | `stages/package` |
| `_delivery.json` | `youtube_delivery` | `seo` (skip), `scheduler` (rglob over all streams), `shorts_intelligence` |

What this costs: stale files leak into later stages (`RunState.abort` exists for that), C1 in the cancer
register was a stale-review deadlock, and every new reader repeats the same file-name rules.

## The design

`automation/clip_record.py`, one class, one file per clip: `<stem>_record.json`.

```json
{
  "schema_version": 1,
  "clip_id": "clip1",
  "run_id": "…",
  "status": "approved",          // derived on every save, never set by hand
  "stale": [],                   // sections whose inputs changed after they were written
  "sections": {
    "edit":     {"at": "…", "inputs": {"clip1.mp4": "sha256…"}, "data": {…}},
    "finish":   {…}, "qc": {…}, "seo": {…}, "cover": {…}, "review": {…}
  }
}
```

Rules:
1. Decisions and small evidence go in the record. Big payloads (caption word lists, cover PNGs, the mp4) stay
   files; the record keeps their path and sha256.
2. Each section stores the hashes of what it was built from. A section whose input hash no longer matches is
   listed in `stale`, and `status` drops back to before it. This is the C1 fix, made general.
3. `status` is the last step met in an unbroken row of: `rendered → finished → qc_pass → seo_ok → covered →
   approved → delivered`, or `seo_failed` / `qc_fail` / `rejected` when that step failed. Computed, never stored
   as a separate truth. (This is what Phase 0 does; an earlier draft said "first unmet step", which was wrong.)
4. Writes go through `ClipRecord.update(section, data, inputs)`: per-path lock (the render pool and the SEO pool
   in `export.py` touch the same clip), read, change, `atomic_json`.
5. Old batches have no record. `ClipRecord.load()` falls back to the old sidecars, in this one place only.
6. The YouTube delivery receipt `_delivery.json` stays a file for good. It is proof of an outside side effect;
   losing it means a double upload. The record copies it, it does not replace it.

Not a database: the shorts folders are synced to Drive and reviewed per folder, and one writer per clip file
needs no locking across processes. `shorts_intelligence.db` stays the outcome store; it is a different concern.

## Phases

Each phase is its own commit. Each one ends with the touched tests, then `pytest -m "not slow"`, and at the end
the full test run plus `dry_run.py`.

### Phase 0: read-only record (no behaviour change, no writes) - DONE 2026-12-17
- [x] `ClipRecord.load(clip)` builds status and stale from today's sidecars (`automation/clip_record.py`, ~130 lines).
- [x] `python -m automation.clip_record shorts/ [--compare]` prints one line per clip. It never writes.
- [x] `tests/automation/test_clip_record.py`: every status, stale cases, unreadable sidecars, "writes nothing". 24 pass.
- [x] Compared on all 30 real clips in `shorts/` against `release_review.release_status`; no file was written
      (nothing under `shorts/`, `scheduler_state.json` or `shorts_intelligence.db` is newer after the run).

Result: 29 of 30 agree. Hidden rules the record had to learn (3 of the allowed 5):
1. Gameplay exports write `_finish.json` only when `export.finish` is on (since `4114cb6`, 2026-12-07); older or
   finish-off gameplay clips have only `_gameplay.json` (counted as finished).
2. The review binds the source stream by hash; a deleted stream under `input/` makes the review stale.
3. Only the current review schema counts (release_review mirror; no real batch needed it, only the test covers it).

The one mismatch, `VG3Egu-Ip5Y/2026-12-06_140936_12f6aa1f/clip1`: the record says approved, release review says REVIEW.
Cause: the speech-alignment rule became stricter after that approval (a 16.8 s one-word span now fails), so the
approval is stale because of the CODE, not a file. Hashes of inputs cannot see that. Decision for Phase 2:
`release_review` stays the only authority for READY and the record never loosens it; the record needs a
`checker_version` per section (or `release_review` stays the one place that rebuilds checks) before it can
claim "approved" on its own.

Stop rule not hit (3 exceptions, limit about 5). Cost was ~130 lines and one test file. No risk: nothing is written.

Open after Phase 0 (found in the 2026-12-17 plan review, not yet fixed):
- `finished` needs `_finish.json`, and centre exports write it only when `export.finish.enabled` is on. With the
  finish off, a good centre clip stays `rendered` while release review can say READY. Real batches all had the
  finish on, so the compare did not see it. Fix in Phase 1: the `finish` section is written as `skipped` when the
  config turns it off; red test first.
- Rule 3 is a mirror with no real-data proof (see above).
- The record imports the private `_review_digest` and `_source_sha256` from `release_review`. Make them public
  in Phase 2 step 4, not before.

### Phase 1: writers also write the record (dual write)
- [ ] `export.py` (edit), `render/speech.py` (speech, text), `centre_export` (layout, finish),
      `gameplay_export` (gameplay, finish), `delivery_qc`, `seo/seo.py`, `thumbs/engine` + `thumbnail.py`,
      `release_review`, `youtube_delivery` call `ClipRecord.update` next to the old sidecar.
- [ ] The `edit` section carries the habit-loop beats once H1 of `PLAN-2026-12-17.md` has landed.
- [ ] The finish-off case above: `finish` section = `skipped`.
- [ ] Test: after a dry run, every record section equals its old sidecar, and the media is byte-identical to the
      run before the change.
- Readers do not change yet. If the record is wrong, nothing downstream sees it.

### Phase 2: readers move one at a time (low risk first)
1. [ ] `dryrun/checks.py`
2. [ ] `thumbs/engine.py`, `thumbnail.py`, `broll/cards.py`, `cricket_gameplay.py`
3. [ ] `stages/package.py`
4. [ ] `release_review.py` (keep its hash checks exactly as strict; the record must not loosen them)
5. [ ] `artifacts.read_metadata`, `stages/publish.py`
6. [ ] `upload.py`
7. [ ] `shorts_intelligence` (`bridge.py`, `youtube_source.py`)
8. [ ] `scheduler.py` last: it scans receipts across every stream and decides real publish slots.

Each reader: one commit, its test file, then the dry run. A check never writes to real files (rule 3).

### Phase 3: stop the old writes
- [ ] Stop writing the JSON sidecars the record now holds, except `_delivery.json` and the big-payload files.
- [ ] `python -m automation.clip_record migrate shorts/ --dry` shows what it would build for old batches. Without
      `--dry` it only adds `_record.json` files; it deletes nothing. The owner removes old sidecars by hand.
- [ ] Docs that name the old files: `ARCHITECTURE.md`, skills `thumbnail-design` (the "exact output files"
      list, `_cover.json` is "bound by release review"), `shorts-publish-path`, `shorts-automation-guardrails`,
      `tools/cut_report.py`, `tools/effects_preview.py`, `tools/portrait_review.py`.
- [ ] Before stopping `_text.json` and `_cover_rank.json`: they have no code reader, so check whether the owner
      reads them by hand.

## Out of scope
- `gameplay` and Instagram state (`_gameplay.json`, `clip_insta_state.json`): left as they are.
- Batch files (`editorial.json`, `batch_failures.json`): a batch record can follow if phase 2 pays.
- Other flaws from the 2026-12-17 review (root modules, 81 `load_config()` calls, broad `except`, skip flags,
  data next to code). This plan makes flaw 8 easier later: the record can hold paths into a separate data dir.

## Open questions for the owner
- File name `<stem>_record.json`, or one `record.json` per batch folder holding every clip?
  (Per clip is proposed: one writer per file, no lock across clips.)
- In phase 3, keep the old sidecars on disk for old batches, or remove them after the migration check?
