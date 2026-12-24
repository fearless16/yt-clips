---
name: shorts-publish-path
description: Rules for getting exported yt-clips Shorts reviewed, scheduled and uploaded to YouTube via Data API v3 without deadlocks or silent failures. Use when touching release_review.py, upload.py, youtube_delivery.py, scheduler.py, thumbnail delivery, or youtube/upload_schedule/release_review config. Pairs with shorts-automation-guardrails.
---

# Getting Shorts published

Load `shorts-automation-guardrails` first. Publishing defects are listed in its register: C1, C5, C7, C8 and C9.

## Hard facts (keep the evidence labels when you cite them)
- A video is a Short if it is vertical or square and ≤ 180 s. OFFICIAL. `#shorts` is not documented as required, so treat it as UNVERIFIED and keep it harmless (one tag, no spam).
- A Short over 60 s with an active Content ID claim is blocked worldwide. OFFICIAL. Keep broadcast-audio clips under 60 s.
- The quota cost of `videos.insert`, and whether unverified API projects get forced to private, are **CONFLICTING**. Read the real numbers from the Google Cloud console and from the `privacyStatus` readback after upload. Do not assume either way.
- AI disclosure (`contains_synthetic_media`): realistic AI-made or altered footage, scenes or voices must be disclosed. Clearly unreal graphics, small visual fixes and AI help with titles, scripts or thumbnails are exempt. OFFICIAL (https://support.google.com/youtube/answer/14328491). `false` is right today: the pipeline makes no AI images or voices. If you add one that looks real, set `contains_synthetic_media: true` in that clip's `_metadata.json` before the review. The `config.yaml` key has **no effect**: `seo._finish` always writes `false` and the clip's value wins (register B5).
- Monetisation: YouTube rejects channels that are "mass-produced, generic, repetitive". OFFICIAL (https://support.google.com/youtube/answer/1311392). Clips that mainly show the host are allowed, so keep the host in the picture and do not give every Short the same title pattern and cover.
- Short to long video: the "Related video" link is set by hand in Studio. It needs advanced feature access, and the long video must be public or unlisted. OFFICIAL (https://support.google.com/youtube/answer/14075157).
- Do not quote view counts as success. Since 2025-03-31 replays count as views. Use engaged views and "shown in feed" from `shorts_intelligence`.

## Delivery invariants (keep these, they are good)
- Write the receipt **before** `videos.insert`, so an ambiguous timeout never double-uploads (`upload.py`, `_resolve_intent` and `_upload_video`).
- Upload as private, then read back and flip to public or scheduled (`youtube_delivery.finish_publication`).
- Read before you write, and never reset unrelated status fields.

## Rules that stop the pipeline from strangling itself
1. **Every HOLD needs a scripted exit.** If a receipt or review can go stale (hash change, expired `publish_at`, legacy receipt), there must be one command that archives and regenerates it (A4). NOT built yet for expired schedules: a `publish_at` in the past raises in `youtube_delivery.require_future_schedule` and needs a manual fix (C7b, open). Also not built: an exit for a `*_delivery.lock` left by a killed run (register B9: check that the PID inside is dead before you remove it) and for `VIDEO_UPLOAD_UNKNOWN` (look for the video on the channel first).
2. **The human review step takes one command and under 60 s per clip** (implemented): `python -m automation.release_review review shorts/ --open`. Every check is recomputed from disk by `release_review._build`. Never add a hand-typed evidence field. `release_review.mode: auto` (the current setting) releases a clip when its machine checks pass. Those checks do not see or hear the clip: `delivery_qc` records `visual_review` and `listening_review` as NOT CHECKED. Say so in every report, and ask the owner to watch the clips before a run with `--upload`. `heuristic_fallback` clips always need the owner (C1).
3. **Isolate per clip.** A QC, SEO or cover failure on one clip never blocks its siblings (C5). SEO has no batch deadline, but the "per-clip budget" is really given to each of up to 4 LLM calls (register B7). A failure degrades to `seo_method: template`, which needs the owner (C4).
4. **The cover is best-effort** (implemented). A failed custom thumbnail is recorded as `thumbnail.status=FAILED` and never blocks publication. Processing failure still holds (C8).
5. **Carry the real error** (implemented). `upload_video` raises `UploadRejected(reason, stop_batch)` and never returns a bare None. The loop stops on `stop_batch` (quota/auth/429). A 4xx on insert clears the pre-insert receipt (C9).
6. **The schedule knows what is already scheduled.** Slot assignment must read existing receipts and scheduled publish times and keep at least `interval_hours` spacing across runs. Today a lone clip on a day still aims at 19:00 (`scheduler.py`, `preferred = 19 * 60`), so do not report that time as a learned best time. With 3 or more times already reserved the best clip can miss prime time although a prime slot is free (register B8): read the slots in the log.
7. **Cadence is an experiment, not a belief.** Begin at no more than 2–3 per day. Change cadence only with `shorts_intelligence` evidence. Day-of-week rules from under about 500 Shorts are tie-breakers only (A9).
8. **No delete-and-reupload loops** to "fix" a low performer. Log it as a learning sample instead (ANECDOTAL, but cheap to avoid).

## Anti-patterns seen here
- Calling `scheduler.get_next_upload_time` to look at the next slot: it **moves** the real schedule (2026-12-13, guardrails §8).
- Testing the upload path against the real API or the real receipts. Use a fake client and a temp folder, as `dry_run.py` does.
- Adding a gate because an upload looked risky. In November the gates held every clip and 0 were published (C1).
- Counting on the words of a template clip that only `auto` approved: a `--skip-export` run gives it a new title, cover text and cover once the LLM is
  back. A clip that a person approved, rejected or gave a cover keeps all of it. To change nothing, add `--skip-seo`.
- Repeating a failed upload before reading the recorded reason. With `VIDEO_UPLOAD_UNKNOWN` the video may already be there.

## Pre-upload checklist (per clip)
`python -m automation.release_review check <clip>` covers the review only. The text limits below are not checked: `upload.py` cuts longer text
without a hold, so check the lengths yourself.
- [ ] 1080×1920 (or square), ≤ 180 s, and ≤ 60 s if broadcast audio is present
- [ ] `_metadata.json` is valid: title ≤ 100 chars, description ≤ 5000 bytes, tags ≤ 500 chars, no `<` or `>` in the title or description (not stripped by code, register B10)
- [ ] `categoryId` is assignable in `IN`. Set `defaultLanguage` and `defaultAudioLanguage` to `hi` (currently not set)
- [ ] `selfDeclaredMadeForKids` and `containsSyntheticMedia` are set explicitly
- [ ] The release review is READY, or the clip is in a configured auto-trust tier
- [ ] The schedule slot is in the future and does not collide with existing receipts

## Verify after delivery
Read back `status.privacyStatus`, `status.publishAt` and `processingDetails`. Count `*_delivery.json` with `status: COMPLETE`. Report that number. "Upload returned an ID" alone does not count as success.
