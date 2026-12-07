# Channel diagnosis: Cricket With Prajjwal (UCQtCMKPc41MHd7hujVuGm5g)

Date of analysis: 2026-12-06. Research only; no code, config, video or YouTube state was changed.
Tags: MEASURED = number read from a named source. INFERRED = my reasoning from measured facts.

## 0. Data limits (read first)

- MEASURED: vidIQ balance is 0 credits (vidiq_balance; renewable credits reset 2026-12-14). Every paid vidIQ read
  (channel_analytics, channel_stats, channel_videos, extended analytics, audit, video_stats) was refused with
  "Not enough credits", nothing was charged. Only free calls worked: vidiq_user_channels, vidiq_list_competitors, vidiq_balance.
  So there is NO live YouTube Analytics for impressions, Shorts feed "stayed to watch vs swiped away", traffic sources,
  long-form performance, or weekly channel history. Re-run after 2026-12-14 or after a top-up (list in section 9).
- MEASURED: `shorts_intelligence.db` was last synced 2026-08-20 (status: model_version 2026-08-20T08:59Z, 213 shorts, 200 cricket,
  13 non-cricket, 381 snapshots, 200 model observations). Latest published Short in it is 2026-08-17. Everything per-Short
  below is therefore a Mar-Aug 2026 picture; 3.5 months (Aug 20 to Dec 6) of outcomes are missing.
- MEASURED: the DB holds no impressions, no stayed-to-watch, no traffic-source column. Only views, engaged_views, minutes,
  avg view duration/percentage, likes, comments, shares, subs gained/lost per Short.
  "Viewed vs swiped" is approximated here by engaged_views/views (a proxy, not the Studio metric).
- MEASURED: 20 of 213 Shorts report average view percentage above 100 (max 1739%, e.g. TSdVfdZTUzI avd 800 s on a 46 s
  Short). These are loop/replay or data anomalies and are excluded from APV medians.
- MEASURED: pipeline.log (logs/pipeline.log, 217,649 JSON lines) is heavily polluted by test fixtures (dummy.mp4,
  "fixture-video", `single_token_vid_id`). Real uploads were isolated by 11-character video IDs from non-test runs.

## 1. Trajectory

Channel-level (MEASURED, vidiq_user_channels, 2026-12-06): 872 subscribers, 353,113 lifetime views, 458 videos.

- MEASURED: the 213 Shorts in the DB total 58,822 views (16.7% of lifetime views) and 59 subs gained, 0 lost (6.8% of
  all subs). The other ~294k lifetime views and ~245 videos are not Shorts in this DB (long-form/streams/older content;
  INFERRED, cannot be itemised without vidIQ credits).
- MEASURED, Shorts per month (views total / median per Short / subs):
  Mar 1 / 256 / 2 | Apr 12 / 10,321 total, 574 median / 5 | May 98 / 21,055, 139 / 6 | Jun 46 / 10,128, 71 / 32 |
  Jul 39 / 8,728, 154 / 6 | Aug (to 17th) 17 / 8,334, 345 / 8 (the Aug lift is partly 4 non-cricket gaming Shorts: 5,000+ views).
- MEASURED, per-week median views per Short: W16-W18 (April, 4-5 uploads/week) 487-533. W19 (36 uploads) 120.
  W20-W24 (11-31/wk) 66-242. W29-W33 (6-13/wk) 111-348.
- INFERRED: the channel's Shorts are flat-to-declining per upload. Total Shorts views per week only rose from ~3-4k
  (4-5 videos) to ~5-9k (20-36 videos) while per-Short median fell about 4x. More volume bought almost no extra reach.
  The best period was the first four weeks (April, IPL match-moment Shorts with big named players).
- MEASURED: snapshot growth: 165 Shorts had two snapshots (Jul 18 and Aug 20); their combined views went 42,794 to 43,088
  (+0.7% in a month). INFERRED: Shorts get all their views in the first days and have no long tail (no search/suggested
  afterlife).
- Subscribers: cannot compute a time series (no vidIQ). MEASURED: June gave 32 of 59 Shorts-attributed subs, of which
  13 came from one Short (25wpCKgIkMI "Hardik Pandya injured AGAIN", 822 views) and 7 from EIekG5Ho_WU ("Rohit Sharma is back", 901).

## 2. Cadence and consistency

- MEASURED (DB): 61 distinct upload days out of 156 calendar days (Mar 15 to Aug 17). Gaps of 7+ days: Mar 15-Apr 4 (20 d),
  Apr 4-11 (7 d), Jun 15-Jul 4 (19 d), Jul 22-29 (7 d). Bursts: 11 uploads on 2026-05-25, 11 on 05-31, 10 on 05-07,
  10 on 06-02 and 06-13. The 2026-05-25 batch published ~11 clips within 24 minutes (09:13-09:33 UTC).
- MEASURED (logs): real uploads (11-char IDs, non-fixture) after the DB cutoff: 33 across 2026-08-21, 08-23/24/25, 08-27,
  08-28, 08-29, 08-30, 09-19, 10-10, 10-25, 10-31 (e.g. 3 per day on 09-19, 10-10, 10-25, 10-31).
  pending_uploads table lists 16 of them (Aug 21 to Oct 25) with no outcome rows yet.
- MEASURED: there is NO real upload line in pipeline.log from 2026-11-01 to 2026-12-06 (36 days). November log activity
  (153,884 lines) is test/dry-run/engineering (stock-gameplay pipeline, delivery safeguards, recovery pilot). `scheduler_state.json`
  last_scheduled = 2026-09-20T09:11+05:30. Upload cadence from Sep onward is roughly one session every 3-4 weeks.
- MEASURED: failures that explain the gaps (pipeline.log): `YouTube token refresh FAILED (invalid_grant)` 226 times in Nov
  and 204 in Aug; most recently on 2026-12-06 07:22 UTC all three tokens (drive, yt_channel, yt_analytics) were revoked/expired
  and re-authenticated interactively. Also: `Delivery preflight failed ... thumbnail` 108+102, `Export error: encoded A/V timing
  failed` 184, `SEO generation failed: provider exhausted` 101, `provider auth failure (opencode/openrouter)` 97 each,
  `marker disk full` 99, and Aug `download failed: network unavailable` 116. (Many of those counts are repeated test reruns;
  treat them as failure classes, not production counts.)
- MEASURED: Nov 27 shorts/2026-11-27_152745_d526a789 (clip1, clip2) are rendered, QC status PASS but `visual_review` and
  `listening_review` are "NOT CHECKED", and there is no upload line. A 2026-12-06 run (VG3Egu-Ip5Y, Siraj T20 squad stream)
  was downloading at the time of analysis.
- INFERRED: the channel currently has a delivery stall of ~5 weeks, with the last real publishing on 2026-10-31
  (scheduled to land 2026-10-31/11-01). Engineering work (git log: SEO, safety and stock-gameplay commits Aug-Nov) replaced publishing, so there is no
  consistent series for the algorithm or audience to learn.

## 3. Which Shorts got pushed vs died

MEASURED distribution (213 Shorts): median 138 views, mean 276, p25 71, p90 691. 81 (38%) under 100 views, 133 (62%) under 200,
36 above 500, 9 above 1,000. Top 20 Shorts = 38% of all Shorts views.

Top performers (views / engaged / subs / duration):
1,756 / 557 / 2 / 23 s Bumrah vs Vaibhav Suryavanshi (Apr 11) | 1,721 / 163 / 0 / 27 s MI bowling comedy memes |
1,653 / 134 / 0 / 15 s MI comeback vs CSK | 1,629 / 547 / 2 / 7 s GTA V thug life (non-cricket) |
1,582 / 561 / 2 / 26 s 15-year-old vs Bumrah | 1,503 / 501 / 0 / 6 s WWE game (non-cricket) |
1,214 / 427 / 0 / 8 s Goldberg vs Lesnar WWE 2K (non-cricket) | 1,130 / 116 / 1 / 19 s KL Rahul 150 |
1,054 / 328 / 1 / 41 s "Rohit ne maara winner six" | 901 / 336 / 7 / 22 s Rohit Sharma is back |
895 / 439 / 5 / 41 s Bodyline Series explainer | 865 / 456 / 5 / 55 s "Small decision that changes matches" explainer.

What winners share (MEASURED cuts on cricket Shorts, medians):
- Evergreen/English explainer and "star returns/injury" Shorts (Bodyline, toss decision, controversial dismissal, Rohit special,
  Rohit is back, Hardik injured; n=6): median 844 views vs 138 for everything else, engaged ratio 0.42 vs 0.19, 34 of 59 channel subs
  (58%). These are NOT live-stream reactions. INFERRED: the only content type that converts and has a share/subscribe reason.
- Star-power match moments in the first weeks of IPL (Bumrah/Vaibhav/Rohit/MI, Apr): median 574 views in April. INFERRED:
  early-season novelty and a topic spike; the same format in May-June (CSK/SRH/GT/PBKS, "Unbelievable Cricket Moments" templates)
  did 65-150.
- Non-cricket gaming/WWE Shorts: 13 Shorts, 6,240 views, median 324 (higher than cricket median 138), 4 subs. INFERRED: the
  channel is getting pushed to a general gaming/entertainment audience rather than a cricket one when it posts these; they
  contaminate the topic signal.
- Titles (n cricket Shorts, median views): "LIVE" or red-circle in title 146 (n=73) vs 138 (n=127), no difference.
  "#Shorts" in title 152 vs 132 (no difference). Hinglish-romanised words 112 vs 146. Only 3 titles in Devanagari. Title with a question mark 117 vs 147.
  Banter/roast/comedy-worded titles 288 (n=16) vs 136. Famous-player-named (Rohit/Kohli/Bumrah/Hardik/Surya/Dhoni/Vaibhav) 92 (n=46)
  vs 142, but those carry 30 of 55 cricket subs. INFERRED: title wording is not the lever.
- Duration (n, median views, engaged ratio): <=15 s (25, 227, 0.17); 16-25 s (66, 134, 0.19); 26-30 s (66, 240, 0.14);
  31-45 s (45, 87, 0.28); 46+ s (11, 57, 0.24). MEASURED model: duration under_15 has the highest posterior (0.414 vs 0.36 for 25-39),
  but the intervals overlap zero. INFERRED: shorter loops get more raw views; longer cuts get a higher engaged ratio but far fewer views.
- Publish hour/day: median views by IST hour show higher values around 14-15 (219/318), 19 (482), 21 (362) but with n of 9-22 per hour.
  Weekday medians: Mon 170, Tue 146, Wed 148, Thu 87, Fri 260, Sat 126, Sun 138 (n 16-41). config.yaml's quoted
  "Fri=367, Sun=343, Wed=334, Thu=138" does not reproduce on this data. MEASURED: the learned model's publish_day/hour/title/tag/hashtag/description
  effects are all within about +-0.03 with confidence intervals crossing zero. INFERRED: none of the packaging knobs
  being tuned (tags, hashtags, description length, publish day/hour) has a detectable effect. Time-of-day optimisation is noise at this size.
- Repeated-topic spam: 20 Shorts on one moment (GT vs RR "Jadeja hurt", May 29-31) had median 156 views, engaged ratio 0.097 and 1 sub;
  the 5-clip "Furqan Bhatti roast" run (Jul 31, median 322 views) and the 4-clip AUS vs BAN run (Aug 16, median 135) also stayed small. INFERRED: near-duplicate clips of the same moment
  cannibalise each other and train the algorithm that the channel's Shorts are skipped.

## 4. Funnel bottleneck (ranked)

Measured funnel proxies (all 213 Shorts): engaged_views/views = 12,312/58,822 = 20.9% (median per Short 19.4%); median avg view
duration 11 s; median APV 46% (anomalies excluded); likes/views 3.7%; comments 101; shares 35 (0.06 per 100 views); subs 59 = 1.0 per 1,000 views.
Engaged ratio vs log(views) correlation r = -0.15; Shorts >=500 views have engaged ratio 0.12 and APV 48 vs 0.24 / 55 for Shorts <100 views.

Ranking (INFERRED from the above; impressions and true stayed-to-watch could not be pulled):
1. Hook / first-frame swipe-away (viewed-vs-swiped). About 4 of 5 Short views are not "engaged" (79%), and the ratio gets WORSE as
   a Short gets broader exposure (0.12 for >=500 views vs 0.24 for <100 views). That is the signature of a hook that fails when
   shown to cold viewers; the early test cohort (mostly existing fans) tolerates it. 62% of Shorts never exceed 200 views, i.e. fail
   the initial test. The existing pipeline does not select or edit for first-2-seconds viewer choice (CLIP_CUTTING_REACH_REVIEW.md
   itself says the hook audit runs after export and cannot influence selection).
2. Conversion / channel identity (1.0 subs per 1,000 views; 0.6 shares per 1,000 views). Shorts do not give a reason to subscribe:
   no series, no host face branding, one-off clips across IPL/IND-ENG/PAK-WI/Hundred/WWE/FIFA. Only evergreen explainers convert (7/901, 5/895, 5/865, 13/822).
3. Retention / cut quality (APV median 46%, avd 11 s). Mid-level and not the primary break; the few highest-APV Shorts are
   very short loops (6-10 s). Duration 26-45 s has the lowest engaged ratio of the main buckets (0.14).
4. Impressions / distribution (unknown directly). INFERRED: it is downstream of 1 and 2 plus the 4x per-Short decay when volume rose
   from ~5 to 20-36 per week. Verify with shorts_stayed_to_watch and thumbnail/feed impressions once vidIQ credits return.

## 5. Long-form, playlists and other surfaces

- MEASURED: 458 videos total vs 213 Shorts in the DB, so ~245 other videos exist, and 83% of lifetime views (~294k) are outside the
  tracked Shorts. The automation never touches them. INFERRED: the channel's real audience asset is the live-stream/long-form catalog
  (source streams are titled e.g. "IND vs NZ LIVE MATCH TODAY | Cricket Wali Baat"), and the Shorts are not routed back to it.
- MEASURED: repository search (`*.py` outside .venv/tests) finds no use of `playlistItems`, `playlists`, `captions.insert`,
  `commentThreads`/comments insert, end-screens, community posts or pinned comments; config.yaml has no playlist/series/end-screen settings.
  The upload step only sets video, thumbnail, title, description, tags, category 17, schedule and `notify_subscribers: false`.
- MEASURED: no Short description contains a link to the source live stream or a "watch the full match talk" line; the Nov 27 sample
  description ends with game-asset attribution text, not a channel/stream CTA.
- MEASURED (config): `notify_subscribers: false`; scheduled uploads 09:00-21:00 IST in `upload_schedule`; Instagram Reels
  publishing enabled via upload-post (not analysed).
- Not measurable now: Shorts to channel conversion (sub source / traffic source), related-video clicks to the stream, end-screen CTR
  (need extended analytics and subscription_sources).

## 6. Topic and metadata signal

- MEASURED: category 17 Sports, tags 11-23 per Short in the DB (e.g. KslefhZV2cM has 23 generic tags such as "cricket strategy",
  "cricket intelligence", "sports analysis"), description lengths in the DB under_500 for 91 Shorts, 500-1499 for 61, 1500-2999 for 47.
  Aug-Sep commits expanded descriptions to 3000-4000 chars; the learner shows no effect (3000_plus has 1 sample).
- MEASURED: spoken language is Hindi/Hinglish but titles are mostly English/romanised with only 3 Devanagari titles; most
  hashtags are #Shorts/#IPL generic; the Nov metadata uses tags like "cricket Wali Baat live", "Hinglish cricket reaction".
  Two different title voices: viral template ("Unbelievable Cricket Moments! Kya Yeh Catch Tha?" x9 in May, "ARJUN TENDULKAR UNLEASHES FURY!"
  all-caps clickbait batch on 2026-05-25) vs plain.
- MEASURED: one batch (2026-05-25, 11 Shorts) used generic LLM clickbait claims ("7 Sixes in 1 Over", "100M+ MOMENTS") with
  284-691 views; the source streams are reactions, so claims may not match the content. INFERRED: a trust/expectation mismatch risk.
- MEASURED: transcript text feeding SEO is poor Hindi ASR (Nov 27 clip1 transcript "अर्दिक पंडियों" for Hardik Pandya;
  docs/AUTOMATION_RECOVERY_STRATEGY.md states medium ASR "still corrupts Hindi words and numbers"). So player-name/entity grounding for
  tags depends on a bad transcript.
- MEASURED: captions are burned into the video (Hinglish caption renderer), but no uploaded caption track (no `captions.insert`).
  INFERRED: YouTube gets no machine-readable transcript, only the burned-in pixels and the LLM description, so cricket-audience
  classification relies on the title/tags.
- INFERRED: audience signalling is weakened by mixed topics: 13 non-cricket gaming/WWE/FIFA/Jio Fiber Shorts (6.1% of uploads,
  10.6% of views) sit beside cricket, and the Nov pipeline now overlays Cricket 07 gameplay under live-reaction audio
  (clip1_metadata.json says "Illustrative cricket video-game gameplay; not actual match footage"). Viewer and algorithm satisfaction
  for gameplay-under-commentary has no outcome data yet.

## 7. Upload mechanics that plausibly hurt

- MEASURED: bursts of 8-11 Shorts within a day (2026-05-07, 05-25, 05-31, 06-02, 06-13) and 36 in one week (W19). Per-Short median in
  those weeks 66-242 vs ~500 for the 4-5 per week April cohort.
- MEASURED: near-duplicate titles repeated within hours ("JADEJA HURT! #Shorts" x3, "SKY Controversy..." x6 on 06-07,
  "Surya Saves India!" x5 on 06-08).
- MEASURED: 17 Shorts published after 2026-08-01 in the DB, 0 afterwards recorded.

## 8. Competitors and surfaces tracked

MEASURED: three tracked competitor channel IDs exist in vidIQ (UC0GmLw5MOFYkcyYJlqaH2bg, UCJkMa25_J1VeUITBSuy05Lw,
UCORE4ZErququ2NyULMmXCcQ); their stats could not be pulled (no credits, so no peer benchmarks in this report).

## 9. What to re-run when vidIQ credits return (renews 2026-12-14)

1. `vidiq_channel_analytics` report=shorts_vs_longform_split from 2025-01-01 (views/subs by content type) and `dimensions=["month"]` for the full trajectory.
2. `vidiq_channel_analytics_extended` report=shorts_watch and report=shorts_stayed_to_watch (per-Short stayed vs swiped and feed impressions), advanced_analytics subscription_sources, caption_languages, end_screens.
3. `vidiq_channel_analytics` report=traffic_sources (Shorts feed vs search vs suggested vs browse), plus `vidiq_youtube_channel_audit`.
4. Outcomes for the 33 real uploads from 2026-08-21 to 10-31 (IDs in pending_uploads and pipeline.log).

## 10. Ranked 5 biggest missing areas and the automation change each implies

1. No hook/first-two-seconds selection and no cold-viewer test (INFERRED primary bottleneck; 79% of views not engaged, worse at scale).
   Change: make the hook gate a pre-selection score (first 2 s must carry the payoff or a stated stakes line; reject clips starting mid-sentence/dead air),
   add a re-cut/trim-to-payoff step, cap Shorts to the strongest 3 to 5 per stream, and ingest `shorts_stayed_to_watch` per Short into the learner
   (extend shorts_intelligence schema; the current DB has no impressions/swipe column).
2. No conversion path or series identity (1.0 subs/1k views; only explainers convert).
   Change: produce a fixed recurring format with the streamer's face/branding and a consistent title stem; add 1-2 evergreen explainer or
   "star returns/injured" Shorts per week (the 6 that did 844 median views); put a pinned-comment/description CTA to the matching live stream
   or playlist; add `playlistItems.insert` and pinned comment steps to upload.py.
3. Volume dilution and burstiness (per-Short median 500 to 100 as uploads went 5 to 20-36/week; near-duplicate clips of one moment).
   Change: hard cap per day (2-3) and per moment (1 clip per distinct event, dedupe by event not only by time overlap), spread across days; stop 8-11 clip batches.
4. Pipeline reliability and a blind feedback loop (no real upload since 2026-10-31; DB stale since 2026-08-20; refresh tokens revoked
   repeatedly; tests polluting pipeline.log).
   Change: move OAuth to a production-mode OAuth client (or a monitored token health check with alert) so refresh tokens stop expiring;
   run `shorts_intelligence sync` on a schedule and fail the run loudly if the DB is older than 7 days; add a daily "published in last 72 h" alarm;
   write tests to a separate log file.
5. Weak audience/metadata signal and surface gaps (mixed topics, 3 Devanagari titles, garbled Hindi ASR feeding entity tags, no caption track,
   no playlists/end-screens/community, long-form catalog (83% of views) unlinked).
   Change: keep non-cricket content off this channel (or move to another channel), upload a corrected Hindi/Hinglish caption track (SRT) via
   `captions.insert`, build tags/entities from a verified cricket name list rather than raw ASR, use Hindi-script plus English player names in titles,
   add cross-links from Short descriptions to the source stream and to a "match reactions" playlist, and evaluate the Cricket 07 gameplay overlay
   against plain facecam/stream footage with a controlled A/B before scaling it.
