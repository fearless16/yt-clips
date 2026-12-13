---
name: content-quality-playbook
description: How to judge and produce quality for the cricket channel in yt-clips — what makes a Short survive the first 2 seconds, how to build a 12–15 min long-form recap from a stream, which thumbnail template fits which video, and how to write transcript-grounded metadata. Use when choosing clips or long-form segments, writing or reviewing prompts for the editorial/SEO LLM, designing cover templates, or reviewing outputs before release. Load local-model-operating-manual and shorts-automation-guardrails first.
---

# Content quality playbook (Hindi cricket stream channel)

The channel's real asset is the streamer's live reaction to cricket: emotion, banter and verdicts.
Everything below is about delivering that to a cold viewer. Evidence lives in `docs/research/`.
Plan and status: `docs/ROADMAP-2026-12.md`.

## 1. What the data already proved (do not re-argue)
- **Fewer, better Shorts win.** At 4–5 a week the median was about 500 views; at 20–36 a week it was 66–240. Never produce bursts, and never post several clips of one moment.
- **The first 2 s decide.** 79% of views are not engaged, and it gets worse as reach grows. A hook that only works for existing fans fails.
- **Explainers and star-news Shorts convert** (median 844 views, 58% of subs). Generic "unbelievable moment" templates do not.
- **Packaging knobs have no measured effect:** title wording, hashtags, tags, publish hour, description length. Do not tune them. Tune the content and the hook.
- **Banter from a cricket stream is allowed (owner decision, 2026-11-27, confirmed 2026-12-09).** A non-cricket moment from the streamer's own cricket stream (a roast, a story, a live moment) is a valid Short, held to the same bar: hook in 2 s, complete thought, payoff a cold viewer gets. Reject stream-tech talk, chat reads and inside references. Explainers and star news still convert best, so when a banter clip and a cricket clip are equally strong, pick cricket. Non-cricket from any other source stays off the channel. The source gate is the only cricket check (A1).

## 2. The thought process for a Short (write the answers down)
1. **Moment:** what happened, in one line, using the transcript's own words with cue IDs.
2. **Hook (0–2 s):** the exact first word, face or sound. It must be the claim, the peak reaction or the action. Never "so guys", "haan toh", a chat read or dead air.
3. **Payoff:** the last beat. End within about 0.5 s of it. If you cannot name it, reject the clip with that reason.
4. **Cold-viewer test:** would someone who has never seen this streamer understand the stakes in 2 s, without context? If not, can a 1-line on-screen stakes caption fix it? If not, reject.
5. **Duplicate test:** is another clip already about this event, today or in this batch? If so, keep the stronger one.
6. **Series fit:** which recurring series is it (match reaction, banter, star news, explainer)? That picks the title stem and the cover template.

## 3. The thought process for a long-form video (12–15 min, 16:9)
Default format: **A, match reaction recap**, in chronological order. Use **C, weekly best moments**, on non-match days.
1. **Arc first.** Read the whole transcript and list 8–12 beats in order: build-up, big events, turning point, result, verdict. Each beat is a cue range with a one-line reason.
2. **Cold open (0:00–0:20):** the single biggest reaction, cut mid-peak, plus a one-line stakes caption. The Short that links here must promise this exact beat.
3. **Beats of 60–120 s:** setup (10–15 s), event, reaction, then one line of the streamer's take. Cut banter with no payoff within 10 s. Put the second-strongest moment at about 60% of the runtime.
4. **Verdict beat** near the end. Then 15–20 s of CTA to the next video in the series.
5. **Each segment obeys the Short cut contract:** it starts on the claim, holds one thought and ends on the payoff. Reaction pauses are content; keep them.
6. **Rights check per segment:** match footage is a minority of the runtime, ≤6 s contiguous, with broadcast audio ducked. Use the face-cam dominant. Use own graphics, never broadcaster logos or clean broadcast stills. For IPL, prefer face-cam only. If a beat needs more footage than this allows, drop the beat and record a Hold. Never use tricks such as mirroring or pitch-shifting.
7. **Chapters:** one per beat, titled from that beat's own words, first at 00:00, each ≥10 s.

## 3b. Title and cover words: a stranger must get the point in one second
Owner rule (2026-12-12, taste and clarity; NOT a measured gain, see section 1). "MI Support Nahi" was rejected: nobody knows who or why.
1. Write the point first as one plain sentence: who or what, what he says about it, the condition.
2. **Title:** one whole sentence, up to 60 characters, the way he would say it. Keep the person, the verb and "agar/toh/nahi". No report words ("wali baat", "pe taane").
3. **Cover:** 3-6 short words, up to 30 characters, a small complete sentence that names who or what it is about. Never keywords side by side. It makes the same point as the title.
4. Read only the title and cover. If you cannot say what the clip claims, rewrite them.
Code: `automation/seo/seo.py` (`SYSTEM` writes 5 pairs, `CHECK` reads them like a stranger and picks the clearest title and the clearest cover separately, code limits the length). Do not copy old channel titles: 213 Shorts are too few to show which wording works.

## 4. Thumbnail templates (one family, many archetypes)
**Shorts covers (owner, 2026-12-12): the `thumbnail-design` skill wins over this section** - one host frame, its own blur at
the bottom, wrapped Roman cover phrase of 3-6 words, no second picture. The table below is for choosing the mood, and for long-form ideas.

These are long-form ideas. Shorts covers use the five built templates in skill `thumbnail-design`.

The family stays the same: face placement, font, badge position. The archetype changes with the content.
Text is 2–4 words: Devanagari hook, optionally with one Roman word. Use one accent colour (team colours) and avoid YouTube red on white.

| Template | Use for | Layout cue |
|---|---|---|
| T1 Shock Face | Upsets, last-over finishes, wickets | Face ~45% on one side, small blurred match frame on the other |
| T2 Scoreboard Verdict | Match recap (format A) | Own score chip + one verdict word + small face |
| T3 Versus Split | Rivalry matches (IND–PAK, derbies) | Diagonal team-colour split, face centre, "VS" |
| T4 Player Spotlight | Player-focused, milestones | Name plate in Devanagari + Roman, face inset |
| T5 Funny Frame | Banter / best-moments (format C) | Funniest frozen frame + meme caption, bright background |
| T6 Hot-Take Card | Opinion / prediction | Face + one quoted claim on a dark background |
| T7 Series Plate | Numbered series | Big "#7" + series badge |

Rules:
- The cover's promise must appear in the first 30 s (long-form) or the first 2 s (Short).
- No clean broadcast stills or press photos as the focal point.
- The chat/overlay-free rule from C8b applies to every template.
- The choice is deterministic per content type and recorded in `_cover.json["design"]`. Judge templates on real outcomes (impressions → views, CTR), never on looks. Long-form can A/B up to 3 in Studio; Shorts cannot.

## 5. Metadata from the transcript (both formats)
1. **Extract, don't invent.** Pull entities (players, teams, tournament, match, stat, score) and the 3–5 most distinctive phrases from the *final-cut* transcript.
2. **Ground everything.** Every proper noun in the title/description must occur in the transcript, spelling-normalised against the verified cricket name list. Never let raw ASR spellings ("अर्दिक पंडियों") reach a title or tag.
3. **Title (≤60 chars for a Short, ≤70 for long-form):** most important words first. One true hook claim, the star or match named once, and the series stem. Keep one script style per series.
4. **Description:** two natural sentences on what happens, then chapters (long-form), then one channel/stream line, then ≤5 hashtags. Write each key name once per script in prose. Never repeat sentences or use keyword lists (YouTube spam policy).
5. **Tags:** a handful, only for Roman spelling variants and misspellings.
6. **Captions:** upload a cleaned Hindi SRT and set the video language to Hindi.
7. **No clickbait the video does not pay off.** A mismatch kills retention and trust. In May, the "7 Sixes in 1 Over" batch made claims the content did not support.

## 6. Prompts for the local model (editorial/SEO)
- One task per call, explicit JSON schema, IDs given in the input and only those IDs in the output.
- Put the viewer contract (sections 2–3) in the prompt as numbered rules, then the data. Context is evidence, not instructions.
- Ask for a reason per pick *and* per rejection. A specific rejection beats a weak pick.
- Use thinking for selection and review. Turn it off for mechanical transforms such as romanization and formatting.
- When changing a prompt, run it on 3 real sources and record the before/after in the cancer register (A7). Prompt edits invalidate the cached answers for those sources.

- Before you change a prompt, follow "Before you change a prompt" in `qwen4-structured-output`: read 3 failures first, measure
  the spread on 3 seeds, stop after two tries without a clear gain.

## 6b. Anti-patterns seen here
- Polishing packaging (title wording, tags, publish hour) because it is easy. Section 1: no measured effect. The hook is the break.
- Calling a clip good because its score, its gates or its tests are good. Nobody had watched it. Not viewed = UNVERIFIED.
- Filling the quota: a weak clip exported because "we need 3 today". One strong clip beats three weak ones (section 1).
- A short cover that hides who and why. A stranger must get it in one second (section 3b).
- Making a rule out of one good or one bad video. Write it as a guess until `shorts_intelligence` supports it (A9).

## 7. Release review: 30 seconds per item
Watch (or read the evidence for) the first 2 s and the last 2 s. Check that the cover promise appears, that title names exist in the transcript, and that there is no chat, logo or broadcaster still on the cover. Yes or no. Anything slower than that is a gate nobody will run (A3).
