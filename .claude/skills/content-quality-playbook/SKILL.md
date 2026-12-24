---
name: content-quality-playbook
description: How to judge and produce quality for the cricket channel in yt-clips — what makes a Short survive the first 2 seconds, which thumbnail template fits which video, and how to write transcript-grounded metadata. Use when choosing clips, writing or reviewing prompts for the editorial/SEO LLM, designing cover templates, or reviewing outputs before release. Load local-model-operating-manual and shorts-automation-guardrails first.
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

## 3b. Title and cover words: a stranger must get the point in one second
Owner rule (2026-12-12, taste and clarity; NOT a measured gain, see section 1). "MI Support Nahi" was rejected: nobody knows who or why.
1. Write the point first as one plain sentence: who or what, what he says about it, the condition.
2. **Title:** one whole sentence, up to 60 characters, the way he would say it. Keep the person, the verb and "agar/toh/nahi". No report words ("wali baat", "pe taane").
3. **Cover:** 3-6 short words, up to 30 characters, a small complete sentence that names who or what it is about. Never keywords side by side. It makes the same point as the title. When the clip closes all four beats (`automation/beats.py`), the cover is the question its cue opens (the craving, e.g. "Kiska Birthday Hai Aaj?") and never answers it (owner 2026-12-17).
4. Read only the title and cover. If you cannot say what the clip claims, rewrite them.
Code: `automation/seo/seo.py` (`SYSTEM` writes 5 pairs, `CHECK` reads them like a stranger and picks the clearest title and the clearest cover separately, code limits the length). Do not copy old channel titles: 213 Shorts are too few to show which wording works.

## 4. Cover templates
Skill `thumbnail-design` decides everything about covers: five built templates, the host cut out of one stream frame, the order per
content type. From this side only:
- The cover's promise must appear in the first 2 s of the Short.
- No clean broadcast stills or press photos.
- The template follows from the content type in code (`choose_templates`) and is recorded in `_cover.json["template"]`. Judge templates on
  real outcomes (impressions → views, CTR), never on looks. Shorts cannot be A/B tested in Studio.

## 5. Metadata from the transcript
1. **Extract, don't invent.** Pull entities (players, teams, tournament, match, stat, score) and the 3–5 most distinctive phrases from the *final-cut* transcript.
2. **Ground everything.** Every proper noun in the title/description must occur in the transcript, spelling-normalised against the verified cricket name list. Never let raw ASR spellings ("अर्दिक पंडियों") reach a title or tag.
3. **Title (≤60 chars; code cuts at `seo.title_max_chars`, 80):** most important words first. One true hook claim, the star or match named once, and the series stem. Keep one script style per series.
4. **Description:** two natural sentences on what happens, then one channel/stream line, then at most 3 hashtags with #Shorts (`seo.max_hashtags`). Write each key name once per script in prose. Never repeat sentences or use keyword lists (YouTube spam policy).
5. **Tags:** a handful, only for Roman spelling variants and misspellings.
6. **Captions:** a cleaned Hindi SRT and the video language Hindi would help. NOT BUILT: `upload.py` sends neither.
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
