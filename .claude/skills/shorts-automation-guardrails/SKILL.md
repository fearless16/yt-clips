---
name: shorts-automation-guardrails
description: Mandatory operating rules and anti-pattern defence for ANY agent reading, reviewing, or changing the yt-clips Shorts automation (automation/, export.py, upload.py, scheduler.py, thumbnail.py, sync.py, config.yaml clip/upload sections). Load before touching clip selection, cutting, gates, SEO, release review, scheduling or upload. Not for Face OS (../face-os).
---

# Shorts automation guardrails

## 0. Scope fence
- **Never edit or run Face OS or its tests.** It is a separate project, `../face-os`, since 2026-12-13. If a change seems to need it, stop and ask.
- This skill covers ingest → selection → cut → render → SEO → review → schedule → upload.
- Companion skills: `shorts-cut-quality` (how to cut), `shorts-auto-edit` (captions, effects), `thumbnail-design` (covers), `shorts-publish-path` (how to ship).
- Known defects with file:line evidence: `references/cancer-register.md`. Read it before you propose work, and update it when you fix or find something.
- Work that was already tried and gave nothing: `references/decisions-that-did-not-pay.md`. Read it before you plan (it is short).

## 1. North star (what "working" means)
The product is a **published Short that people watch**. No other output counts.
In order:
1. `published_per_week`: clips with a `*_delivery.json` receipt in status `COMPLETE`.
2. Engaged views, "shown in feed" and average % viewed from `shorts_intelligence` (real YouTube Analytics).
3. Everything else is a proxy: scores, gate PASS counts, test counts, "status=ok".

Before any change, write down which of 1–2 it moves and how you will measure it. "Safer", "more rigorous" or "more evidence" does not answer that.

Baseline: 0 receipts on 2026-11-27 before the review gate was fixed; on 2026-12-13 **6 `COMPLETE` receipts from 3 runs** (2026-11-27, 12-11, 12-12). Count again with §4 before you quote it. The owner wants 2-3 a day, so judge every review, QC and gate change against that.

## 2. Anti-patterns and their defences

| # | Anti-pattern | How to detect it | Required defence |
|---|---|---|---|
| A1 | **Gate stacking.** You add another hold or `raise ValueError` "for safety". | `grep -c "raise ValueError" <file>` goes up. The same predicate is checked at more than one stage. | Gate budget: a PR may add a gate only if it removes or merges one, or ships with measured data showing the false-hold rate is under 10% on real sources. Re-checking the same predicate downstream is forbidden. Pass the verdict along instead. |
| A2 | **Batch poisoning.** One clip's failure aborts or fails the whole batch. | `run.abort()` or a `raise` inside a per-clip loop. A batch-level deadline. | Per-clip isolation. A bad clip is quarantined with its reason, and the other clips continue. |
| A3 | **Human gate with no throughput.** An approval needs many hand-written fields, so nobody completes it. | Count `*_review.json` with `approval: null` against approved ones. | A human gate needs one command and under 60 s per clip. It shows evidence and takes yes or no. Machine-verifiable checks must auto-fill. |
| A4 | **Hash-bound deadlock.** An artifact changes and the review or receipt goes stale with no automatic way back. | Messages like "explicit reconciliation required" or "preserve and review", where the only exit is manual file surgery. | Every HOLD state needs a documented, scripted exit, either regenerate or archive. If you add a state you also add its exit. |
| A5 | **Theatre telemetry.** Scores and audits are computed, logged, and never used. | The value is written to an event or log only. Nothing branches on it. | Make it decide something or delete it. Do not add new "advisory" scorers. |
| A6 | **Single-LLM chokepoint.** One provider call is the only path to any output, and its failures are opaque. | Error text is empty (`"}`) or generic. No deterministic fallback. | Log `type(exc).__name__` and `repr(exc)`. Keep a deterministic fallback that sends candidates to the review queue, never to zero. |
| A7 | **Threshold by intuition.** Magic numbers (0.75 confidence, 2 s gap, 300 s deadline) with no measured distribution. | Look for a constant with no benchmark reference next to it. | Measure the distribution on 3 or more real sources first, and record p10/p50/p90 in the register. Then set the threshold. |
| A8 | **Plan and doc inflation.** You write a new strategy or review markdown instead of fixing or measuring. | Root `*.md` count grows. Plans contradict each other. | Update `references/cancer-register.md`. A new top-level plan doc needs the user's approval. |
| A9 | **Overfitting tiny data.** Day-of-week or duration rules come from about 200 Shorts with a median of about 325 views. | Rules like `avoid_days` (deleted 2026-12-17), or "Thursday is 2.7x worse". | Treat it as a hypothesis. Measure it on the collected numbers first (plan `PLAN-2026-12-17.md`, H0). |
| A10 | **Test-polluted evidence.** Tests write to `logs/pipeline.log`. | Fixture URLs `AbC123xyz98` and `youtu.be/test` dominate the log. | Filter fixture runs out before any log measurement (see §4). Never quote raw log counts. |
| A11 | **Dead config.** Config keys the code never reads. | `grep -rn <key> --include=*.py` matches only dry_run or tests. | Delete the key or wire it up. Never cite config as behaviour without a grep. |
| A12 | **Green tests, red product.** "441 passed" is reported as success. | — | Also report the north-star numbers from §4 in every summary. |
| A13 | **Silent swallow.** `except Exception: return None`, after which a caller invents a generic error. | `upload returned no video ID` hides the real API error. | Carry the original reason all the way to `result.failures`. |
| A14 | **Real state touched by a check.** A test, comparison or preview script calls pipeline code that writes real files. | The script imports `scheduler`, `upload`, `sync` or `shorts_intelligence` and runs from the repo root. | Follow §8. The check runs in a temp folder, and the state files are the same before and after. |
| A15 | **Tuning inside the noise.** A prompt or weight change is kept because one run scored higher. | The gain is smaller than the spread of the same setup on 3 seeds. | Measure the spread first. No clear gain = take the change out and write the row in `decisions-that-did-not-pay.md`. |
| A16 | **Building on an unproven link.** Days of code for a tool, app or API that was never seen working here. | Nobody can show output from the last step of the chain. | Prove the weakest link first with the smallest possible test. Then build. |
| A17 | **Sunk cost.** A third attempt at an idea that failed twice. | The same file or prompt changed 3 times, the number did not move. | Stop after two. Report the two results and what they rule out, and offer another route. |
| A18 | **Proof from a stand-in.** The check reads something near the product (captions, plan, log) and the product itself is never checked. | The check would still pass if the sound or the picture were wrong. | Check the thing that is published. Real case 2026-12-13: the captions of a stream left out an abuse that is clearly heard in the edit; only listening to the sound found it. A checker has holes too: two Whisper passes wrote no words for 75 of 875 s of speech, and a second abuse was in one of those holes. Measure what the check did not see. |
| A19 | **Waiting in line for nothing.** Work waits for a step that almost never changes it. | One kind of hardware is idle while another is full (look at the GPU engines and the CPU during a run). | Start the work at once and repeat only the part that the late answer changes. Real case: 22 finished parts waited for Whisper while the video encoder did nothing. |

## 3. Change protocol
1. Read `references/cancer-register.md`. Find or add the item you are addressing.
2. Measure before: run the §4 commands and record the numbers in the register.
3. Make the smallest change that moves the north star. No drive-by refactors.
4. Validate per root `AGENTS.md`: unit tests excluding face_detect, then `dry_run.py`. Do not commit if either fails.
5. Measure after, on a real source if one is available. Update the register with before and after.
6. Report the north-star numbers, what changed, and what is still blocked.

## 4. Measurement commands (Git Bash, from repo root)
```bash
# Pipeline funnel on disk
echo "mp4=$(find shorts -name '*.mp4'|wc -l) meta=$(find shorts -name '*_metadata.json'|wc -l) \
review=$(find shorts -name '*_review.json'|wc -l) receipts=$(find shorts -name '*_delivery.json'|wc -l) \
seo_failed=$(find shorts -name '*_seo_failed.json'|wc -l)"

# Hold reasons, REAL sources only (excludes test fixtures)
awk '/\[START\] pipeline/{fake=($0~/youtu.be\/test|AbC123xyz98|example/)}
 !fake && match($0,/(Speech alignment held: [A-Za-z ]{5,45}|Editorial curation held|Release held \([A-Z]+\)|NO_PUBLISHABLE_CANDIDATES|Gameplay coverage held|SEO generation exceeded|delivery_qc [^:]+|editorial_target)/){c[substr($0,RSTART,RLENGTH)]++}
 END{for(k in c)print c[k],k}' logs/pipeline.log | sort -rn

# Real outcomes
.venv/Scripts/python.exe -m shorts_intelligence status
```

## 5. Traps (write them down, do not chase them)
If something looks like a rabbit hole (log archaeology, a 2000-line file read end to end, re-researching settled policy, a fix that needs Face OS), note it in `references/cancer-register.md` under "Open questions / traps" and move on. Ask the user at the end of the session.

## 6. Token discipline
- **Say the bet before you spend.** Anything over about 5 minutes or 20 KB of output (an eval, a real run, a full suite, a
  redesign, a long read) gets one line first: *what I expect, which result would change my mind, what it costs.* If no result
  would change what you do next, skip it.
- Cheapest proof first: saved run data → a small script → one test file → `-m "not slow"` → full suite → LLM eval → real run.
  Go one step up only when the step below cannot answer the question. Times are in `tests/README.md`.
- A script prints the answer, not the data: at most about 30 lines. Long output goes to a file, then `grep`.
- Never repeat a check on unchanged code. Never edit code while a check on it runs.
- Slow jobs run in the background; do other work until they report. No `sleep` and `tail` loops.
- Map before you read: `grep -n "^def \|raise "` first, then read only the function involved.
- Do not read tests unless a test is the thing being changed.
- One background job has one question. When the first results answer it, stop the rest.
- Send web research to a cheap subagent with a strict budget and evidence labels (OFFICIAL / SECONDARY / ANECDOTAL / UNVERIFIED).

## 7. How to work with the owner (each rule comes from a mistake made on 2026-12-12 or 13)
| Mistake | Rule |
|---|---|
| Three looks (covers, emoji, captions) were built fully and then rejected: cheap, pink, too big, cut off. | Anything a viewer sees starts as **3-5 still options at phone size**. The owner picks, then you build. Look at your own picture before you show it. |
| A look passed every test and was still ugly (A12). | Tests prove it works, not that it looks good. Say which clips you viewed yourself and which nobody viewed. |
| The owner asked for a rating several times and got none. | End each session with a rating out of 10 per area, its evidence, and the one thing that would raise it. No rating goes up without a new real clip. |
| Full suites ran again and again, or were stopped because code changed under them. | While editing, run only the touched test files. One full suite + dry run at the end; no edits while it runs. |
| Commands hung for minutes: ffmpeg or python waiting for input, forgotten test renders. | Every ffmpeg gets `-nostdin`, every script `</dev/null` and a `timeout`. Before you say "nothing is running", list the processes. Stop only what you started. |
| Expensive models ran tests and searches. | Cheap model for tests, searches and lookups; the main model for design and code. Full pipeline runs only after the owner says yes. |
| A check passed because it never measured the thing (shot changes, sharpness, OCR). | Test every new check with a **bad** example on a real clip and see it fail. |
| A question was answered with more work instead of an answer, or extra work was added that nobody asked for. | Answer the question first. Extra ideas go in the closing message as one line, not in the code. |
| "Done" was said while a part was skipped, failed or not looked at. | Say what was NOT done in the same breath. A mistake of yours is told at once, with its effect and how it was repaired. |

## 8. Real files a check can damage
Not in git, so there is no way back: `scheduler_state.json`, `shorts_intelligence.db`, `highlights/`, `transcripts/`, `shorts/`,
`longform/` (old output), the token files and `.env` (never open or copy those two).
1. Before a script imports pipeline code, find what it writes: `grep -n "open(.*w\|write_text\|STATE_FILE\|\.db" <module>.py`.
2. Run it with the current folder set to a temp folder, or replace the state path, or stub the function. `get_next_upload_time`
   **writes** although its name says "get".
3. Before a real run, copy the state files to the scratchpad. Afterwards compare them, and say so if one changed.
4. Before a delete: `git ls-files <path>` and `git status --ignored <path>`. What git does not hold is copied first or left alone.
5. Only with the owner's yes in this session: `--upload`, `--sync`, `--schedule`, anything on Instagram (it is LIVE), a paid API.

## 9. Speed and hardware (Ryzen 9700X 8C/16T, Radeon R9700 32 GB)
**The rule:** LLM idle → free its memory → fill the GPU with parallel work → everything small runs side by side on the CPU.
Heavy work stays on the CPU only where a measurement in this table says the GPU is not faster.

Before: read the stage times of the last real run and take the biggest one. Then look for waiting before you look for faster code.

| Work | Where | Why (measured 2026-12-13) |
|---|---|---|
| Decode and scale of the stream | CPU, 3 at once | GPU decode is not faster (8.5 s against 8.0 s a minute) and takes the one video engine from the encoder |
| Last encode of the long-form | GPU, `h264_amf`, 2 at once | 4.8 s against 11.0 s a minute, same VMAF (98.05 against 98.07), smaller file |
| Last encode of a Short | CPU, x264 | no gain: 1.4 s against 1.3 s for a 12 s Short, and the GPU file is 34 % bigger at the same VMAF (97.5, 97.4) |
| Whisper | GPU | one process leaves half the GPU idle: 1, 2 and 4 at once listen to 227, 467 and 880 s of sound in 46, 46 and 68 s. Use 4; 1 while an LLM is answering |
| LLM | GPU, one request at a time | one slot: parallel calls only queue |

- **Parallel pays across different hardware** (CPU decode + Whisper + video encoder). Two x264 encodes at once give nothing: one
  already fills the CPU. Measure 1, 2 and 4 at once before you choose a number, and write the numbers here.
- **GPU work needs a little CPU.** A render on every core starved Whisper: GPU compute about 50 %, the long-form took 396 s. With the
  render's ffmpeg at below-normal priority (`BEHIND_WHISPER`): 85-95 %, 305 s, the same file.
- **Free GPU memory first.** Qwen4 fills about 29 of 32 GB. Whisper beside it runs in shared memory and is 2-4 times slower:
  `(Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples`. `local_llm.free_gpu()` unloads an idle model, in a full
  run and in a single module; the next LLM call loads it again (12-17 s). Call it once before the parallel work starts, not in
  every worker. It leaves a model that is answering alone: never force that one out, and never stop llama-swap by hand.
- **A speed claim** has the same input before and after, an empty GPU, no tests running beside it, and a check that the result is
  as good (VMAF, loudness, words heard).
- **Parts that are joined without an encode come from one encoder.** If the GPU fails on one part, make all of them on the CPU.

## 10. Handing over (end of a session, or before a compaction)
1. Nothing of yours still runs. List the processes, children included; stop only your own (the command line shows the folder).
2. Temporary files are out of the repo. A half-made output folder is deleted or named in the report.
3. The register, the decisions table and `tests/README.md` hold the new facts and numbers. Delete the sentence that is no longer true
   instead of adding a correction below it.
4. The report has, in this order: what is not done or not checked, what changed, the proof, which files are yours, what the owner must do.
