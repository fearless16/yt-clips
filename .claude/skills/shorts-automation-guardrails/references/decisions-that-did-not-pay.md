# Decisions that did not pay

Work that was done properly and still gave nothing, or broke something. Read the table before you plan; if your plan looks
like a row, do the last column instead. Add a row when one of your own decisions fails (how: at the end).

Size of the problem, counted from the six session logs of 2026-12-12 and 13: 1,828 tool calls, 75 context compactions, about 30
whole-suite test commands, 122 pictures read, about 7.8 MB of text output.

## A. Experiments that gave no answer
| Decision | Expected | What happened | Do this instead |
|---|---|---|---|
| Edit-plan prompt: longer text, then a JSON schema, then a retry with the reasons | Better picks | Pooled 1.01 plain, 0.92, 0.88, 0.86. A third seed of the same plain prompt gave 0.59 | Measure the noise first: same prompt, 3 seeds. If the change you hope for is smaller than that spread, do not start |
| Edit-plan prompt: ask for at most 2 photos (the scheduler places 2 anyway) instead of 4, and 3-4 effects instead of 3-5 (2026-12-13) | Fewer dropped picks, same score | 0.81 against 1.017, so the prompt was put back and the change was blamed. Then the old prompt ran again: 0.83, bad 4. Same prompt, 1.02 and 0.83: the drop was noise, the change is neither better nor worse as far as anyone knows. Two evals of 16 min, no answer | One run per prompt proves nothing under a gap of 0.3. Do not name a cause before the old prompt has run a second time |
| Run the LLM eval again "to be sure" | A second opinion | Two pairs of runs on 2026-12-12 gave the same result to the last digit (0.923 twice, 0.781 twice): same seed | Change the seed (`--samples`) or do not run it. 5-15 min each |
| Faster server flags (`ubatch 2048`, MTP depth 3) | More speed | Prompt reading 40 % slower, writing 7 % slower | Keep the live flags; they were measured |
| LLM calls in parallel threads | More speed | One slot: 4 calls ended at 0.9, 2.0, 2.9, 4.0 s | Queue them. Parallel only for CPU work |
| Optimise while Qwen4 sits on the GPU | A normal run | Whisper 2.3x slower; alignment took 13 of 33 min | Look at the stage times of a real run first, then fix the biggest one |
| Decode, scale and encode on the GPU in one chain (2026-12-13) | A faster long-form | d3d11va into vpp_amf or scale_d3d11 does not start; the variants that start take 5.3-11.7 s for 5 s of video. GPU decode alone: 8.5 s against 8.0 s on the CPU for a minute of the stream. The card has one video engine | Decode on the CPU, only the last encode on AMF (4.8 s against 11.0 s a minute), both at the same time |
| More x264 encodes at once (2, 3, 4) | More speed | 34.4, 34.5, 33.9 s for the same four parts: one x264 already fills the CPU | Parallel only across different hardware: CPU decode, GPU compute (Whisper), GPU encoder |
| A listening test of 7 Whisper passes while a 30 GB model sat on the GPU (2026-12-13) | Which passes hear a hidden abuse | 2.5-6.5 min a pass; stopped by the owner after 4. The first 3 had answered it (shifts 0, 7 and 13 hear it; 21 does not) | Look at the free GPU memory first, test the passes you plan to ship, stop when they answer |
| Render and Whisper side by side, without looking at the CPU (2026-12-13) | Long-form render 345 -> 220 s | 396 s: each was fast alone, together the render took every core and Whisper fed the GPU in jerks. 305 s after the render got a lower priority | Time the parts together, not alone, and record CPU and GPU use during the first run |

## B. Built before the question was asked
| Decision | Expected | What happened | Do this instead |
|---|---|---|---|
| Build covers, emoji and captions completely, then show them | The owner approves | All three rejected: cheap, pink, too big, hair cut | 3-5 stills at phone size, the owner picks, then build |
| Three layout redesigns (A, B, C) | A fresher look | All rejected, the normal centre layout stays | Ask whether the thing should change at all before drawing it |
| Long-form to Premiere: XML export, agent, tool list | Finished in Premiere | Premiere closes itself after about 152 s (no signed-in licence). No edit, no export | First prove the weakest link with the smallest test: does the app stay open for 10 minutes? |
| More review gates "for safety" (November) | Safer uploads | 0 uploads up to 2026-11-27: no clip could pass the review gate (register C1) | Guardrails A1: one gate in, one gate out |
| A cover limit of 3 words | A punchy cover | "MI Support Nahi": nobody knew who or why | Try a limit on 5 real titles before it goes in the code |

## C. Checks that damaged something or proved nothing
| Decision | Expected | What happened | Do this instead |
|---|---|---|---|
| Compare old and new upload code by calling the real functions (2026-12-13) | A harmless comparison | The real `scheduler_state.json` moved to late January 2027; the next scheduled upload would have landed there | Before a script imports pipeline code: list what that code writes, run it in a temp folder, compare the state files before and after (section 8 of the guardrails) |
| Delete old docs because "git keeps them" (2026-12-13) | Nothing lost | 4 pictures in the folder were gitignored and are gone for good | `git status --ignored <path>` and `git ls-files <path>` before every delete. Not tracked = copy it first |
| Tests that write to the real log | Nothing | 66 MB of fake failures in `logs/pipeline.log`; later log counts were wrong | Tests write to `logs/tests.log` (done). A new output file gets a test path too |
| Trust a check because it passes | The cut is fine | The shot-change, sharpness and OCR checks had never measured it | Feed every new check one bad example and see it fail |
| Run the full suite after every small edit | Safety | About 30 times in six sessions, several stopped half way because the code changed under them | The touched test file while editing, `-m "not slow"` after a step, everything once at the end |

## D. Tokens spent on reading
| Decision | What happened | Do this instead |
|---|---|---|
| Read a whole diff or module in 25-30 KB pieces | One review session read 1.2 MB of text | `grep -n "^def "` first, then only the function. Let a script answer yes/no questions and print 10 lines |
| Read the same picture again after a compaction | The same cover and sheet files were opened again and again | One contact sheet per question; write what you saw in the notes right away |
| Ask a running job how it is doing (`sleep 45; tail`) | Blocked, or an empty answer | Start it in the background and do other work until it reports |
| A long session | 27 compactions in one session; each one loses detail and costs a re-read | Finish one task, write the state down, start the next task in a new session |

## What did pay (do more of this)
- **Old code against new code on random input** found differences that tests missed: 11,520 export runs, 28,500 layout cases,
  4,214 uploads to a fake YouTube. Cheap, no LLM, no GPU. Keep it away from real state files (table C).
- **A snapshot ref before a big change** (`git update-ref refs/backup/<name> <commit of the tree>`): every step could be compared.
- **Reading saved run data** instead of running again: the lost clip of run 41de83aa was found and fixed from its files.
- **Measuring on all saved transcripts** before adding a word or cue: 170,000 words in seconds, and false hits show at once.

## Add a row
When a decision fails, add it the same day: what you decided, what you expected, what happened (with a number), what to do
instead. One row, no story. Remove a row when the code makes the mistake impossible.
