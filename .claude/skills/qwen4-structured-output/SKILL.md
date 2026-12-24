---
name: qwen4-structured-output
description: Exact rules for getting reliable, parseable output from the local Qwen4-35B-A3B (llama-swap, thinking model, reads images, ONE request slot) in yt-clips — JSON schema mode, thinking on/off, validating counts in code, timeouts, concurrency. Use whenever you write or change a prompt, a generate_json call, or any code that consumes LLM output. Load local-model-operating-manual first.
---

# Qwen4 structured output (verified 2026-12-12 on this machine)

## Facts (each was measured, not assumed)
- Endpoint `http://127.0.0.1:8081/v1`, model id `qwen4-35b-a3b`. It reads images
  (`--mmproj`, since 2026-12-12): send `image_url` with a `data:image/jpeg;base64,` URL; a 1080x1920 frame is ~2100
  tokens and 2-6 s. On 3 test frames it read large text well and told a cut-off face from a whole one, but it called a
  clear phone case "glasses". Use it as a second look at a frame, never as the only check. `utils/ai_client.py` has
  no image call yet.
- It is a THINKING model. With default thinking and a small `max_tokens` all tokens go to
  `reasoning_content`, `content` is empty and `finish_reason` is `length`.
- Non-thinking + `response_format: {"type":"json_schema", ...strict}` returned valid JSON in ~1.2 s / 29 tokens.
  The first call after idle takes ~19 s (model load).
- Concurrency is SERIAL: 4 simultaneous requests finished at 0.9/2.0/2.9/4.0 s. One slot (`--parallel 1`).
  Parallel threads only queue; they do not speed anything up and a queued request's wall time includes the wait.
- The model's own counts are WRONG sometimes ("Teen balls, teen wickets!" reported as 3 words, it is 4).
- GPU: the model holds ~29.8 of 32 GB. Whisper beside it is 2.3x slower (25.7 s instead of 10.9 s for 45 s of
  audio), so `utils/local_llm.free_gpu()` unloads an idle model before each whisper.cpp call; the next LLM call loads
  it again (~12 s). Never start another GPU-heavy job beside it without measuring first.
- Server flags were measured on a 30k-token transcript: the live ones (`ubatch 512`, MTP depth 2) are the fastest.
  `ubatch 2048` read the prompt 40 % slower, MTP depth 3 wrote 7 % slower. Do not change them without a new test.

## Rules
1. Route through `utils/ai_client.py` (`generate_json`). Do not hand-roll `requests` to port 8081.
2. Short answers with no real choice (labels, reformatting): `generate_json(..., thinking=False)`; it sets
   `enable_thinking` for you.
   Reasoning-heavy planning (editorial discovery): thinking ON, `max_tokens` >= 16384.
   Edit-plan picks (`edit_plan.plan_with_llm`): thinking ON with `max_tokens` 8192, and OFF only on the one retry.
3. `generate_json(..., schema=...)` exists: the local server enforces it while writing. **No caller uses it today**; on the edit plan it
   gave no gain (rule 4). Without it, code must check every id, style and tag, as `edit_plan.check_plan` does.
   Every prompt contains: the task in one sentence, the exact JSON schema, ONE valid example, and the
   rule "output only that JSON". One task per call.
4. Never trust a number the model returns. Recompute word counts, durations, indices, and "is this
   number in the transcript" in code.
   Put new strictness in code first. A longer prompt, a JSON schema and a retry with the reasons were each tried on
   the edit plan (2026-12-12) and none beat the plain prompt: pooled 1.01 plain, 0.92 longer, 0.88 schema, 0.86
   schema + retry on two seeds. The same plain prompt scored 0.59 on a third seed, so these gaps are within noise.
   An unreadable answer gets ONE retry. Thinking counts against `max_tokens`: 4096 cut title answers, use 8192. Then a
   recorded `Held(reason)` — never a silent default (guardrails A13).
5. Sampling: send no temperature and `generate_json` sends the Qwen4 model card for local calls
   (`utils/ai_client.QWEN4_SAMPLING`): thinking 1.0 / top_p 0.95 / top_k 20, non-thinking 0.7 / 0.8 / 20.
   Never run thinking greedy (temperature 0): the card warns it loops, and on 2026-12-17 SEO hit `max_tokens`
   that way. Temperature 0 only for a verbatim fix with thinking off (`transcript_fix`). The card's
   non-thinking presence_penalty 1.5 is left out: it punishes every repeated JSON key. The seed keeps a
   sampled answer repeatable; if a `seed` is sent, record it in the evidence JSON.
6. Time budgets start when the request leaves the queue, not when it is submitted. The budget is per **request**: SEO makes up to 4
   requests a clip and each gets the full 390 s, not `seo.clip_timeout_seconds` (register B7). Without a gate scope a local call waits at
   least `ai.local_timeout_seconds` (1200 s), whatever `timeout` you pass. Never leave an
   orphaned in-flight request (a timed-out call keeps the single slot busy for up to 1200 s).
7. Cache by digest of (model file, system, prompt, params, seed). A timeout is never cached.
8. Cover text: max 6 words and 30 characters (`automation/artifacts.py`, `COVER_MAX_WORDS`); three words
   forced the model to drop the verb. Roman Hinglish, counted in code.

## Before you change a prompt
1. Read the exact input and the raw answer of 3 failures. Bad input (ASR text) and cut answers (`finish_reason: length`) are not
   prompt problems.
2. Can code enforce it? Then do it in code and leave the prompt alone.
3. Run the old prompt on 3 seeds. Only a change that beats this spread counts (A15); the same seed again proves nothing.
4. Two tries without a clear gain: put the old prompt back and add a row to `decisions-that-did-not-pay.md`.

## Output requirements (pin-point)
- Output is ONE JSON object matching the schema in the calling prompt. No markdown fences, no prose.
- Invalid or empty `content` = failure with `type(exc).__name__: message` kept in the evidence file.

## Proof commands
```powershell
.venv\Scripts\python.exe -m pytest tests/test_ai_local.py tests/test_local_llm.py -q
```
