---
name: autonomous-variant-loop
description: The low-cost autonomous loop for yt-clips on the local Qwen4 — make 2-3 cover variants, rank them with deterministic metrics, install the winner, record evidence, and propose skill updates without editing guardrails. Use when running or extending the variant/ranking loop, or when asked how the pipeline improves itself. Load local-model-operating-manual and shorts-automation-guardrails first.
---

# Autonomous variant loop

Goal (owner): every run makes 2-3 variants, ranks them, installs the best, and slowly improves the
rules — at near-zero AI cost, using the local Qwen4 only where text judgement is needed.

## The loop (one pass per clip, in this order)
1. **Generate** 3 cover variants with cheap deterministic code (frames x templates). Only covers are built: the ranker knows a
   `hook` kind, but only `tools/rank_variants.py` uses it, and no code makes hook or edit-plan variants. The LLM never scores.
2. **Measure** each variant with `automation/ranker` metrics (image + text). No LLM in v1.
3. **Rank** with `rank_variants(...)`: order by (-score, variant_id). Hard flags (wrong face, chat visible)
   only DEMOTE (guardrails A1). Text that does not fit a template (`RenderOverflow`) skips that template; the reason is in `skipped`.
4. **Install** rank 1 (`<stem>_thumb.jpg` + `<stem>_cover.json`). If the ranker raises, install the frame-score
   fallback and write `ranking.method="frame-score-fallback: <ExcType>: <msg>"`. The ranking must decide something (A5).
5. **Record** `<stem>_cover_rank.json` and (not built yet) one line per run in the run summary: variants made, winner, metrics, reason.
6. **Collect**: real outcomes live ONLY in `shorts_intelligence`. It collects and links them; it learns nothing (the learner was
   deleted 2026-12-17). Its `sync` needs the owner's yes. The loop never writes a database of its own.
7. **Propose, never self-edit**: if the evals show a weight or rule should change, write
   `docs/research/proposals/<date>-<topic>.md` with the evidence and the exact diff. A human (or an Opus/Sonnet
   session that has loaded the guardrails) applies it. The loop NEVER edits `shorts-automation-guardrails`,
   `config.yaml` publish/upload sections, or its own eval cases.

## Weight changes (A7: no threshold by intuition)
Weights live in `automation/ranker/weights.json`, versioned (`w1`, `w2`...). A new version is accepted only if
`python tools/rank_variants.py --eval` agreement does not fall AND reaches >= 0.7 on owner-labelled pairs before the first switch.

## Cost and speed
- Qwen4 serves ONE request at a time: queue everything through one gate; never fan out LLM calls in threads for speed.
- Covers are made one clip after the other (about 30 s each). Measure before you make this parallel (guardrails section 9).

## When the loop must stop
- Two proposals in a row without a gain larger than the seed spread (A15): stop tuning that part and write what was ruled out.
- The variants look alike or the ranker cannot separate them (within 0.02): more variants will not help; change the input.
- A proposal that only raises a proxy score (ranker, eval) and names no viewer effect is not written.

## Output requirements (pin-point)
- Per clip: `_cover_rank.json` (schema in `thumbnail-design`), plus `ranking.method` always set.
- Per run (**NOT BUILT YET**, no code writes it; do not report it as existing): a `variant_summary` block `{"clips":N,"variants_total":M,"winners":[{"clip","variant_id","method"}],"held":[{"clip","reason"}]}`.
- No upload, sync or schedule is triggered by this loop.
